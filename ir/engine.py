"""查詢引擎:把索引、布林檢索、排序、回饋、分類結果與分群串起來。"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import annotate, rag
from .attitude import LABELS
from .boolean import BooleanSearcher, has_operators, intersect_with_skips, merge_steps, parse, phrase_docs
from .cluster import LSI, cluster_results
from .course import COURSE_MAP
from .embed import Embeddings, reciprocal_rank_fusion
from .feedback import centroid, doc_vector, like_this_query, rocchio_expand
from .index import InvertedIndex
from .proposal import PROPOSAL_MAP
from .ranking import CHAMPION_R, Ranker
from .text import STOPWORDS, add_words, content_terms, curated_words, emojis, hashtags, is_cjk, normalize, tokenize
from .tolerant import KGramIndex, PhoneticIndex

MODELS = ("bm25", "tfidf", "lm", "bim", "lsi", "dense", "hybrid", "desm", "boolean")
SPARSE = ("bm25", "tfidf", "lm", "bim")
RERANK_DEPTH = 100     # DESM 重排與混合檢索各看前幾名
DESM_WEIGHT = 0.3      # 重排時詞向量分數占的比重,其餘是 BM25
DENSE_FLOOR = 0.7      # 稠密檢索的餘弦門檻,低於這個值不算找到
ANALYSIS_LIMIT = 300   # 分析面板最多看前幾名
CLUSTER_LIMIT = 120    # 分群最多用前幾名
POPULARITY_WEIGHT = 0.25
COMPOUND_LIMIT = 40    # 每個查詢詞最多帶幾個複合詞
TREND_DAYS = 30        # 發文量趨勢圖看最新一天往前幾天
_TAG_IN_QUERY = re.compile(r"[##][^\s##]+")


class SearchEngine:
    def __init__(self, base_dir: str | Path):
        base = Path(base_dir)
        self.index_dir = base / "index"
        self.data_dir = base / "data"
        self.posts: list[dict] = json.loads((base / "data" / "posts.json").read_text(encoding="utf-8"))
        doc_ids = json.loads((self.index_dir / "doc_ids.json").read_text(encoding="utf-8"))
        if doc_ids != [p["id"] for p in self.posts]:
            raise RuntimeError("索引和 data/posts.json 對不上,請重新執行 build.py")
        add_words(json.loads((self.index_dir / "userdict.json").read_text(encoding="utf-8")))
        self.curated = curated_words(self.data_dir)   # 人工整理的人名與暱稱,查詢斷詞要和建索引一致
        add_words(self.curated, curated=True)

        self.index = InvertedIndex(self.index_dir)
        self.kgram = KGramIndex(self.index.terms)
        self.doc_of = {p["id"]: i for i, p in enumerate(self.posts)}
        self.likes = [p.get("like_count") or 0 for p in self.posts]
        top = math.log10(1 + max(self.likes, default=0)) or 1.0
        self.ranker = Ranker(self.index, static=[math.log10(1 + x) / top for x in self.likes])
        self.phonetic = PhoneticIndex(self.index.terms, self.index.df)
        # 參數索引:欄位值 -> docID。hashtag 與表情符號斷詞時會被丟掉,所以從原文另外抽出來建欄位
        self.fields = {"author": defaultdict(list), "topic": defaultdict(list), "tag": defaultdict(list),
                       "emoji": defaultdict(list), "attitude": {}}
        for d, p in enumerate(self.posts):
            self.fields["author"][normalize(p["author"].get("username") or "")].append(d)
            for topic in {p.get("topic"), p.get("search_topic")} - {None, ""}:
                self.fields["topic"][normalize(topic).strip()].append(d)
            for tag in hashtags(p.get("text") or ""):
                self.fields["tag"][tag].append(d)
            for emo in emojis(p.get("text") or ""):
                self.fields["emoji"][emo].append(d)
        self.searcher = BooleanSearcher(self.index, self.kgram, fields=self.fields)
        self.newest = max((p.get("taken_at") or 0) for p in self.posts)

        self.pred = self._load_json("predictions.json")
        self.classifier_report = self._load_json("classifier_report.json")
        self.eval_report = self._load_json("eval_report.json")
        lsi_path = self.index_dir / "lsi.npz"
        self.lsi = LSI.load(lsi_path) if lsi_path.exists() else None
        emb_path = self.index_dir / "embed.npz"
        self.emb = Embeddings.load(emb_path) if emb_path.exists() else None
        self.next_words: dict[str, list[str]] = self._load_json("ngram.json") or {}
        self.ngram_report = self._load_json("ngram_report.json")
        self._skips = None

    def _load_json(self, name: str):
        path = self.index_dir / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    @property
    def pred(self) -> list[dict] | None:
        """每篇貼文的態度 {"t", "conf", "src"};沒有分類結果時是 None。"""
        return self._pred

    @pred.setter
    def pred(self, value) -> None:
        # 舊格式(樂觀/悲觀那兩個軸,沒有 "t")或筆數對不上,都當作沒有分類結果
        ok = isinstance(value, list) and len(value) == len(self.posts) and all(
            isinstance(x, dict) and x.get("t") in LABELS for x in value)
        self._pred = value if ok else None
        by_label = defaultdict(list)   # 布林查詢的 attitude: 欄位跟著分類結果走
        for d, x in enumerate(self._pred or []):
            by_label[x["t"]].append(d)
        self.fields["attitude"] = by_label

    # ------------------------------------------------------------------ 查詢表示
    def _weights(self, terms: list[str], expandable=None) -> tuple[dict[str, float], dict[str, list[str]], list[str]]:
        """查詢詞 -> 權重,另外找出每個中文詞的複合詞(「推薦」->「超推薦」)。

        回傳 (查詢, 詞群, 所有複合詞)。詞群交給 Ranker 當同一個詞計分。
        """
        query = {t: float(c) for t, c in Counter(terms).items()}
        groups: dict[str, list[str]] = {}
        compounds: list[str] = []
        for term in (query if expandable is None else dict.fromkeys(expandable)):
            if term in query and len(term) >= 2 and is_cjk(term):
                extra = [c for c in self.kgram.containing(term) if c not in query]
                extra.sort(key=lambda t: -self.index.df(t))
                if extra:
                    groups[term] = extra[:COMPOUND_LIMIT]
                    compounds.extend(extra[:COMPOUND_LIMIT])
        return query, groups, compounds

    def _suggest(self, query: str, terms: list[str]) -> str | None:
        """「你是不是要找」:先抓音對字錯的中文片段,再用 k-gram + 編輯距離修詞典裡找不到的詞。"""
        fixed, changed = query, False

        def rarely_written(piece: str, cand: str) -> bool:
            # 使用者打的寫法在語料裡幾乎沒出現過,同音的候選詞卻很常見,才建議替換
            literal = len(phrase_docs(self.index, tokenize(piece)))
            return literal * 10 <= self.index.df(cand)

        for run in re.findall(r"[㐀-䶿一-鿿]{3,}", fixed):
            better = self.phonetic.correct(run, rarely_written)
            if better:
                fixed, changed = fixed.replace(run, better), True
        if changed:
            return fixed
        for term in dict.fromkeys(terms):
            if len(term) < 2 or term in self.index or self.kgram.containing(term):
                continue
            better = self.kgram.suggest(term, self.index.df)
            if better and is_cjk(term) and len(better) != len(term):
                better = None   # 中文詞少一個字多半是斷詞切法不同(「買什麼」),不是打錯字
            better = better or next(iter(self.phonetic.sounds_like(term)), None)
            if better:
                fixed = re.sub(re.escape(term), better, fixed, flags=re.IGNORECASE)
                changed = True
        return fixed if changed and fixed != query else None

    # ------------------------------------------------------------------ 核心流程
    def _related(self, terms: list[str], exclude: set[str], k: int = 8) -> list[str]:
        """查詢詞在詞向量空間裡的鄰居,當作可以加進查詢的相關詞。"""
        if self.emb is None:
            return []
        found: dict[str, float] = {}
        for term in dict.fromkeys(terms):
            for other, sim in self.emb.neighbors(term, 6):
                if sim >= 0.45 and not any(other in e or e in other for e in exclude):
                    found[other] = max(found.get(other, 0.0), sim)
        return [t for t, _ in sorted(found.items(), key=lambda item: -item[1])[:k]]

    def _embedding_rank(self, model: str, weights: dict[str, float], groups, allowed, static_w: float):
        """dense / hybrid / desm 三種用到詞向量的排序。查詢詞都不在詞向量詞彙表時回傳 None。"""
        query = dict(weights)
        for term, w in weights.items():  # 查詢詞沒有向量時,借它的複合詞(「推薦」->「超推薦」)
            if term not in self.emb:
                query.update({c: 0.5 * w for c in groups.get(term, [])[:3] if c in self.emb})
        pool = allowed if allowed is not None else range(self.index.n_docs)
        if model == "desm":
            scores = self.emb.desm(query)
            if scores is None:
                return None
            bm25 = self.ranker.rank("bm25", weights, self.index.n_docs, allowed, static_w, groups)
            head, tail = bm25[:RERANK_DEPTH], bm25[RERANK_DEPTH:]
            if not head:
                return []

            def unit(values):
                lo, hi = min(values), max(values)
                return [(v - lo) / (hi - lo) if hi > lo else 1.0 for v in values]

            lexical, semantic = unit([s for _, s, _ in head]), unit([float(scores[d]) for d, _, _ in head])
            mixed = sorted(((1 - DESM_WEIGHT) * a + DESM_WEIGHT * b, -d) for (d, _, _), a, b in zip(head, lexical, semantic))
            return [(-neg_d, s) for s, neg_d in reversed(mixed)] + [(d, None) for d, _, _ in tail]
        scores = self.emb.dense(query, self.index.idf)
        if scores is None:
            return None
        if model == "dense":
            docs = [d for d in pool if scores[d] >= DENSE_FLOOR]
            key = (lambda d: (1 - static_w) * scores[d] + static_w * self.ranker.static[d]) if static_w else (lambda d: scores[d])
            docs.sort(key=key, reverse=True)
            return [(d, float(scores[d])) for d in docs[:ANALYSIS_LIMIT]]
        dense_top = sorted(pool, key=lambda d: -scores[d])[:RERANK_DEPTH]
        sparse_top = [d for d, _, _ in self.ranker.rank("bm25", weights, RERANK_DEPTH, allowed, static_w, groups)]
        return reciprocal_rank_fusion([sparse_top, dense_top])

    def _unknown_runs(self, text: str) -> list[list[str]]:
        """2–4 個字的中文字串被斷成幾段、其中有單字時,多半是詞典不認得的人名或新詞。

        例如「黃仁勳」會被斷成「黃」「仁勳」,單獨的「黃」會對到一堆無關貼文。
        回傳這些字串斷出來的各段,給 _run 當片語查(停用詞的單字不算,像「去台南」的「去」)。
        """
        out = []
        for run in re.findall(r"[㐀-䶿一-鿿]+", normalize(text)):
            if 2 <= len(run) <= 4:
                pieces = tokenize(run)
                if len(pieces) >= 2 and any(len(p) == 1 and p not in STOPWORDS for p in pieces):
                    out.append(pieces)
        return out

    def _run(self, query: str, model: str, popularity: bool = False, expand: bool = False,
             fast: bool = False, rel=(), nonrel=()) -> dict:
        if model not in MODELS:
            model = "bm25"
        boolean_mode = model == "boolean" or has_operators(query)
        # 查詢裡的表情符號與 #標籤 從文字查詢拿掉,改成欄位過濾(貼文必須全部都有)。
        # 布林查詢的 #標籤 交給剖析器當 tag: 欄位,才能和 OR / NOT 搭配。
        tags, emo = hashtags(query), emojis(query)
        text = "".join(ch for ch in query if ch not in emo)
        if not boolean_mode:
            text = _TAG_IN_QUERY.sub(" ", text)
        allowed = self._field_filter([] if boolean_mode else tags, emo)
        expandable = None
        phrases: list[str] = []
        if boolean_mode:
            tree = parse(text)
            if tree is not None or allowed is None:
                matched = self.searcher.evaluate(tree)
                allowed = set(matched) if allowed is None else allowed & set(matched)
            terms = self.searcher.positive_terms(tree)
            expandable = self.searcher.expandable_terms(tree)
        else:
            tokens = tokenize(text)
            terms = content_terms(tokens) or tokens
            for pieces in self._unknown_runs(text):   # 詞典不認得的短字串當成片語,各段要相鄰
                docs = set(phrase_docs(self.index, pieces))
                allowed = docs if allowed is None else allowed & docs
                phrases.append("".join(pieces))
        weights, groups, compounds = self._weights(terms, expandable)
        static_w = POPULARITY_WEIGHT if popularity else 0.0
        expansion: list[str] = []
        note = None

        def sparse(name: str, query_weights: dict[str, float]):
            return [(d, raw) for d, _, raw in
                    self.ranker.rank(name, query_weights, self.index.n_docs, allowed, static_w, groups, fast)]

        if model == "boolean" or (not terms and allowed is not None):   # 沒有可計分的詞:依按讚數排
            ranked = [(d, None) for d in sorted(sorted(allowed), key=lambda d: -self.likes[d])]
        elif model == "lsi" and self.lsi is not None:
            lsi_query = dict(weights)
            lsi_query.update({c: 0.5 for c in compounds if c not in lsi_query})
            ranked = self._lsi_rank(lsi_query, allowed, static_w)
        elif model in ("dense", "hybrid", "desm") and self.emb is not None:
            ranked = self._embedding_rank(model, weights, groups, allowed, static_w)
            if ranked is None:
                note, ranked = "emb_fallback", sparse("bm25", weights)   # 代碼;文字由前端依語言顯示
        else:
            rank_model = model if model in SPARSE else "bm25"
            ranked = sparse(rank_model, weights)
            if rel or nonrel:   # 明確相關回饋:使用者勾選的文件
                weights, expansion = rocchio_expand(self.index, weights, rel, n_terms=8,
                                                    nonrelevant_docs=nonrel, min_support=1)
                ranked = sparse(rank_model, weights)
            elif expand and ranked:  # 擬相關回饋:假設前 10 名都相關
                weights, expansion = rocchio_expand(self.index, weights, [d for d, _ in ranked[:10]])
                ranked = sparse(rank_model, weights)
        if boolean_mode and model != "boolean":
            seen = {d for d, _ in ranked}  # 布林條件符合、但沒有可計分詞的文件排在最後
            ranked += [(d, None) for d in sorted(allowed - seen, key=lambda d: -self.likes[d])]

        return {
            "ranked": ranked,
            "terms": terms,
            "compounds": compounds,
            "expansion": expansion,
            "boolean": boolean_mode,
            "phrases": phrases,
            "model": model,
            "suggestion": self._suggest(query, terms),
            "note": note,
            "scored": self.ranker.last_scored if model in SPARSE else None,
            "tags": tags,
            "emoji": emo,
        }

    def _field_filter(self, tags: list[str], emo: list[str]) -> set[int] | None:
        """同時帶有這些 hashtag 與表情符號的貼文;沒有任何條件時回傳 None(不過濾)。"""
        lists = [self.fields["tag"].get(t, []) for t in tags] + [self.fields["emoji"].get(e, []) for e in emo]
        if not lists:
            return None
        docs = set(lists[0])
        for other in lists[1:]:
            docs &= set(other)
        return docs

    def _lsi_rank(self, weights, allowed, static_w, threshold: float = 0.2):
        q_vec = self.lsi.fold_in(self.index, weights)
        if q_vec is None:
            return []
        scores = self.lsi.scores(q_vec)
        docs = [d for d in (allowed if allowed is not None else range(self.index.n_docs)) if scores[d] >= threshold]
        key = (lambda d: (1 - static_w) * scores[d] + static_w * self.ranker.static[d]) if static_w else (lambda d: scores[d])
        docs.sort(key=key, reverse=True)
        return [(d, float(scores[d])) for d in docs[:ANALYSIS_LIMIT]]

    # ------------------------------------------------------------------ 對外介面
    def search(self, query: str, model: str = "bm25", page: int = 1, size: int = 10,
               popularity: bool = False, expand: bool = False, fast: bool = False,
               rel: list[str] | None = None, nonrel: list[str] | None = None, attitude: str | None = None) -> dict:
        started = time.perf_counter()
        query = (query or "").strip()
        attitude = attitude if attitude in LABELS and self.pred else None   # 不合法的值當作沒有過濾
        if not query:
            return {"query": "", "total": 0, "total_all": 0, "attitude": attitude, "tags": [], "emoji": [],
                    "results": [], "analysis": None}
        rel_docs = [self.doc_of[i] for i in rel or [] if i in self.doc_of]
        nonrel_docs = [self.doc_of[i] for i in nonrel or [] if i in self.doc_of]
        run = self._run(query, model, popularity, expand, fast, rel_docs, nonrel_docs)
        ranked = run["ranked"]
        # 分析面板看過濾前的排名,使用者才看得到四種態度各有多少,再點進其中一類
        analysis_docs = [d for d, _ in ranked[:ANALYSIS_LIMIT]]
        exclude = set(run["terms"]) | set(run["compounds"]) | set(run["tags"])
        analysis = self.analyze(analysis_docs, exclude=exclude) if ranked else None
        shown = [(d, s) for d, s in ranked if self.pred[d]["t"] == attitude] if attitude else ranked
        page, size = max(page, 1), min(max(size, 1), 50)
        window = shown[(page - 1) * size:page * size]
        highlight = sorted(set(run["terms"]) | set(run["compounds"]), key=len, reverse=True)
        return {
            "query": query,
            "model": run["model"],
            "boolean": run["boolean"],
            "total": len(shown),
            "total_all": len(ranked),
            "attitude": attitude,
            "tags": run["tags"],
            "emoji": run["emoji"],
            "page": page,
            "size": size,
            "results": [self._doc(d, s) for d, s in window],
            "highlight": highlight,
            "compounds": run["compounds"][:12],
            "expansion": run["expansion"],
            "feedback": bool(rel_docs or nonrel_docs) and run["model"] in SPARSE,
            "related": self._related(run["terms"], set(run["terms"]) | set(run["compounds"]) | set(run["expansion"])),
            "suggestion": run["suggestion"],
            "phrases": run["phrases"],
            "note": run["note"],
            "scored": run["scored"],
            "fast": fast and run["model"] in SPARSE,
            "analysis": analysis,
            "seconds": round(time.perf_counter() - started, 4),
        }

    def search_ids(self, query: str, model: str = "bm25", k: int = 10,
                   popularity: bool = False, expand: bool = False, fast: bool = False) -> list[str]:
        """只回傳前 k 名的貼文 id,評估用。"""
        return [self.posts[d]["id"] for d, _ in self._run(query, model, popularity, expand, fast)["ranked"][:k]]

    def complete(self, text: str, k: int = 6) -> dict:
        """查詢建議:把正在打的詞補完(詞典前綴),以及用 bigram 語言模型猜下一個詞。"""
        tokens = tokenize(text or "")
        if not tokens:
            return {"last": "", "completions": [], "next": []}
        last = tokens[-1]
        completions: list[str] = []
        if not text[-1:].isspace():
            cands = [t for t in self.kgram.wildcard(last + "*", limit=5000) if t != last and t not in STOPWORDS]
            completions = sorted(cands, key=lambda t: -self.index.df(t))[:k]
        following = [w for w in self.next_words.get(last, []) if w not in STOPWORDS and len(w) >= 2][:k]
        return {"last": last, "completions": completions, "next": following}

    def rag(self, question: str, k: int = 6, compare: bool = False, generator=None, lang: str = "zh") -> dict:
        """檢索增強生成:混合檢索取前 k 篇當依據,交給語言模型回答並標出引用。"""
        question = (question or "").strip()
        retriever = "hybrid" if self.emb is not None else "bm25"
        ranked = self._run(question, retriever)["ranked"][:k] if question else []
        passages = [{"n": n, **self._doc(d, s)} for n, (d, s) in enumerate(ranked, 1)]
        out = rag.answer(question, passages, generator=generator, compare=compare, lang=lang)
        out["retriever"] = retriever
        return out

    def similar(self, post_id: str, k: int = 6) -> dict:
        doc = self.doc_of.get(post_id)
        if doc is None:
            return {"by_terms": [], "by_lsi": []}
        query = like_this_query(self.index, doc)
        by_terms = [(d, raw) for d, _, raw in self.ranker.rank("tfidf", query, k + 1) if d != doc][:k]
        by_lsi = []
        if self.lsi is not None:
            sims = self.lsi.similar(doc)
            order = sorted(range(len(sims)), key=lambda d: -sims[d])
            by_lsi = [(d, float(sims[d])) for d in order if d != doc][:k]
        return {
            "source": self._doc(doc),
            "by_terms": [self._doc(d, s) for d, s in by_terms],
            "by_lsi": [self._doc(d, s) for d, s in by_lsi],
        }

    # ------------------------------------------------------------------ 結果分析
    def _label(self, doc: int) -> dict | None:
        if not self.pred:
            return None
        x = self.pred[doc]
        return {"t": x["t"], "conf": x.get("conf"), "src": x.get("src")}

    def _attitude_counts(self, docs) -> dict[str, int]:
        counts = Counter(self.pred[d]["t"] for d in docs) if self.pred else Counter()
        return {label: counts.get(label, 0) for label in LABELS}

    def _usable(self, term: str, exclude: set[str]) -> bool:
        return term not in STOPWORDS and term not in exclude and len(term) >= 2 and not term.isdigit()

    def _terms_by_attitude(self, docs: list[int], exclude: set[str], k: int = 6) -> dict[str, list[str]]:
        """各態度的代表詞:類別質心的 TF-IDF 權重減掉全部結果的質心,留下這一類特別常用的詞。

        詞至少要出現在這一類的兩篇貼文裡,只在一篇出現的詞說明不了整類的特徵。
        差值相同時看類別本身的權重;結果全是同一類(例如用了 態度: 條件)時差值都是 0,就退回這一類最重的詞。
        """
        out = {label: [] for label in LABELS}
        if not self.pred or not docs:
            return out
        overall = centroid(self.index, docs)
        for label in LABELS:
            members = [d for d in docs if self.pred[d]["t"] == label]
            if len(members) < 2:   # 一篇撐不起「這一類的代表詞」
                continue
            support = Counter(t for d in members for t in self.index.forward[d])
            diff = sorted(((round(w - overall.get(t, 0.0), 9), w, t) for t, w in centroid(self.index, members).items()
                           if support[t] >= 2), reverse=True)
            out[label] = [self.index.terms[t] for gap, _, t in diff
                          if gap >= 0 and self._usable(self.index.terms[t], exclude)][:k]
        return out

    def _trend(self, docs: list[int]) -> tuple[list[dict], int]:
        """每天的貼文數(UTC),涵蓋語料最新一天往前 TREND_DAYS 天,沒有貼文的日子補 0;更早的另外算。"""
        last = dt.datetime.fromtimestamp(self.newest, dt.timezone.utc).date()
        days = [last - dt.timedelta(days=i) for i in range(TREND_DAYS - 1, -1, -1)]
        counts, older = Counter(), 0
        for d in docs:
            taken = self.posts[d].get("taken_at")
            if not taken:
                continue
            day = dt.datetime.fromtimestamp(taken, dt.timezone.utc).date()
            if day < days[0]:
                older += 1
            else:
                counts[day] += 1
        return [{"date": day.isoformat(), "count": counts.get(day, 0)} for day in days], older

    def analyze(self, docs: list[int], exclude: set[str]) -> dict:
        n = len(docs)
        term_weight: Counter = Counter()
        for d in docs:
            for term_id, w in doc_vector(self.index, d).items():
                term_weight[term_id] += w
        top_terms = []
        for term_id, w in term_weight.most_common(60):
            term = self.index.terms[term_id]
            if self._usable(term, exclude):
                top_terms.append({"term": term, "weight": round(w, 3)})
            if len(top_terms) == 12:
                break

        clusters = cluster_results(self.index, docs[:CLUSTER_LIMIT], exclude)
        for cluster in clusters:
            members = cluster.pop("doc_ids")
            cluster["attitude"] = self._attitude_counts(members)
            cluster["sample_ids"] = [self.posts[d]["id"] for d in members[:3]]

        buckets = [("1 天內", 1), ("1–7 天", 7), ("7–30 天", 30), ("30 天–1 年", 365), ("超過 1 年", float("inf"))]
        timeline = Counter()
        for d in docs:
            age = (self.newest - (self.posts[d].get("taken_at") or 0)) / 86400
            timeline[next(name for name, limit in buckets if age <= limit)] += 1
        trend, trend_older = self._trend(docs)

        likes = [self.likes[d] for d in docs]
        topics = Counter(t for t in ((self.posts[d].get("topic") or self.posts[d].get("search_topic")) for d in docs) if t)
        return {
            "n": n,
            "attitude": self._attitude_counts(docs),
            "terms_by_attitude": self._terms_by_attitude(docs, exclude),
            "clusters": clusters,
            "top_terms": top_terms,
            "timeline": [{"label": name, "count": timeline.get(name, 0)} for name, _ in buckets],
            "trend": trend,
            "trend_older": trend_older,
            "topics": [{"topic": t, "count": c} for t, c in topics.most_common(6)],
            "likes_median": statistics.median(likes) if likes else 0,
            "replies_median": statistics.median([self.posts[d].get("reply_count") or 0 for d in docs]) if docs else 0,
            "has_labels": bool(self.pred),
        }

    def _doc(self, doc: int, score: float | None = None) -> dict:
        p = self.posts[doc]
        return {
            "id": p["id"],
            "url": p.get("url"),
            "username": p["author"].get("username"),
            "full_name": p["author"].get("full_name"),
            "verified": p["author"].get("is_verified"),
            "text": p.get("text") or "",
            "created_at": p.get("created_at"),
            "like_count": p.get("like_count"),
            "reply_count": p.get("reply_count"),
            "repost_count": p.get("repost_count"),
            "share_count": p.get("share_count"),
            "topic": p.get("topic") or p.get("search_topic"),
            "media_type": p.get("media_type"),
            "label": self._label(doc),
            "score": None if score is None else round(score, 4),
        }

    # ------------------------------------------------------------------ 系統資訊
    def _skip_demo(self) -> dict:
        """跳躍指標省了多少比較:常見詞兩兩交集,以及常見詞對少見詞的交集。"""
        if self._skips is None:
            content = [t for t in self.index.terms if t not in STOPWORDS and len(t) >= 2 and not t.isdigit()]
            content.sort(key=lambda t: -self.index.df(t))
            common = [self.index.postings(t).doc_ids for t in content[:20]]
            rare = [self.index.postings(t).doc_ids for t in content[400:420]]

            def measure(pairs):
                plain, counter = 0, [0]
                for a, b in pairs:
                    plain += merge_steps(a, b)
                    intersect_with_skips(a, b, counter)
                return {"plain": plain, "skips": counter[0]}

            self._skips = {
                "common": measure([(a, b) for i, a in enumerate(common) for b in common[i + 1:]]),
                "mixed": measure([(a, b) for a in common for b in rare]),
            }
        return self._skips

    def stats(self) -> dict:
        meta = self.index.meta
        top_terms = sorted(
            ((self.index.cf(t), t) for t in self.index.terms if t not in STOPWORDS and len(t) >= 2 and not t.isdigit()),
            reverse=True,
        )[:25]
        dates = [p["taken_at"] for p in self.posts if p.get("taken_at")]
        corpus = {
            "n_posts": len(self.posts),
            "sources": dict(Counter(p.get("source_type") for p in self.posts)),
            "date_from": dt.datetime.fromtimestamp(min(dates), dt.timezone.utc).date().isoformat(),
            "date_to": dt.datetime.fromtimestamp(max(dates), dt.timezone.utc).date().isoformat(),
        }
        if self.pred:
            corpus["attitude"] = self._attitude_counts(range(len(self.posts)))
            sources = Counter(x.get("src") for x in self.pred)
            corpus["label_sources"] = {src: sources.get(src, 0) for src in ("manual", "silver", "model")}
        return {
            "index": {
                "n_docs": meta["n_docs"],
                "n_terms": meta["n_terms"],
                "n_postings": meta["n_postings"],
                "total_tokens": meta["total_tokens"],
                "avgdl": round(meta["avgdl"], 1),
                "n_blocks": meta["n_blocks"],
                "block_size": meta["block_size"],
                "bytes_uncompressed": meta["bytes_uncompressed"],
                "bytes_compressed": meta["bytes_compressed"],
                "bytes_gamma": meta.get("bytes_gamma"),
                "dictionary_bytes": meta.get("dictionary_bytes"),
                "skips": self._skip_demo(),
                "champion_r": CHAMPION_R,
                "n_kgrams": len(self.kgram.grams),
                "zipf": meta["zipf"],
                "heaps": meta["heaps"],
                "top_terms": [{"term": t, "cf": cf} for cf, t in top_terms],
            },
            "corpus": corpus,
            "lsi": None if self.lsi is None else {
                "k": int(self.lsi.doc_vectors.shape[1]),
                "n_terms": int(self.lsi.term_matrix.shape[0]),
                "singular": [round(float(s), 2) for s in self.lsi.singular[:10]],
            },
            "embeddings": None if self.emb is None else {
                "n_terms": len(self.emb.terms),
                "dim": int(self.emb.w_in.shape[1]),
                "samples": [{"term": t, "neighbors": [n for n, _ in self.emb.neighbors(t, 6)]}
                            for _, t in top_terms if t in self.emb][:8],
            },
            "ngram": self.ngram_report,
            "llm": rag.OllamaGenerator().resolve_model(),
            "course": COURSE_MAP,
            "classifier": self.classifier_report,
            "evaluation": self.eval_report,
            "fields": self._field_stats(),
            "proposal": PROPOSAL_MAP,
            "annotation": self.annotation_progress(),
        }

    def _field_stats(self) -> dict:
        def summary(values: dict, key: str, count_key: str) -> dict:
            top = sorted(values.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:15]
            return {count_key: len(values), "n_posts": len({d for docs in values.values() for d in docs}),
                    "top": [{key: v, "count": len(docs)} for v, docs in top]}

        return {"hashtags": summary(self.fields["tag"], "tag", "n_tags"),
                "emoji": summary(self.fields["emoji"], "emoji", "n_emoji"),
                "userdict": len(self.curated)}

    def annotation_progress(self) -> dict:
        done, total = annotate.attitude_progress(self.data_dir)
        judged, pairs = annotate.judge_progress(self.data_dir)
        return {"attitude": {"done": done, "total": total}, "relevance": {"done": judged, "total": pairs}}
