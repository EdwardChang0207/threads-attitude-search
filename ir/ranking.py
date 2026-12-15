"""排序模型:TF-IDF 向量空間、BM25、查詢概似語言模型(IIR 第 6、7、11、12 章)。

查詢一律表示成 {詞項: 權重}:原始查詢詞權重是出現次數,Rocchio 擴展詞的權重較低。

groups 把查詢詞對應到它的複合詞(「推薦」->「超推薦」「推薦給」)。同一群的詞當成
同一個詞計分:tf 相加、df 取聯集。這樣複合詞不會因為稀有而拿到比原詞更高的 idf。
"""
from __future__ import annotations

import heapq
import math

MODELS = ("tfidf", "bm25", "lm", "bim")
CHAMPION_R = 25  # 每個詞的冠軍串列長度


class Ranker:
    def __init__(self, index, static: list[float] | None = None, k1: float = 1.2, b: float = 0.75, mu: float = 100.0):
        self.index = index
        self.static = static or [0.0] * index.n_docs  # g(d):與查詢無關的品質分數,0..1
        self.k1, self.b, self.mu = k1, b, mu
        self._group_cache: dict[tuple, tuple] = {}
        self._champions: dict[tuple, set[int]] = {}
        self.last_scored = 0  # 上一次查詢實際計分的文件數

    def _postings(self, term: str, groups: dict[str, list[str]] | None):
        """回傳 (doc_ids, tfs, cf);term 有複合詞時把整群的 postings 合併。"""
        extra = groups.get(term) if groups else None
        if not extra:
            p = self.index.postings(term)
            return (p.doc_ids, p.tfs, self.index.cf(term)) if p is not None else None
        key = (term, tuple(extra))
        if key not in self._group_cache:
            merged: dict[int, int] = {}
            for t in (term, *extra):
                p = self.index.postings(t)
                if p is not None:
                    for doc, tf in zip(p.doc_ids, p.tfs):
                        merged[doc] = merged.get(doc, 0) + tf
            docs = sorted(merged)
            tfs = [merged[d] for d in docs]
            self._group_cache[key] = (docs, tfs, sum(tfs)) if docs else None
        return self._group_cache[key]

    # -- 近似前 K:冠軍串列 + 索引刪減(IIR 7.1) -----------------------------
    def champions(self, term: str, groups=None) -> set[int]:
        """term 的冠軍串列:tf 最高的 CHAMPION_R 篇文件。"""
        key = (term, tuple(groups.get(term, ())) if groups else ())
        if key not in self._champions:
            entry = self._postings(term, groups)
            if entry is None:
                self._champions[key] = set()
            else:
                best = heapq.nlargest(CHAMPION_R, zip(entry[1], entry[0]))
                self._champions[key] = {doc for _, doc in best}
        return self._champions[key]

    def candidates(self, query: dict[str, float], groups=None) -> set[int]:
        """只對這些文件計分:高 idf 查詢詞(索引刪減)的冠軍串列聯集。"""
        idf = {}
        for term in query:
            entry = self._postings(term, groups)
            if entry is not None:
                idf[term] = math.log(self.index.n_docs / len(entry[0]))
        if not idf:
            return set()
        floor = max(idf.values()) / 2  # idf 不到最高者一半的詞鑑別力低,不拿來產生候選
        docs: set[int] = set()
        for term, value in idf.items():
            if value >= floor:
                docs |= self.champions(term, groups)
        return docs

    # -- 機率模型:二元獨立模型 BIM(IIR 11.3) ------------------------------
    def bim(self, query: dict[str, float], allowed: set[int] | None = None, groups=None) -> dict[int, float]:
        """只看查詢詞有沒有出現,不看出現幾次,也不看文件長度。和 BM25 對照用。"""
        n, scores = self.index.n_docs, {}
        for term, weight in query.items():
            entry = self._postings(term, groups)
            if entry is None:
                continue
            df = len(entry[0])
            c_t = math.log((n - df + 0.5) / (df + 0.5) + 1)
            for doc in entry[0]:
                if allowed is None or doc in allowed:
                    scores[doc] = scores.get(doc, 0.0) + weight * c_t
        return scores

    # -- 向量空間:lnc.ltc ---------------------------------------------------
    def tfidf(self, query: dict[str, float], allowed: set[int] | None = None, groups=None) -> dict[int, float]:
        index, scores = self.index, {}
        q_norm = 0.0
        for term, weight in query.items():
            entry = self._postings(term, groups)
            if entry is None:
                continue
            doc_ids, tfs, _ = entry
            w_q = weight * math.log(index.n_docs / len(doc_ids))  # 查詢端:tf × idf
            q_norm += w_q * w_q
            for doc, tf in zip(doc_ids, tfs):
                if allowed is None or doc in allowed:
                    scores[doc] = scores.get(doc, 0.0) + w_q * (1 + math.log(tf))  # 文件端:對數 tf
        q_norm = math.sqrt(q_norm) or 1.0
        return {doc: s / (index.doc_norm[doc] * q_norm) for doc, s in scores.items()}  # 餘弦正規化

    # -- 機率模型:Okapi BM25 ------------------------------------------------
    def bm25(self, query: dict[str, float], allowed: set[int] | None = None, groups=None) -> dict[int, float]:
        index, scores = self.index, {}
        n, avgdl, k1, b = index.n_docs, index.avgdl, self.k1, self.b
        for term, weight in query.items():
            entry = self._postings(term, groups)
            if entry is None:
                continue
            doc_ids, tfs, _ = entry
            df = len(doc_ids)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
            for doc, tf in zip(doc_ids, tfs):
                if allowed is None or doc in allowed:
                    norm = tf + k1 * (1 - b + b * index.doc_len[doc] / avgdl)
                    scores[doc] = scores.get(doc, 0.0) + weight * idf * tf * (k1 + 1) / norm
        return scores

    # -- 語言模型:查詢概似 + Dirichlet 平滑 ----------------------------------
    def lm(self, query: dict[str, float], allowed: set[int] | None = None, groups=None) -> dict[int, float]:
        index, mu = self.index, self.mu
        terms = []
        for term, weight in query.items():
            entry = self._postings(term, groups)
            if entry is not None:
                terms.append((entry, weight, entry[2] / index.total_tokens))
        if not terms:
            return {}
        matched: dict[int, float] = {}
        for (doc_ids, tfs, _), weight, p_c in terms:
            base = math.log(mu * p_c)
            for doc, tf in zip(doc_ids, tfs):
                if allowed is None or doc in allowed:
                    # 有出現的詞:把「沒出現」的平滑機率換成實際機率
                    matched[doc] = matched.get(doc, 0.0) + weight * (math.log(tf + mu * p_c) - base)
        background = sum(w * math.log(mu * p_c) for _, w, p_c in terms)
        total_w = sum(w for _, w, _ in terms)
        return {
            doc: gain + background - total_w * math.log(index.doc_len[doc] + mu)
            for doc, gain in matched.items()
        }

    # -- 取前 K 名 ------------------------------------------------------------
    def rank(self, model: str, query: dict[str, float], k: int = 10, allowed: set[int] | None = None,
             static_weight: float = 0.0, groups: dict[str, list[str]] | None = None,
             fast: bool = False) -> list[tuple[int, float, float]]:
        """回傳 [(doc, 排序用分數, 模型原始分數)],依排序用分數由高到低。

        static_weight > 0 時採 net-score:(1-w)·相關性(正規化到 0..1) + w·g(d)。
        fast=True 時只對冠軍串列裡的文件計分(近似前 K 名,可能漏掉真正的前幾名)。
        """
        if fast:
            cands = self.candidates(query, groups)
            allowed = cands if allowed is None else cands & allowed
        scores = getattr(self, model)(query, allowed, groups)
        self.last_scored = len(scores)
        if not scores:
            return []
        if static_weight > 0:
            lo, hi = min(scores.values()), max(scores.values())
            span = (hi - lo) or 1.0
            items = (
                (doc, (1 - static_weight) * ((s - lo) / span if hi > lo else 1.0) + static_weight * self.static[doc], s)
                for doc, s in scores.items()
            )
        else:
            items = ((doc, s, s) for doc, s in scores.items())
        return heapq.nlargest(k, items, key=lambda item: (item[1], -item[0]))
