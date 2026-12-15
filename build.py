#!/usr/bin/env python3
"""離線建置:索引、詞向量、N-gram 語言模型、LSI、態度分類器、檢索評估。

    python build.py            # 全部重建(沒有標註或 qrels 的步驟會自動跳過)
    python build.py classify   # 只重訓態度分類器
    python build.py zeroshot   # 用本機 LLM 做 zero-shot 態度分類(要開 Ollama,不在 all 裡)
    python build.py pool       # 產生待判斷相關性的文件池 -> data/pool.json
    python build.py eval       # 只重算檢索評估

輸入  data/posts.json             語料
      data/userdict.txt           人工整理的人名與暱稱,加進斷詞詞典(可省略)
      data/attitude_sample.json   態度標註樣本的 800 個貼文 id
      data/labels_manual.json     人工態度標註 {id: {label, annotator, at}}(可省略;滿 200 筆才當參考答案)
      data/labels_silver.json     語言模型暫代的態度標註 {id: label},人工標註不足時當參考答案
      data/labels_llm.json        本機 LLM 的 zero-shot 預測 {model, prompt_version, labels},和 Naive Bayes 比較用
      data/queries.json           評估用查詢 [{id, query, need}]
      data/qrels.json             語言模型的相關性判斷 {查詢編號: {貼文 id: 0|1|2}}
      data/qrels_manual.json      人工相關性判斷,同格式,會覆蓋 qrels.json 的同一筆(可省略)
      data/qrels_second.json      第二位判斷者對部分文件的判斷(算 kappa 用,可省略)
輸出  index/                      索引與模型檔;態度預測 predictions.json、分類報告 classifier_report.json、
                                  評估報告 eval_report.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from ir import classify  # noqa: E402
from ir.attitude import LABELS  # noqa: E402
from ir.cluster import LSI  # noqa: E402
from ir.embed import Embeddings  # noqa: E402
from ir.evaluate import evaluate_run, kappa  # noqa: E402
from ir.index import InvertedIndex, SPIMIIndexer  # noqa: E402
from ir.ngram import NgramLM  # noqa: E402
from ir.text import STOPWORDS, add_words, curated_words, features, is_cjk, tokenize  # noqa: E402

DATA, INDEX = BASE / "data", BASE / "index"
MIN_MANUAL = 200   # 人工態度標註滿這麼多筆,才取代語言模型暫代的標註當參考答案
EVAL_MODELS = [
    ("TF-IDF", {"model": "tfidf"}),
    ("BM25", {"model": "bm25"}),
    ("語言模型", {"model": "lm"}),
    ("BIM", {"model": "bim"}),
    ("LSI", {"model": "lsi"}),
    ("詞向量稠密檢索", {"model": "dense"}),
    ("混合檢索(BM25 + 詞向量)", {"model": "hybrid"}),
    ("BM25 + DESM 重排", {"model": "desm"}),
    ("BM25 + 熱度加權", {"model": "bm25", "popularity": True}),
    ("BM25 + 擬相關回饋", {"model": "bm25", "expand": True}),
]
# 每個要比較的設定都貢獻前 10 名進文件池,這樣沒有哪個設定會因為結果沒被判斷過而吃虧
POOL_MODELS = [opts for _, opts in EVAL_MODELS]


def load_posts() -> list[dict]:
    return json.loads((DATA / "posts.json").read_text(encoding="utf-8"))


def write(name: str, obj) -> None:
    (INDEX / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path, default=None):
    """讀不到或內容不完整(例如背景程式正在寫)就回傳 default。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def user_words(posts: list[dict]) -> list[str]:
    words = {w for p in posts for w in (p.get("topic"), p.get("search_topic")) if w}
    return sorted(words)


def add_dictionary(posts: list[dict]) -> list[str]:
    """主題名稱加人工整理的人名暱稱都加進斷詞詞典;搜尋引擎啟動時也做同樣的事,斷詞才會一致。"""
    words = user_words(posts)
    add_words(words)
    add_words(curated_words(DATA), curated=True)
    return words


def build_index(posts: list[dict]) -> None:
    started = time.time()
    INDEX.mkdir(exist_ok=True)
    words = add_dictionary(posts)
    write("userdict.json", words)
    write("doc_ids.json", [p["id"] for p in posts])
    indexer = SPIMIIndexer(block_size=1000)
    for post in posts:
        indexer.add(tokenize(post.get("text") or ""))
    meta = indexer.finish(INDEX)
    ratio = meta["bytes_compressed"] / meta["bytes_uncompressed"]
    print(f"[索引] {meta['n_docs']} 篇、{meta['n_terms']} 個詞項、{meta['n_postings']} 筆 postings、"
          f"{meta['n_blocks']} 個區塊;壓縮後 {meta['bytes_compressed'] / 1024:.0f} KB"
          f"(原本的 {ratio:.0%}),耗時 {time.time() - started:.1f}s")


def all_tokens(posts: list[dict]) -> list[list[str]]:
    add_dictionary(posts)
    return [tokenize(p.get("text") or "") for p in posts]


def build_embeddings(posts: list[dict]) -> None:
    started = time.time()
    index = InvertedIndex(INDEX)

    def usable(term: str) -> bool:  # 停用詞、單一中文字、純數字不學向量
        return term not in STOPWORDS and not term.isdigit() and len(term) >= 2

    emb = Embeddings.build(all_tokens(posts), idf=index.idf, usable=usable)
    emb.save(INDEX / "embed.npz")
    print(f"[詞向量] {len(emb.terms)} 個詞、{emb.w_in.shape[1]} 維,耗時 {time.time() - started:.1f}s")
    frequent = sorted(emb.terms, key=lambda t: -index.cf(t))[:6]
    for term in frequent:
        print(f"         {term}:" + "、".join(n for n, _ in emb.neighbors(term, 6)))


def build_ngram(posts: list[dict]) -> None:
    started = time.time()
    docs = all_tokens(posts)
    train = [d for i, d in enumerate(docs) if i % 10]
    held = [d for i, d in enumerate(docs) if i % 10 == 0]   # 每 10 篇留 1 篇當測試集
    lm = NgramLM(train)
    report = {
        "n_train": len(train), "n_test": len(held), "vocab": lm.vocab_size,
        "perplexity": {
            "unigram(加一平滑)": lm.perplexity(held, "unigram"),
            "bigram(加一平滑)": lm.perplexity(held, "laplace"),
            "bigram(內插 λ=0.3)": lm.perplexity(held, "interp", lam=0.3),
            "bigram(內插 λ=0.5)": lm.perplexity(held, "interp", lam=0.5),
            "bigram(內插 λ=0.7)": lm.perplexity(held, "interp", lam=0.7),
            "bigram(內插 λ=0.9)": lm.perplexity(held, "interp", lam=0.9),
        },
    }
    write("ngram_report.json", report)
    write("ngram.json", NgramLM(docs).export())   # 查詢建議用全部語料
    line = "、".join(f"{k} {v:.0f}" for k, v in report["perplexity"].items())
    print(f"[N-gram] 困惑度:{line},耗時 {time.time() - started:.1f}s")


def build_lsi() -> None:
    started = time.time()
    index = InvertedIndex(INDEX)
    lsi = LSI.build(index, k=100)
    lsi.save(INDEX / "lsi.npz")
    print(f"[LSI] {lsi.doc_vectors.shape[1]} 維、{lsi.term_matrix.shape[0]} 個詞,耗時 {time.time() - started:.1f}s")


def valid_labels(raw) -> dict[str, str]:
    """只留四個態度代碼之一的標註。raw 可以是 {id: label} 或人工標註的 {id: {label, ...}}。"""
    out = {}
    for pid, value in (raw or {}).items():
        label = value.get("label") if isinstance(value, dict) else value
        if label in LABELS:
            out[pid] = label
    return out


def select_gold(manual: dict[str, str], silver: dict[str, str], corpus_ids) -> tuple[dict[str, str], str, int]:
    """決定參考答案:人工標註滿 MIN_MANUAL 筆就只用人工的,否則先用語言模型暫代的標註。

    回傳 (參考答案 {id: label}, "manual" | "silver", 語料內的人工標註數)。
    """
    ids = set(corpus_ids)
    manual = {pid: label for pid, label in manual.items() if pid in ids}
    if len(manual) >= MIN_MANUAL:
        return manual, "manual", len(manual)
    return {pid: label for pid, label in silver.items() if pid in ids}, "silver", len(manual)


def post_label(pid: str, manual: dict[str, str], silver: dict[str, str], gold_source: str,
               predicted: tuple[str, float]) -> dict:
    """單篇貼文顯示的態度:有人工標註一律用人工的;參考答案還是暫代標註時,有暫代標註就用它;其餘用分類器預測。"""
    if pid in manual:
        return {"t": manual[pid], "conf": 1.0, "src": "manual"}
    if gold_source == "silver" and pid in silver:
        return {"t": silver[pid], "conf": 1.0, "src": "silver"}
    label, conf = predicted
    return {"t": label, "conf": round(float(conf), 3), "src": "model"}


def train_classifiers(posts: list[dict]) -> None:
    started = time.time()
    add_dictionary(posts)
    ids = [p["id"] for p in posts]
    manual = valid_labels(read_json(DATA / "labels_manual.json", {}))
    silver = valid_labels(read_json(DATA / "labels_silver.json", {}))
    gold, gold_source, n_manual = select_gold(manual, silver, ids)
    n_silver = sum(pid in silver for pid in ids)
    if len(gold) < 20:
        print(f"[分類] 參考答案只有 {len(gold)} 筆(人工 {n_manual}、暫代 {n_silver}),跳過")
        return
    print(f"[分類] 參考答案:{'人工標註' if gold_source == 'manual' else '語言模型暫代標註'} {len(gold)} 筆"
          f"(人工 {n_manual} 筆,滿 {MIN_MANUAL} 筆才改用人工)")

    feats = [features(p.get("text") or "") for p in posts]
    gold_idx = [i for i, pid in enumerate(ids) if pid in gold]
    gold_ids = [ids[i] for i in gold_idx]
    gold_feats, y = [feats[i] for i in gold_idx], [gold[pid] for pid in gold_ids]

    cv_pred = classify.cv_predict(gold_feats, y)
    cv = classify.cross_validate(gold_feats, y, classes=LABELS, pred=cv_pred)
    best = max((name for name in cv if name != "多數類別基準"), key=lambda name: cv[name]["macro_f1"])
    print("[分類] 5 折交叉驗證 macro-F1:" + "、".join(f"{name} {m['macro_f1']:.3f}" for name, m in cv.items())
          + f" -> 採用 {best}")

    model = next(cls for cls in classify.MODEL_CLASSES if cls.name == best)().fit(gold_feats, y)
    pred, conf = model.predict(feats)
    predictions = [post_label(pid, manual, silver, gold_source, (pred[i], conf[i])) for i, pid in enumerate(ids)]
    nb = classify.NaiveBayes().fit(gold_feats, y)
    top = nb.top_features()

    # LLM zero-shot 和 NB 比較:只看兩邊都有答案的貼文,NB 用交叉驗證的預測(沒看過這篇的模型)才公平
    llm_file = read_json(DATA / "labels_llm.json") or {}
    llm = valid_labels(llm_file.get("labels") if isinstance(llm_file, dict) else None)
    nb_cv = dict(zip(gold_ids, cv_pred["Naive Bayes"]))
    common = [pid for pid in gold_ids if pid in llm]
    llm_report = nb_same = None
    if common:
        truth = [gold[pid] for pid in common]
        llm_report = {"model": llm_file.get("model"), "prompt_version": llm_file.get("prompt_version"),
                      "n": len(common), "metrics": classify.prf(truth, [llm[pid] for pid in common], LABELS)}
        nb_same = classify.prf(truth, [nb_cv[pid] for pid in common], LABELS)
        print(f"[分類] LLM zero-shot({llm_report['model']}, {llm_report['prompt_version']})在 {len(common)} 篇上 "
              f"macro-F1 {llm_report['metrics']['macro_f1']:.3f};同一批貼文 Naive Bayes {nb_same['macro_f1']:.3f}")
    else:
        print("[分類] 還沒有和參考答案重疊的 LLM zero-shot 預測,跳過比較")

    # 諷刺最難判斷,列出 NB 或 LLM 判錯的例子;有 LLM 答案的排前面
    text = {p["id"]: p.get("text") or "" for p in posts}
    wrong = [pid for pid in gold_ids if gold[pid] == "sarcastic"
             and (nb_cv[pid] != "sarcastic" or llm.get(pid, "sarcastic") != "sarcastic")]
    wrong.sort(key=lambda pid: pid not in llm)
    errors = [{"id": pid, "text": text[pid], "gold": gold[pid], "nb": nb_cv[pid], "llm": llm.get(pid)}
              for pid in wrong[:10]]

    report = {
        "labels": list(LABELS),
        "gold_source": gold_source, "min_manual": MIN_MANUAL,
        "n_manual": n_manual, "n_silver": n_silver, "n_gold": len(gold),
        "distribution": {c: y.count(c) for c in LABELS},
        "cv": cv,
        "best": best,
        "llm": llm_report,
        "nb_same_subset": nb_same,
        "top_features": {c: top.get(c, []) for c in LABELS},
        "errors": errors,
    }
    write("predictions.json", predictions)
    write("classifier_report.json", report)
    sources = {s: sum(p["src"] == s for p in predictions) for s in ("manual", "silver", "model")}
    print(f"[分類] 標記全部 {len(posts)} 篇:人工 {sources['manual']}、暫代 {sources['silver']}、"
          f"分類器 {sources['model']},耗時 {time.time() - started:.1f}s")


def run_zeroshot(posts: list[dict]) -> None:
    """用本機 LLM 替態度樣本(data/attitude_sample.json)做 zero-shot 分類,存到 data/labels_llm.json。"""
    from ir.zeroshot import ZeroShotClassifier, label_posts
    ids = set(json.loads((DATA / "attitude_sample.json").read_text(encoding="utf-8")))
    sample = [p for p in posts if p["id"] in ids]
    classifier = ZeroShotClassifier()
    if classifier.model is None:
        print("[zero-shot] 連不上 Ollama 或沒有模型,跳過")
        return
    started = time.time()
    state = label_posts(sample, DATA / "labels_llm.json", classifier,
                        progress=lambda n, total: print(f"[zero-shot] {n}/{total}", flush=True))
    counts = {c: list(state["labels"].values()).count(c) for c in sorted(set(state["labels"].values()))}
    print(f"[zero-shot] {classifier.model} 標了 {len(state['labels'])} 篇:{counts},耗時 {time.time() - started:.0f}s")


def make_pool(depth: int = 10) -> None:
    from ir.engine import SearchEngine
    engine = SearchEngine(BASE)
    queries = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
    by_id = {p["id"]: p for p in engine.posts}
    pool = []
    for q in queries:
        ids: list[str] = []
        for opts in POOL_MODELS:
            for pid in engine.search_ids(q["query"], k=depth, **opts):
                if pid not in ids:
                    ids.append(pid)
        pool.append({"id": q["id"], "query": q["query"], "need": q["need"],
                     "docs": [{"id": pid, "text": by_id[pid]["text"]} for pid in sorted(ids)]})
    (DATA / "pool.json").write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[評估] {len(queries)} 個查詢、共 {sum(len(p['docs']) for p in pool)} 篇待判斷 -> data/pool.json")


def agreement(first: dict, second: dict, min_pairs: int = 1) -> dict | None:
    """兩份 qrels 都判斷過的 (查詢, 文件),比較二元相關(>= 1)的一致率與 kappa;不足 min_pairs 筆回傳 None。"""
    pairs = [(int(first[q][d] >= 1), int(r >= 1)) for q in second if q in first
             for d, r in second[q].items() if d in first[q]]
    if len(pairs) < max(min_pairs, 1):
        return None
    a, b = [x for x, _ in pairs], [y for _, y in pairs]
    return {"n": len(pairs), "agree": sum(x == y for x, y in pairs) / len(pairs), "kappa": kappa(a, b)}


def merge_qrels(llm: dict, manual: dict) -> tuple[dict, int, dict | None]:
    """實際使用的 qrels:語言模型的判斷,再用人工判斷覆蓋同一筆。

    回傳 (合併後的 qrels, 人工判斷筆數, 人工 vs 語言模型的一致性;兩邊都判過的少於 20 筆時為 None)。
    """
    merged = {q: dict(docs) for q, docs in llm.items()}
    for q, docs in (manual or {}).items():
        merged.setdefault(q, {}).update(docs)
    n_manual = sum(len(docs) for docs in (manual or {}).values())
    return merged, n_manual, agreement(llm, manual or {}, min_pairs=20)


def run_eval() -> None:
    if not (DATA / "qrels.json").exists() or not (DATA / "queries.json").exists():
        print("[評估] 找不到 data/qrels.json 或 data/queries.json,跳過")
        return
    from ir.engine import SearchEngine
    engine = SearchEngine(BASE)
    queries = json.loads((DATA / "queries.json").read_text(encoding="utf-8"))
    llm_qrels = json.loads((DATA / "qrels.json").read_text(encoding="utf-8"))
    qrels, n_manual, kappa_manual = merge_qrels(llm_qrels, read_json(DATA / "qrels_manual.json", {}))
    queries = [q for q in queries if q["id"] in qrels]
    report = {
        "n_queries": len(queries),
        "n_judged": sum(len(v) for v in qrels.values()),
        "n_manual_judged": n_manual,
        "n_relevant": sum(1 for v in qrels.values() for r in v.values() if r >= 1),
        "queries": [{"id": q["id"], "query": q["query"]} for q in queries],
        "unjudged_top10": {},
        "models": {},
    }
    print(f"[評估] 相關性判斷 {report['n_judged']} 筆,其中人工 {n_manual} 筆(覆蓋語言模型的判斷)")
    if kappa_manual:
        report["kappa_manual"] = kappa_manual
        print(f"[評估] 人工 vs 語言模型:{kappa_manual['n']} 筆、一致率 {kappa_manual['agree']:.3f}、"
              f"kappa {kappa_manual['kappa']:.3f}")
    second = DATA / "qrels_second.json"
    if second.exists():   # 兩位判斷者都看過的文件,比較二元相關判斷的一致程度(第一位是語言模型)
        agree = agreement(llm_qrels, json.loads(second.read_text(encoding="utf-8")))
        if agree:
            report["kappa"] = agree
            print(f"[評估] 判斷一致性:{agree['n']} 筆、一致率 {agree['agree']:.3f}、kappa {agree['kappa']:.3f}")
    for name, opts in EVAL_MODELS:
        run = {q["id"]: engine.search_ids(q["query"], k=50, **opts) for q in queries}
        report["models"][name] = evaluate_run(run, qrels)
        # 沒被判斷過的文件一律當不相關;這個數字不是 0 就表示該設定的分數被低估
        report["unjudged_top10"][name] = sum(pid not in qrels[qid] for qid, ids in run.items() for pid in ids[:10])
        m = report["models"][name]
        print(f"[評估] {name:<16} P@10 {m['P@10']:.3f}  MAP {m['MAP']:.3f}  NDCG@10 {m['NDCG@10']:.3f}")
    # 冠軍串列(近似前 K):少算多少文件、前 10 名和完整計分差多少
    overlap = scored_fast = scored_full = 0
    for q in queries:
        full = engine.search_ids(q["query"], k=10)
        scored_full += engine.ranker.last_scored
        fast = engine.search_ids(q["query"], k=10, fast=True)
        scored_fast += engine.ranker.last_scored
        overlap += len(set(full) & set(fast)) / max(len(full), 1)
    n = max(len(queries), 1)
    report["champion"] = {"overlap@10": overlap / n, "scored_full": scored_full / n, "scored_fast": scored_fast / n}
    print(f"[評估] 冠軍串列:平均計分 {scored_fast / n:.0f} 篇(完整 {scored_full / n:.0f} 篇),前 10 名重疊 {overlap / n:.0%}")
    write("eval_report.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", default="all",
                        choices=["all", "index", "embed", "ngram", "lsi", "zeroshot", "classify", "pool", "eval"])
    step = parser.parse_args().step
    posts = load_posts()
    if step in ("all", "index"):
        build_index(posts)
    if step in ("all", "embed"):
        build_embeddings(posts)
    if step in ("all", "ngram"):
        build_ngram(posts)
    if step in ("all", "lsi"):
        build_lsi()
    if step in ("all", "classify"):
        train_classifiers(posts)
    if step == "zeroshot":   # 要開著 Ollama,800 篇約 40 分鐘;不在 all 裡面
        run_zeroshot(posts)
    if step == "pool":
        make_pool()
    if step in ("all", "eval"):
        run_eval()


if __name__ == "__main__":
    main()
