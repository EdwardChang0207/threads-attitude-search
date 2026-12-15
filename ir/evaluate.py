"""檢索評估:Precision@k、MAP、NDCG、R-precision、11 點內插精確率、kappa(IIR 第 8 章)。

qrels 格式:{查詢編號: {文件 id: 相關度}},相關度 0=不相關、1=部分相關、2=高度相關。
二元指標(P@k、AP)把相關度 >= 1 當作相關。
"""
from __future__ import annotations

import math


def precision_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    top = ranked[:k]
    return sum(rels.get(d, 0) >= 1 for d in top) / k


def average_precision(ranked: list[str], rels: dict[str, int]) -> float:
    n_rel = sum(v >= 1 for v in rels.values())
    if not n_rel:
        return 0.0
    hits, total = 0, 0.0
    for i, doc in enumerate(ranked, 1):
        if rels.get(doc, 0) >= 1:
            hits += 1
            total += hits / i
    return total / n_rel


def ndcg_at_k(ranked: list[str], rels: dict[str, int], k: int = 10) -> float:
    def dcg(gains):
        return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(gains, 1))
    ideal = dcg(sorted(rels.values(), reverse=True)[:k])
    return dcg([rels.get(d, 0) for d in ranked[:k]]) / ideal if ideal else 0.0


def r_precision(ranked: list[str], rels: dict[str, int]) -> float:
    """前 R 名裡的相關比例,R 是這個查詢的相關文件總數。"""
    n_rel = sum(v >= 1 for v in rels.values())
    return sum(rels.get(d, 0) >= 1 for d in ranked[:n_rel]) / n_rel if n_rel else 0.0


def interpolated_precision(ranked: list[str], rels: dict[str, int], levels: int = 11) -> list[float]:
    """召回率 0.0, 0.1, …, 1.0 上的內插精確率:該召回率以後能達到的最高精確率。"""
    n_rel = sum(v >= 1 for v in rels.values())
    points, hits = [], 0
    for i, doc in enumerate(ranked, 1):
        if rels.get(doc, 0) >= 1:
            hits += 1
            points.append((hits / n_rel, hits / i))
    return [max((p for r, p in points if r >= level / (levels - 1) - 1e-9), default=0.0) for level in range(levels)]


def kappa(judge_a: list[int], judge_b: list[int]) -> float:
    """兩位判斷者的一致程度,扣掉碰巧一致的部分:κ = (P(A) − P(E)) / (1 − P(E))。

    P(E) 用兩人合併後的邊際分布估計(IIR 8.5)。輸入是 0/1 的相關判斷。
    """
    n = len(judge_a)
    if not n:
        return 0.0
    agree = sum(a == b for a, b in zip(judge_a, judge_b)) / n
    p_rel = (sum(judge_a) + sum(judge_b)) / (2 * n)
    expected = p_rel ** 2 + (1 - p_rel) ** 2
    return (agree - expected) / (1 - expected) if expected < 1 else 1.0


def evaluate_run(run: dict[str, list[str]], qrels: dict[str, dict[str, int]], k: int = 10) -> dict:
    """run: {查詢編號: 排序後的文件 id}。回傳各指標對所有查詢的平均與逐題數字。"""
    per_query, curves = {}, []
    for qid, rels in qrels.items():
        ranked = run.get(qid, [])
        per_query[qid] = {
            "p@10": precision_at_k(ranked, rels, k),
            "ap": average_precision(ranked, rels),
            "ndcg@10": ndcg_at_k(ranked, rels, k),
            "r-prec": r_precision(ranked, rels),
        }
        curves.append(interpolated_precision(ranked, rels))
    n = max(len(per_query), 1)
    return {
        "R-prec": sum(m["r-prec"] for m in per_query.values()) / n,
        "interp11": [sum(c[i] for c in curves) / n for i in range(11)],
        "P@10": sum(m["p@10"] for m in per_query.values()) / n,
        "MAP": sum(m["ap"] for m in per_query.values()) / n,
        "NDCG@10": sum(m["ndcg@10"] for m in per_query.values()) / n,
        "per_query": per_query,
    }
