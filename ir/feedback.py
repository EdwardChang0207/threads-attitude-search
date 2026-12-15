"""相關回饋與查詢擴展:Rocchio(IIR 第 9 章)。"""
from __future__ import annotations

import math

from .text import STOPWORDS


def doc_vector(index, doc_id: int) -> dict[int, float]:
    """文件的 tf-idf 向量(term_id -> 權重),已做長度正規化。"""
    vec = {}
    for term_id, tf in index.forward[doc_id].items():
        idf = index.idf(index.terms[term_id])
        if idf > 0:
            vec[term_id] = (1 + math.log(tf)) * idf
    norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
    return {t: w / norm for t, w in vec.items()}


def centroid(index, doc_ids) -> dict[int, float]:
    acc: dict[int, float] = {}
    for doc in doc_ids:
        for term_id, w in doc_vector(index, doc).items():
            acc[term_id] = acc.get(term_id, 0.0) + w
    n = max(len(doc_ids), 1)
    return {t: w / n for t, w in acc.items()}


def _usable(term: str) -> bool:
    return term not in STOPWORDS and len(term) >= 2 and not term.isdigit()


def rocchio_expand(index, query: dict[str, float], relevant_docs, n_terms: int = 5,
                   alpha: float = 1.0, beta: float = 0.75, nonrelevant_docs=(), gamma: float = 0.15,
                   min_support: int | None = None) -> tuple[dict[str, float], list[str]]:
    """q' = α·q + β·(相關文件質心) − γ·(不相關文件質心)。只保留權重最高的 n_terms 個新詞。

    擬相關回饋:relevant_docs 是初次檢索的前幾名,沒有不相關文件。
    明確相關回饋:兩組文件都由使用者勾選;γ 比 β 小,因為正面回饋比負面回饋可靠。
    回傳 (擴展後的查詢, 新增的詞)。
    """
    relevant_docs = list(relevant_docs)
    cen = centroid(index, relevant_docs)
    negative = centroid(index, list(nonrelevant_docs)) if nonrelevant_docs else {}
    support: dict[int, int] = {}
    for doc in relevant_docs:
        for term_id in index.forward[doc]:
            support[term_id] = support.get(term_id, 0) + 1
    if min_support is None:
        min_support = 2 if len(relevant_docs) >= 3 else 1  # 只在一篇裡出現的詞多半是雜訊
    candidates = [
        (beta * w - gamma * negative.get(t, 0.0), index.terms[t]) for t, w in cen.items()
        if index.terms[t] not in query and _usable(index.terms[t]) and support[t] >= min_support
    ]
    candidates = [c for c in candidates if c[0] > 0]
    candidates.sort(reverse=True)
    top = candidates[:n_terms]
    if not top:
        return dict(query), []
    max_w = top[0][0]
    expanded = {t: alpha * w for t, w in query.items()}
    for w, term in top:
        expanded[term] = beta * (w / max_w)
    return expanded, [term for _, term in top]


def like_this_query(index, doc_id: int, n_terms: int = 25) -> dict[str, float]:
    """「找相似貼文」:拿這篇文件權重最高的詞當查詢。"""
    vec = doc_vector(index, doc_id)
    top = sorted(((w, t) for t, w in vec.items() if _usable(index.terms[t])), reverse=True)[:n_terms]
    return {index.terms[t]: w for w, t in top}
