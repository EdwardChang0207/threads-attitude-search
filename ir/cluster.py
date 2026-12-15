"""分群與潛在語意索引:K-means、LSI(IIR 第 16、18 章)。"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds

from .text import STOPWORDS


# --------------------------------------------------------------------------- K-means
def kmeans(x: np.ndarray, k: int, seed: int = 0, iters: int = 40) -> tuple[np.ndarray, np.ndarray, float]:
    """K-means(IIR 圖 16.5)。x 的每列已做長度正規化,所以歐氏距離等價於餘弦。

    種子用 k-means++ 的方式挑,回傳 (各點的群編號, 質心, RSS)。
    """
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    centers = [x[rng.integers(n)]]
    for _ in range(1, k):
        d2 = np.min([((x - c) ** 2).sum(axis=1) for c in centers], axis=0)
        total = d2.sum()
        centers.append(x[rng.choice(n, p=d2 / total)] if total > 0 else x[rng.integers(n)])
    centroids = np.vstack(centers)
    labels = np.zeros(n, dtype=int)
    for it in range(iters):
        dist = ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = dist.argmin(axis=1)
        if it > 0 and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c in range(k):
            members = x[labels == c]
            if len(members):
                centroids[c] = members.mean(axis=0)
    rss = float(((x - centroids[labels]) ** 2).sum())
    return labels, centroids, rss


def cluster_results(index, doc_ids: list[int], exclude: set[str], seed: int = 0) -> list[dict]:
    """把查詢結果分群,每群用質心權重最高的詞當標籤。"""
    n = len(doc_ids)
    if n < 12:
        return []
    k = 2 if n < 30 else 3 if n < 80 else 4
    df_local: dict[int, int] = {}
    for doc in doc_ids:
        for term_id in index.forward[doc]:
            df_local[term_id] = df_local.get(term_id, 0) + 1
    terms = [
        t for t, df in df_local.items()
        if 2 <= df <= 0.8 * n and index.terms[t] not in STOPWORDS
        and index.terms[t] not in exclude and len(index.terms[t]) >= 2 and not index.terms[t].isdigit()
    ]
    if len(terms) < k:
        return []
    col = {t: j for j, t in enumerate(terms)}
    x = np.zeros((n, len(terms)))
    for r, doc in enumerate(doc_ids):
        for term_id, tf in index.forward[doc].items():
            j = col.get(term_id)
            if j is not None:
                x[r, j] = (1 + math.log(tf)) * index.idf(index.terms[term_id])
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    x = x / norms
    labels, centroids, rss = kmeans(x, k, seed)
    clusters = []
    for c in range(k):
        members = [doc_ids[r] for r in range(n) if labels[r] == c]
        if not members:
            continue
        top = np.argsort(-centroids[c])[:3]
        clusters.append({
            "terms": [index.terms[terms[j]] for j in top if centroids[c][j] > 0],
            "size": len(members),
            "doc_ids": members,
        })
    clusters.sort(key=lambda cl: -cl["size"])
    return clusters


# --------------------------------------------------------------------------- LSI
class LSI:
    """截斷 SVD:C ≈ U_k Σ_k V_kᵀ。文件與查詢都投影到 k 維的潛在語意空間比較。"""

    def __init__(self, doc_vectors: np.ndarray, term_matrix: np.ndarray, term_ids: np.ndarray, singular: np.ndarray):
        self.doc_vectors = doc_vectors      # 已正規化的文件向量 (N × k)
        self.term_matrix = term_matrix      # V_k (詞 × k)
        self.term_ids = term_ids            # 第 j 列對應的全域 term_id
        self.singular = singular
        self.col = {int(t): j for j, t in enumerate(term_ids)}

    @classmethod
    def build(cls, index, k: int = 100, min_df: int = 2) -> "LSI":
        term_ids = np.array([i for i, t in enumerate(index.terms) if index.df(t) >= min_df])
        col = {int(t): j for j, t in enumerate(term_ids)}
        rows, cols, vals = [], [], []
        for doc, tfs in enumerate(index.forward):
            for term_id, tf in tfs.items():
                j = col.get(term_id)
                if j is not None:
                    rows.append(doc)
                    cols.append(j)
                    vals.append((1 + math.log(tf)) * index.idf(index.terms[term_id]))
        a = sparse.csr_matrix((vals, (rows, cols)), shape=(index.n_docs, len(term_ids)))
        norms = np.sqrt(a.multiply(a).sum(axis=1)).A1
        norms[norms == 0] = 1.0
        a = sparse.diags(1.0 / norms) @ a
        k = min(k, min(a.shape) - 1)
        u, s, vt = svds(a.astype(np.float64), k=k, random_state=0)
        order = np.argsort(-s)
        u, s, vt = u[:, order], s[order], vt[order]
        return cls(_unit(u * s), vt.T, term_ids, s)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, doc_vectors=self.doc_vectors.astype(np.float32),
                            term_matrix=self.term_matrix.astype(np.float32),
                            term_ids=self.term_ids, singular=self.singular)

    @classmethod
    def load(cls, path: str | Path) -> "LSI":
        z = np.load(path)
        return cls(z["doc_vectors"], z["term_matrix"], z["term_ids"], z["singular"])

    def fold_in(self, index, query: dict[str, float]) -> np.ndarray | None:
        """把查詢投影到潛在空間:q_k = qᵀ V_k。"""
        vec = np.zeros(self.term_matrix.shape[1])
        hit = False
        for term, weight in query.items():
            entry = index.dictionary.get(term)
            if entry is None:
                continue
            j = self.col.get(index.term_id(term))
            if j is not None:
                vec += weight * index.idf(term) * self.term_matrix[j]
                hit = True
        if not hit:
            return None
        norm = np.linalg.norm(vec)
        return vec / norm if norm else None

    def scores(self, q_vec: np.ndarray) -> np.ndarray:
        return self.doc_vectors @ q_vec

    def similar(self, doc_id: int) -> np.ndarray:
        return self.doc_vectors @ self.doc_vectors[doc_id]


def _unit(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms
