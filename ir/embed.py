"""詞向量:word2vec skip-gram、DESM 重排、稠密檢索(講義 13-Embeddings、RAG;SLP3 第 5、11 章)。

word2vec 是自己用 numpy 寫的 skip-gram + negative sampling(SGNS):
每個詞有兩個向量,IN(當中心詞)與 OUT(當上下文詞)。訓練目標是讓
σ(v_中心 · u_上下文) 對真實的鄰居接近 1、對隨機抽的負樣本接近 0。

檢索上有三種用法:
  neighbors   找語意相近的詞(自動同義詞庫,取代 IIR 9.2.3 的共現矩陣)
  desm        Dual Embedding Space Model:查詢用 IN、文件用 OUT 質心,量「這篇在講不在講這件事」
  dense       靜態詞向量的稠密檢索:查詢與文件都取詞向量平均再算餘弦
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -10.0, 10.0)))


def skipgram_pairs(docs: list[list[int]], window: int, keep: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """產生 (中心詞, 上下文詞) 訓練配對。

    keep[w] 是高頻詞的保留機率(subsampling);視窗大小每個位置隨機取 1..window,
    效果等於離中心越近的詞權重越高。
    """
    centers, contexts = [], []
    for doc in docs:
        doc = [w for w in doc if keep[w] >= 1.0 or rng.random() < keep[w]]
        for i, center in enumerate(doc):
            span = int(rng.integers(1, window + 1))
            for j in range(max(0, i - span), min(len(doc), i + span + 1)):
                if j != i:
                    centers.append(center)
                    contexts.append(doc[j])
    return np.asarray(centers, dtype=np.int64), np.asarray(contexts, dtype=np.int64)


def train_sgns(docs: list[list[int]], vocab_size: int, dim: int = 64, window: int = 5, negative: int = 5,
               epochs: int = 12, lr: float = 0.05, batch: int = 256, subsample: float = 1e-3,
               seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """回傳 (IN 向量, OUT 向量),形狀都是 (vocab_size, dim)。docs 是詞彙編號的串列。"""
    rng = np.random.default_rng(seed)
    counts = np.bincount(np.fromiter((w for d in docs for w in d), dtype=np.int64), minlength=vocab_size).astype(float)
    freq = counts / max(counts.sum(), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        keep = np.where(freq > 0, np.sqrt(subsample / freq) + subsample / freq, 1.0)
    noise = counts ** 0.75                      # 負樣本依 unigram^0.75 抽,壓低高頻詞的比重
    noise_cdf = np.cumsum(noise / noise.sum())

    w_in = (rng.random((vocab_size, dim)) - 0.5) / dim
    w_out = np.zeros((vocab_size, dim))
    total_steps, step = None, 0
    for _ in range(epochs):
        centers, contexts = skipgram_pairs(docs, window, keep, rng)
        if total_steps is None:
            total_steps = max(1, epochs * (len(centers) // batch + 1))
        order = rng.permutation(len(centers))
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            c, o = centers[idx], contexts[idx]
            neg = np.searchsorted(noise_cdf, rng.random((len(idx), negative)))
            rate = lr * max(0.05, 1.0 - step / total_steps)   # 學習率線性遞減
            step += 1
            v, u_pos, u_neg = w_in[c], w_out[o], w_out[neg]
            g_pos = _sigmoid(np.einsum("bd,bd->b", v, u_pos)) - 1.0          # 正樣本:希望 σ → 1
            g_neg = _sigmoid(np.einsum("bd,bkd->bk", v, u_neg))              # 負樣本:希望 σ → 0
            grad_v = g_pos[:, None] * u_pos + np.einsum("bk,bkd->bd", g_neg, u_neg)
            np.add.at(w_out, o, -rate * g_pos[:, None] * v)
            np.add.at(w_out, neg.ravel(), (-rate * g_neg[:, :, None] * v[:, None, :]).reshape(-1, dim))
            np.add.at(w_in, c, -rate * grad_v)
    return w_in, w_out


def _unit(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class Embeddings:
    def __init__(self, terms: list[str], w_in: np.ndarray, w_out: np.ndarray,
                 doc_out: np.ndarray, doc_in: np.ndarray):
        self.terms = terms
        self.term_id = {t: i for i, t in enumerate(terms)}
        self.w_in, self.w_out = _unit(w_in), _unit(w_out)
        self.doc_out = doc_out    # 每篇文件 OUT 向量的質心(DESM 用),已正規化
        self.doc_in = doc_in      # 每篇文件 idf 加權的 IN 向量平均(稠密檢索用),已正規化

    # -- 建置 ----------------------------------------------------------------
    @classmethod
    def build(cls, docs_tokens: list[list[str]], idf, usable, min_count: int = 3, **train_args) -> "Embeddings":
        """docs_tokens:每篇文件的詞序列;idf(term) 給稠密檢索加權;usable(term) 決定哪些詞進詞彙表。"""
        counts: dict[str, int] = {}
        for doc in docs_tokens:
            for tok in doc:
                counts[tok] = counts.get(tok, 0) + 1
        terms = sorted(t for t, c in counts.items() if c >= min_count and usable(t))
        term_id = {t: i for i, t in enumerate(terms)}
        docs = [[term_id[t] for t in doc if t in term_id] for doc in docs_tokens]
        w_in, w_out = train_sgns(docs, len(terms), **train_args)
        unit_in, unit_out = _unit(w_in), _unit(w_out)
        weights = np.array([idf(t) for t in terms])
        doc_out = np.zeros((len(docs), w_in.shape[1]))
        doc_in = np.zeros_like(doc_out)
        for d, ids in enumerate(docs):
            if ids:
                doc_out[d] = unit_out[ids].mean(axis=0)
                doc_in[d] = (unit_in[ids] * weights[ids, None]).sum(axis=0)
        return cls(terms, w_in, w_out, _unit(doc_out), _unit(doc_in))

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, terms=np.array(self.terms, dtype=object), w_in=self.w_in.astype(np.float32),
                            w_out=self.w_out.astype(np.float32), doc_out=self.doc_out.astype(np.float32),
                            doc_in=self.doc_in.astype(np.float32))

    @classmethod
    def load(cls, path: str | Path) -> "Embeddings":
        z = np.load(path, allow_pickle=True)
        return cls([str(t) for t in z["terms"]], z["w_in"].astype(float), z["w_out"].astype(float),
                   z["doc_out"].astype(float), z["doc_in"].astype(float))

    # -- 查詢 ----------------------------------------------------------------
    def __contains__(self, term: str) -> bool:
        return term in self.term_id

    def neighbors(self, term: str, k: int = 8) -> list[tuple[str, float]]:
        """IN 空間裡餘弦最高的詞:分布相似(出現在相似上下文)的詞。"""
        i = self.term_id.get(term)
        if i is None:
            return []
        sims = self.w_in @ self.w_in[i]
        sims[i] = -1.0
        top = np.argpartition(-sims, min(k, len(sims) - 1))[:k]
        return [(self.terms[j], float(sims[j])) for j in sorted(top, key=lambda j: -sims[j])]

    def analogy(self, a: str, b: str, c: str, k: int = 3) -> list[str]:
        """a 之於 b,如同 c 之於 ?(向量 b - a + c 的鄰居)。"""
        ids = [self.term_id.get(t) for t in (a, b, c)]
        if None in ids:
            return []
        target = self.w_in[ids[1]] - self.w_in[ids[0]] + self.w_in[ids[2]]
        sims = self.w_in @ (target / (np.linalg.norm(target) or 1.0))
        sims[ids] = -1.0
        return [self.terms[j] for j in np.argsort(-sims)[:k]]

    def _query_ids(self, query: dict[str, float]) -> tuple[list[int], np.ndarray]:
        pairs = [(self.term_id[t], w) for t, w in query.items() if t in self.term_id and w > 0]
        return [i for i, _ in pairs], np.array([w for _, w in pairs])

    def desm(self, query: dict[str, float]) -> np.ndarray | None:
        """DESM IN-OUT 分數:對每個查詢詞算 cos(IN 向量, 文件 OUT 質心),再取加權平均。"""
        ids, weights = self._query_ids(query)
        if not ids:
            return None
        return (weights @ (self.w_in[ids] @ self.doc_out.T)) / weights.sum()

    def dense(self, query: dict[str, float], idf) -> np.ndarray | None:
        """稠密檢索:查詢向量 = 查詢詞 IN 向量的 idf 加權平均,和每篇文件向量算餘弦。"""
        ids, weights = self._query_ids(query)
        if not ids:
            return None
        weights = weights * np.array([idf(self.terms[i]) for i in ids])
        q = weights @ self.w_in[ids]
        norm = np.linalg.norm(q)
        return None if norm == 0 else self.doc_in @ (q / norm)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """混合檢索:把多個排名合成一個,分數 = Σ 1 / (k + 名次)。不必讓不同模型的分數可比。"""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
