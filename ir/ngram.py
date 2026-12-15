"""N-gram 語言模型:機率估計、平滑、困惑度(講義 12-LM;SLP3 第 3 章)。

用在兩個地方:
  1. 系統資訊頁的困惑度比較(unigram / bigram,加一平滑 / 線性內插 / stupid backoff)
  2. 搜尋框的查詢建議:用 bigram 預測使用者下一個可能輸入的詞
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

BOS, EOS = "<s>", "</s>"


class NgramLM:
    def __init__(self, docs: list[list[str]]):
        self.unigram: Counter = Counter()
        self.bigram: dict[str, Counter] = defaultdict(Counter)
        for doc in docs:
            seq = [BOS, *doc, EOS]
            self.unigram.update(seq[1:])            # BOS 只當條件,不當被預測的詞
            for prev, word in zip(seq, seq[1:]):
                self.bigram[prev][word] += 1
        self.context = {prev: sum(c.values()) for prev, c in self.bigram.items()}
        self.total = sum(self.unigram.values())
        self.vocab_size = len(self.unigram) + 1     # 多留一個位置給沒看過的詞

    # -- 機率估計 ------------------------------------------------------------
    def p_unigram(self, word: str) -> float:
        """加一(Laplace)平滑的 unigram。"""
        return (self.unigram.get(word, 0) + 1) / (self.total + self.vocab_size)

    def p_laplace(self, prev: str, word: str) -> float:
        """加一平滑的 bigram:P(w|prev) = (C(prev,w) + 1) / (C(prev) + V)。"""
        return (self.bigram.get(prev, {}).get(word, 0) + 1) / (self.context.get(prev, 0) + self.vocab_size)

    def p_interp(self, prev: str, word: str, lam: float = 0.7) -> float:
        """線性內插:λ·P_ML(w|prev) + (1-λ)·P(w)。"""
        ctx = self.context.get(prev, 0)
        ml = self.bigram[prev].get(word, 0) / ctx if ctx else 0.0
        return lam * ml + (1 - lam) * self.p_unigram(word)

    def s_backoff(self, prev: str, word: str, alpha: float = 0.4) -> float:
        """Stupid backoff:有 bigram 就用相對頻率,沒有就退到 α·unigram。是分數,不是機率。"""
        count = self.bigram.get(prev, {}).get(word, 0)
        return count / self.context[prev] if count else alpha * self.p_unigram(word)

    # -- 評估 ----------------------------------------------------------------
    def perplexity(self, docs: list[list[str]], method: str = "interp", **kw) -> float:
        """PP = exp(-(1/N) Σ log P(w_i | w_{i-1}));越低表示模型越能預測沒看過的文字。"""
        log_sum, n = 0.0, 0
        for doc in docs:
            seq = [BOS, *doc, EOS]
            for prev, word in zip(seq, seq[1:]):
                if method == "unigram":
                    p = self.p_unigram(word)
                elif method == "laplace":
                    p = self.p_laplace(prev, word)
                else:
                    p = self.p_interp(prev, word, **kw)
                log_sum += math.log(p)
                n += 1
        return math.exp(-log_sum / max(n, 1))

    # -- 應用 ----------------------------------------------------------------
    def next_words(self, prev: str, k: int = 5, skip=frozenset()) -> list[str]:
        """prev 後面最常接的詞(查詢建議用)。"""
        following = self.bigram.get(prev)
        if not following:
            return []
        return [w for w, _ in following.most_common(k + len(skip) + 1) if w != EOS and w not in skip][:k]

    def export(self, min_context: int = 3, top: int = 8) -> dict[str, list[str]]:
        """只留查詢建議需要的部分:每個夠常見的詞後面最常接的幾個詞。"""
        return {prev: [w for w, c in following.most_common(top + 1) if w != EOS and c >= 2][:top]
                for prev, following in self.bigram.items()
                if prev != BOS and self.context[prev] >= min_context}
