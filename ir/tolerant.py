"""容錯檢索:k-gram 索引、萬用字元查詢、拼字校正(IIR 第 3 章)。"""
from __future__ import annotations

import fnmatch
import re
from collections import Counter, defaultdict


def kgrams(term: str, k: int = 2, boundary: bool = True) -> list[str]:
    s = f"${term}$" if boundary else term
    return [s[i:i + k] for i in range(len(s) - k + 1)]


def edit_distance(a: str, b: str) -> int:
    """Levenshtein 距離(動態規劃,只保留兩列)。"""
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class KGramIndex:
    """k-gram -> 含有該 k-gram 的詞彙。詞彙量不大,啟動時直接在記憶體建。"""

    def __init__(self, vocabulary, k: int = 2):
        self.k = k
        self.terms: list[str] = list(vocabulary)
        self.grams: dict[str, set[int]] = defaultdict(set)
        for i, term in enumerate(self.terms):
            for gram in kgrams(term, k):
                self.grams[gram].add(i)

    # -- 萬用字元 ----------------------------------------------------------
    def wildcard(self, pattern: str, limit: int = 200) -> list[str]:
        """`拉*`、`*車站`、`ip*ne`:先用 k-gram 交集縮小候選,再用樣式過濾掉誤判。"""
        pieces = f"${pattern}$".split("*")
        grams = [g for piece in pieces for g in kgrams(piece, self.k, boundary=False)]
        if grams:
            ids = set.intersection(*(self.grams.get(g, set()) for g in grams))
            candidates = [self.terms[i] for i in ids]
        else:
            candidates = self.terms
        regex = re.compile(fnmatch.translate(pattern))
        return sorted(t for t in candidates if regex.match(t))[:limit]

    # -- 子字串(複合詞) ----------------------------------------------------
    def containing(self, sub: str) -> list[str]:
        """詞彙中包含 sub 的詞,例如「拉麵」->「拉麵店」「豚骨拉麵」。"""
        grams = kgrams(sub, self.k, boundary=False)
        if grams:
            ids = set.intersection(*(self.grams.get(g, set()) for g in grams))
            candidates = [self.terms[i] for i in ids]
        else:
            candidates = self.terms
        return [t for t in candidates if sub in t and t != sub]

    # -- 拼字校正 ----------------------------------------------------------
    def suggest(self, term: str, df, min_jaccard: float = 0.25) -> str | None:
        """term 不在詞典時,找 k-gram 重疊度夠高、編輯距離最小、df 最大的詞。"""
        grams = set(kgrams(term, self.k))
        overlap: Counter = Counter()
        for gram in grams:
            for i in self.grams.get(gram, ()):
                overlap[i] += 1
        max_dist = 1 if len(term) <= 4 else 2
        best = None
        for i, shared in overlap.items():
            cand = self.terms[i]
            if cand == term or abs(len(cand) - len(term)) > max_dist:
                continue
            jaccard = shared / (len(grams) + len(cand) + 1 - shared)
            if jaccard < min_jaccard:
                continue
            dist = edit_distance(term, cand)
            if dist > max_dist:
                continue
            key = (dist, -df(cand))
            if df(cand) >= 2 and (best is None or key < best[0]):
                best = (key, cand)
        return best[1] if best else None


# --------------------------------------------------------------------------- 語音校正
_SOUNDEX = {**dict.fromkeys("bfpv", "1"), **dict.fromkeys("cgjkqsxz", "2"), **dict.fromkeys("dt", "3"),
            "l": "4", **dict.fromkeys("mn", "5"), "r": "6"}


def soundex(term: str) -> str:
    """IIR 3.4 的 Soundex:留首字母,其餘字母換成數字,相鄰相同的數字併成一個,去掉 0,補到四碼。"""
    letters = [c for c in term.lower() if "a" <= c <= "z"]
    if not letters:
        return ""
    digits = [_SOUNDEX.get(c, "0") for c in letters[1:]]
    merged = [d for i, d in enumerate(digits) if i == 0 or d != digits[i - 1]]
    return (letters[0].upper() + "".join(d for d in merged if d != "0") + "000")[:4]


_FUZZY_INITIAL = (("zh", "z"), ("ch", "c"), ("sh", "s"))


def pinyin_key(text: str) -> tuple[str, ...]:
    """中文版的 Soundex:轉成不帶聲調的拼音,再把常混淆的音併成一類(捲舌/不捲舌、ㄣ/ㄥ)。"""
    try:
        from pypinyin import lazy_pinyin
    except ImportError:
        return ()
    out = []
    for syllable in lazy_pinyin(text):
        for a, b in _FUZZY_INITIAL:
            if syllable.startswith(a):
                syllable = b + syllable[len(a):]
        if syllable.endswith("ng"):
            syllable = syllable[:-1]
        out.append(syllable)
    return tuple(out)


def _is_cjk(text: str) -> bool:
    return bool(text) and all("㐀" <= ch <= "鿿" for ch in text)


def phonetic_key(term: str):
    if _is_cjk(term):
        key = pinyin_key(term)
        return ("zh", *key) if key else None
    if term.isascii() and term.isalpha():
        return ("en", soundex(term))
    return None


class PhoneticIndex:
    """發音鍵 -> 詞彙。用來抓「音對字錯」的查詢,例如把「壽司郎」打成「壽司朗」。"""

    def __init__(self, vocabulary, df, min_df: int = 3):
        self.df = df
        self.known = set(vocabulary)
        self.by_key: dict[tuple, list[str]] = defaultdict(list)
        for term in vocabulary:
            if len(term) >= 2 and df(term) >= min_df:
                key = phonetic_key(term)
                if key:
                    self.by_key[key].append(term)

    def sounds_like(self, term: str) -> list[str]:
        """和 term 發音鍵相同的其他詞,常見的排前面。"""
        key = phonetic_key(term)
        cands = [t for t in self.by_key.get(key, ()) if t != term and self._plausible(term, t)] if key else []
        return sorted(cands, key=lambda t: -self.df(t))

    @staticmethod
    def _plausible(term: str, cand: str) -> bool:
        """中文錯字通常只錯一兩個字:候選詞要一樣長,而且大部分的字相同。

        少了這一條,「走勢」會被對到同音類的「週四」。
        """
        if not _is_cjk(term):
            return True
        same = sum(a == b for a, b in zip(term, cand))
        return len(term) == len(cand) and same >= max(1, len(term) - 2)

    def correct(self, text: str, accept=None) -> str | None:
        """在一串中文裡找「不是詞典裡的詞、但讀音和某個常見詞相同」的片段並換掉;長的片段優先。

        accept(片段, 候選詞) 回傳 False 可以否決一次替換(例如片段本身在語料裡就很常見)。
        """
        for size in (4, 3):
            for start in range(len(text) - size + 1):
                piece = text[start:start + size]
                if piece in self.known or not _is_cjk(piece):
                    continue
                cands = self.sounds_like(piece)
                if cands and (accept is None or accept(piece, cands[0])):
                    return text[:start] + cands[0] + text[start + size:]
        return None
