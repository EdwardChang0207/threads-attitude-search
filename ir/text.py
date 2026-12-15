"""文字前處理:正規化、斷詞、停用詞(IIR 第 2 章)。

中文沒有空白分隔,這裡用 jieba 斷詞,再把語料裡的主題名稱加進詞典,
讓「沈伯洋」「壽司郎」這類專有名詞不會被切碎。英數字則照一般做法轉小寫。
"""
from __future__ import annotations

import re
import unicodedata

import jieba

jieba.setLogLevel(60)

_URL = re.compile(r"https?://\S+|www\.\S+")
# 常見異體字統一(等同英文的 case folding / 等價類)
_VARIANTS = str.maketrans({"臺": "台", "裏": "裡", "爲": "為", "衆": "眾", "麪": "麵", "綫": "線", "甚": "什"})
_RUN = re.compile(
    r"(?P<cjk>[㐀-䶿一-鿿]+)"
    r"|(?P<kana>[぀-ヿ]+)"
    r"|(?P<hangul>[가-힯]+)"
    r"|(?P<word>[a-z0-9]+(?:['._-][a-z0-9]+)*)"
)
_EMOJI = re.compile(r"[\U0001F300-\U0001FAFF☀-➿❤⭐]")

STOPWORDS = frozenset(
    """
    的 了 是 我 你 他 她 它 們 我們 你們 他們 也 都 就 在 有 和 與 及 或 而 但 不 沒 沒有 很 太 好
    這 那 這個 那個 這些 那些 這樣 那樣 什麼 怎麼 為什麼 哪 誰 啊 吧 呢 嗎 啦 喔 哦 欸 耶 呀 嘛 哈
    一 一個 個 上 下 中 大 小 多 少 人 會 要 去 來 到 說 看 想 給 讓 被 把 對 從 跟 還 又 再 才 只
    可以 因為 所以 如果 雖然 但是 然後 還是 就是 真的 其實 已經 自己 大家 今天 現在 時候 知道 覺得 可能
    著 過 得 地 之 以 於 為 所 並 等 更 最 能 用 做 吃 啥 嗎 麼 之後 之前 一下 一直 一起 有點 比較
    a an the of to in on for and or is are was were be been it this that with as at by from i you he she we they
    my your me so if not no do does did have has had just but can will would
    """.split()
)


def normalize(text: str) -> str:
    """NFKC(全形轉半形)、去網址、轉小寫、異體字統一。"""
    text = unicodedata.normalize("NFKC", text or "")
    text = _URL.sub(" ", text)
    return text.lower().translate(_VARIANTS)


def add_words(words, curated: bool = False) -> None:
    """把領域詞彙加進斷詞詞典。建索引與查詢時必須用同一份詞表。

    主題名稱(curated=False)只收 2–3 個字的,多為專有名詞;更長的主題多半是複合詞,交給斷詞器切。
    人工整理的人名與暱稱(curated=True,來自 data/userdict.txt)不限長度,整理的人已經確認過是一個詞。
    """
    for word in words:
        word = normalize(word).strip()
        if not re.fullmatch(r"[㐀-䶿一-鿿]+", word):
            continue
        if curated and len(word) >= 2:
            jieba.add_word(word, freq=2000000)
        elif 2 <= len(word) <= 3:
            jieba.add_word(word, freq=200000)


def curated_words(data_dir) -> list[str]:
    """讀 data/userdict.txt:一行一個人名或網路暱稱,# 開頭是註解。檔案不存在就回傳空串列。"""
    from pathlib import Path
    path = Path(data_dir) / "userdict.txt"
    if not path.exists():
        return []
    lines = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line]


_HASHTAG = re.compile(r"[##]([^\s##]+)")


def hashtags(text: str) -> list[str]:
    """貼文裡的 hashtag(去掉 #、正規化、去掉結尾標點),依出現順序、不重複。和內文分開存成一個欄位。"""
    out: list[str] = []
    for raw in _HASHTAG.findall(unicodedata.normalize("NFKC", text or "")):
        tag = re.sub(r"[^0-9a-z㐀-䶿一-鿿_]+$", "", normalize(raw))
        if tag and tag not in out:
            out.append(tag)
    return out


def emojis(text: str) -> list[str]:
    """貼文裡出現過的表情符號(不重複)。斷詞時會被丟掉,所以另外存成一個欄位。"""
    return list(dict.fromkeys(_EMOJI.findall(text or "")))


def tokenize(text: str) -> list[str]:
    """回傳詞項串列;詞項在串列中的位置就是位置索引用的 position。"""
    tokens: list[str] = []
    for match in _RUN.finditer(normalize(text)):
        if match.lastgroup == "cjk":
            tokens.extend(tok for tok in jieba.lcut(match.group(), HMM=True) if tok.strip())
        else:
            tokens.append(match.group())
    return tokens


def content_terms(tokens) -> list[str]:
    """去掉停用詞,給排序式查詢與分類特徵用。"""
    return [tok for tok in tokens if tok not in STOPWORDS]


def features(text: str) -> list[str]:
    """分類用特徵:實詞、字元 bigram、表情符號、標點線索。"""
    norm = normalize(text)
    feats = content_terms(tokenize(text))
    for run in re.findall(r"[㐀-䶿一-鿿]+", norm):
        feats.extend(f"c2:{run[i:i + 2]}" for i in range(len(run) - 1))
    feats.extend(f"emo:{ch}" for ch in _EMOJI.findall(text or ""))
    if "!" in norm:
        feats.append("p:!")
    if "?" in norm:
        feats.append("p:?")
    if "..." in norm or "…" in norm:
        feats.append("p:...")
    return feats


def is_cjk(term: str) -> bool:
    return bool(term) and all("㐀" <= ch <= "鿿" for ch in term)
