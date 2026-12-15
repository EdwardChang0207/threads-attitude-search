"""倒排索引:SPIMI 建置、位置索引、可變位元組壓縮(IIR 第 1、2、4、5 章)。

磁碟格式
--------
postings.bin     每個詞項一段 VB 編碼:df, 然後每筆 posting 是
                 (docID 間距, tf, 位置間距 × tf)
dictionary.json  term -> [offset, nbytes, df, cf]
meta.json        文件數、文件長度、lnc 向量長度、統計數字
forward.json     每篇文件的 [[term_id, tf], ...],給相關回饋/分群/分類用
"""
from __future__ import annotations

import heapq
import json
import math
import pickle
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


# --------------------------------------------------------------------------- VB 編碼
def vb_encode_number(n: int) -> bytes:
    out = bytearray()
    while True:
        out.insert(0, n % 128)
        if n < 128:
            break
        n //= 128
    out[-1] += 128  # 最後一個位元組的最高位設 1 當結束記號
    return bytes(out)


def vb_encode(numbers) -> bytes:
    return b"".join(vb_encode_number(n) for n in numbers)


def vb_decode(data: bytes) -> list[int]:
    numbers, n = [], 0
    for byte in data:
        if byte < 128:
            n = 128 * n + byte
        else:
            numbers.append(128 * n + byte - 128)
            n = 0
    return numbers


# --------------------------------------------------------------------------- gamma 編碼
def gamma_encode(numbers) -> str:
    """Elias gamma 碼(IIR 5.3.2),回傳位元字串。n ≥ 1:先用 unary 寫 offset 的長度,再寫 offset。

    offset 是 n 的二進位去掉最高位的 1,例如 13 = 1101 -> offset 101 -> 1110 101。
    """
    out = []
    for n in numbers:
        offset = bin(n)[3:]
        out.append("1" * len(offset) + "0" + offset)
    return "".join(out)


def gamma_decode(bits: str) -> list[int]:
    numbers, i = [], 0
    while i < len(bits):
        length = 0
        while bits[i] == "1":
            length += 1
            i += 1
        i += 1  # 跳過 unary 結尾的 0
        numbers.append(int("1" + bits[i:i + length], 2))
        i += length
    return numbers


def gamma_bits(n: int) -> int:
    return 2 * (n.bit_length() - 1) + 1


# --------------------------------------------------------------------------- 詞典壓縮
def front_encode(terms: list[str]) -> bytes:
    """前置編碼(IIR 5.2.2):排序後相鄰的詞常有共同開頭,只存和前一個詞不同的尾巴。

    每個詞存成 (和前一個詞共用的位元組數, 尾巴長度, 尾巴)。
    """
    out, prev = bytearray(), b""
    for term in terms:
        cur = term.encode("utf-8")
        shared = 0
        while shared < min(len(prev), len(cur)) and prev[shared] == cur[shared]:
            shared += 1
        out += vb_encode_number(shared) + vb_encode_number(len(cur) - shared) + cur[shared:]
        prev = cur
    return bytes(out)


def front_decode(data: bytes) -> list[str]:
    terms, prev, i = [], b"", 0

    def read() -> int:
        nonlocal i
        n = 0
        while data[i] < 128:
            n = 128 * n + data[i]
            i += 1
        n = 128 * n + data[i] - 128
        i += 1
        return n

    while i < len(data):
        shared, rest = read(), read()
        prev = prev[:shared] + data[i:i + rest]
        i += rest
        terms.append(prev.decode("utf-8"))
    return terms


def dictionary_sizes(terms: list[str], block: int = 4, width: int = 24) -> dict[str, int]:
    """詞典四種存法的位元組數(IIR 表 5.2 的算法)。每個詞另有 4 位元組 df 和 4 位元組 postings 指標。"""
    n = len(terms)
    text = sum(len(t.encode("utf-8")) for t in terms)
    n_blocks = -(-n // block)
    front = sum(len(front_encode(terms[i:i + block])) for i in range(0, n, block))
    return {
        "fixed": n * (width + 8),                    # 每個詞固定 24 位元組
        "string": text + n * (3 + 8),                # 所有詞接成一個長字串,每個詞一個 3 位元組指標
        "blocked": text + n * (1 + 8) + n_blocks * 3,  # 每 4 個詞一個指標,詞前面加 1 位元組長度
        "front": front + n * 8 + n_blocks * 3,       # 區塊內再做前置編碼
    }


# --------------------------------------------------------------------------- postings
@dataclass
class Postings:
    doc_ids: list[int]
    tfs: list[int]
    positions: list[list[int]]

    def __len__(self) -> int:
        return len(self.doc_ids)


def postings_numbers(postings: list[tuple[int, list[int]]]) -> list[int]:
    """postings: 依 docID 排序的 [(doc_id, [positions...])] -> 要寫進磁碟的整數序列(間距)。"""
    numbers = [len(postings)]
    prev_doc = 0
    for doc_id, positions in postings:
        numbers.append(doc_id - prev_doc)
        numbers.append(len(positions))
        prev_pos = 0
        for pos in positions:
            numbers.append(pos - prev_pos)
            prev_pos = pos
        prev_doc = doc_id
    return numbers


def encode_postings(postings: list[tuple[int, list[int]]]) -> bytes:
    return vb_encode(postings_numbers(postings))


def decode_postings(data: bytes) -> Postings:
    numbers = vb_decode(data)
    df, i, doc = numbers[0], 1, 0
    doc_ids, tfs, positions = [], [], []
    for _ in range(df):
        doc += numbers[i]
        tf = numbers[i + 1]
        pos, plist = 0, []
        for gap in numbers[i + 2:i + 2 + tf]:
            pos += gap
            plist.append(pos)
        doc_ids.append(doc)
        tfs.append(tf)
        positions.append(plist)
        i += 2 + tf
    return Postings(doc_ids, tfs, positions)


# --------------------------------------------------------------------------- SPIMI
class SPIMIIndexer:
    """Single-pass in-memory indexing:每個區塊各自建詞典,寫到磁碟後再合併。"""

    def __init__(self, block_size: int = 1000, tmp_dir: str | None = None):
        self.block_size = block_size
        self._tmp = tempfile.TemporaryDirectory(dir=tmp_dir)
        self._block: dict[str, list[tuple[int, list[int]]]] = defaultdict(list)
        self._docs_in_block = 0
        self._block_paths: list[Path] = []
        self.doc_len: list[int] = []
        self.doc_tf: list[Counter] = []
        self._seen: set[str] = set()
        self._tokens_seen = 0
        self.heaps: list[tuple[int, int]] = []  # (看過的詞數, 詞彙量) 取樣

    def add(self, tokens: list[str]) -> int:
        """加入一篇文件,回傳它的 docID(依加入順序遞增)。"""
        doc_id = len(self.doc_len)
        positions: dict[str, list[int]] = defaultdict(list)
        for pos, tok in enumerate(tokens):
            positions[tok].append(pos)
        for term, plist in positions.items():
            self._block[term].append((doc_id, plist))
        self.doc_len.append(len(tokens))
        self.doc_tf.append(Counter({t: len(p) for t, p in positions.items()}))
        self._seen.update(positions)
        self._tokens_seen += len(tokens)
        if (doc_id + 1) % 200 == 0:
            self.heaps.append((self._tokens_seen, len(self._seen)))
        self._docs_in_block += 1
        if self._docs_in_block >= self.block_size:
            self._flush()
        return doc_id

    def _flush(self) -> None:
        if not self._block:
            return
        path = Path(self._tmp.name) / f"block_{len(self._block_paths):04d}.pkl"
        with path.open("wb") as fh:
            pickle.dump(sorted(self._block.items()), fh)  # 區塊內依詞項排序
        self._block_paths.append(path)
        self._block = defaultdict(list)
        self._docs_in_block = 0

    def _merged(self):
        """多路合併各區塊;同一詞項的 postings 依區塊順序串接,docID 自然遞增。"""
        streams = []
        for path in self._block_paths:
            with path.open("rb") as fh:
                streams.append(pickle.load(fh))
        current, acc = None, []
        for term, postings in heapq.merge(*streams, key=lambda item: item[0]):
            if term != current:
                if current is not None:
                    yield current, acc
                current, acc = term, []
            acc.extend(postings)
        if current is not None:
            yield current, acc

    def finish(self, out_dir: str | Path) -> dict:
        self._flush()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        dictionary: dict[str, list[int]] = {}
        n_postings = n_ints = bits_gamma = 0
        with (out / "postings.bin").open("wb") as fh:
            offset = 0
            for term, postings in self._merged():
                numbers = postings_numbers(postings)
                data = vb_encode(numbers)
                bits_gamma += sum(gamma_bits(n + 1) for n in numbers)  # gamma 不能表示 0,全部加 1
                cf = sum(len(p) for _, p in postings)
                dictionary[term] = [offset, len(data), len(postings), cf]
                fh.write(data)
                offset += len(data)
                n_postings += len(postings)
                n_ints += 1 + 2 * len(postings) + cf
        (out / "dictionary.json").write_text(json.dumps(dictionary, ensure_ascii=False), encoding="utf-8")

        term_ids = {term: i for i, term in enumerate(dictionary)}
        forward = [[[term_ids[t], tf] for t, tf in counter.items()] for counter in self.doc_tf]
        (out / "forward.json").write_text(json.dumps(forward), encoding="utf-8")

        n_docs = len(self.doc_len)
        norms = [math.sqrt(sum((1 + math.log(tf)) ** 2 for tf in c.values())) or 1.0 for c in self.doc_tf]
        total_tokens = sum(self.doc_len)
        ranked = sorted((v[3] for v in dictionary.values()), reverse=True)
        zipf = [[rank, ranked[rank - 1]] for rank in _log_spaced(len(ranked))]
        meta = {
            "n_docs": n_docs,
            "doc_len": self.doc_len,
            "doc_norm": norms,
            "avgdl": total_tokens / max(n_docs, 1),
            "total_tokens": total_tokens,
            "n_terms": len(dictionary),
            "n_postings": n_postings,
            "n_blocks": len(self._block_paths),
            "block_size": self.block_size,
            "bytes_uncompressed": 4 * n_ints,  # 每個整數用固定 4 位元組存的大小
            "bytes_compressed": offset,
            "bytes_gamma": -(-bits_gamma // 8),
            "dictionary_bytes": dictionary_sizes(list(dictionary)),
            "heaps": self.heaps,
            "zipf": zipf,
        }
        (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        self._tmp.cleanup()
        return meta


def _log_spaced(n: int, points: int = 60) -> list[int]:
    if n <= 0:
        return []
    ranks = {1, n}
    for i in range(points):
        ranks.add(max(1, min(n, round(n ** (i / (points - 1))))))
    return sorted(ranks)


# --------------------------------------------------------------------------- 讀取
class InvertedIndex:
    """查詢時用的索引:詞典在記憶體,postings 保持壓縮,用到才解碼並快取。"""

    def __init__(self, index_dir: str | Path):
        d = Path(index_dir)
        self.dictionary: dict[str, list[int]] = json.loads((d / "dictionary.json").read_text(encoding="utf-8"))
        self.meta: dict = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self._raw = (d / "postings.bin").read_bytes()
        self._cache: dict[str, Postings] = {}
        self.terms: list[str] = list(self.dictionary)
        self._term_ids: dict[str, int] = {term: i for i, term in enumerate(self.terms)}
        self.n_docs: int = self.meta["n_docs"]
        self.doc_len: list[int] = self.meta["doc_len"]
        self.doc_norm: list[float] = self.meta["doc_norm"]
        self.avgdl: float = self.meta["avgdl"]
        self.total_tokens: int = self.meta["total_tokens"]
        forward = json.loads((d / "forward.json").read_text(encoding="utf-8"))
        self.forward: list[dict[int, int]] = [dict(pairs) for pairs in forward]

    def __contains__(self, term: str) -> bool:
        return term in self.dictionary

    def term_id(self, term: str) -> int:
        return self._term_ids[term]

    def df(self, term: str) -> int:
        entry = self.dictionary.get(term)
        return entry[2] if entry else 0

    def cf(self, term: str) -> int:
        entry = self.dictionary.get(term)
        return entry[3] if entry else 0

    def postings(self, term: str) -> Postings | None:
        cached = self._cache.get(term)
        if cached is not None:
            return cached
        entry = self.dictionary.get(term)
        if entry is None:
            return None
        offset, nbytes = entry[0], entry[1]
        decoded = decode_postings(self._raw[offset:offset + nbytes])
        self._cache[term] = decoded
        return decoded

    def all_docs(self) -> list[int]:
        return list(range(self.n_docs))

    def idf(self, term: str) -> float:
        df = self.df(term)
        return math.log(self.n_docs / df) if df else 0.0
