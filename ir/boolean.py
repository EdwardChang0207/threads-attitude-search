"""布林檢索:postings 合併、片語查詢、查詢剖析(IIR 第 1、2 章)。

語法
----
    拉麵 AND 台北          兩個都要有(相鄰的詞預設也是 AND)
    拉麵 OR 烏龍麵
    拉麵 AND NOT 泡麵
    "台北車站"             片語:詞要相鄰
    拉*  *車站             萬用字元
    (拉麵 OR 壽司) AND 台北
    拉麵 /5 推薦           鄰近查詢:兩個詞相距不超過 5 個詞(不分先後)
    author:帳號  topic:主題  欄位條件(參數索引)
    attitude:critical  態度:批評  tag:好市多  標籤:好市多  #好市多
運算子必須是大寫的 AND / OR / NOT。優先順序 NOT > AND > OR。
"""
from __future__ import annotations

import math
import re

from .attitude import ZH
from .text import hashtags, normalize, tokenize

_QUOTES = str.maketrans({ch: '"' for ch in "“”„‟「」『』"})
_LEX = re.compile(r'\s*(?:(?P<lp>\()|(?P<rp>\))|"(?P<phrase>[^"]*)"|(?P<word>[^\s()"]+))')
OPERATORS = {"AND", "OR", "NOT"}
_NEAR = re.compile(r"/(\d+)")
_FIELD_WORDS = "author|topic|attitude|tag|作者|主題|態度|標籤"
_FIELD = re.compile(rf"({_FIELD_WORDS})[::](.+)", re.IGNORECASE)
FIELD_NAMES = {"author": "author", "作者": "author", "topic": "topic", "主題": "topic",
               "attitude": "attitude", "態度": "attitude", "tag": "tag", "標籤": "tag"}
_ATTITUDE_OF = {zh: code for code, zh in ZH.items()}  # 態度可以寫代碼或中文名稱


# --------------------------------------------------------------------------- 合併演算法
def intersect(a: list[int], b: list[int]) -> list[int]:
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return out


def intersect_with_skips(a: list[int], b: list[int], counter: list[int] | None = None) -> list[int]:
    """帶跳躍指標的交集(IIR 圖 2.10)。每 √L 個位置放一個指標,目標還在後面就整段跳過。

    counter[0] 會累加比較次數,用來和一般的合併比較。
    """
    out, i, j, steps = [], 0, 0, 0
    skip_a, skip_b = int(math.sqrt(len(a))) or 1, int(math.sqrt(len(b))) or 1
    while i < len(a) and j < len(b):
        steps += 1
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            if i % skip_a == 0 and i + skip_a < len(a) and a[i + skip_a] <= b[j]:
                while i % skip_a == 0 and i + skip_a < len(a) and a[i + skip_a] <= b[j]:
                    i += skip_a
                    steps += 1
            else:
                i += 1
        else:
            if j % skip_b == 0 and j + skip_b < len(b) and b[j + skip_b] <= a[i]:
                while j % skip_b == 0 and j + skip_b < len(b) and b[j + skip_b] <= a[i]:
                    j += skip_b
                    steps += 1
            else:
                j += 1
    if counter is not None:
        counter[0] += steps
    return out


def merge_steps(a: list[int], b: list[int]) -> int:
    """一般合併交集走的步數(沒有跳躍指標時的比較次數)。"""
    i = j = steps = 0
    while i < len(a) and j < len(b):
        steps += 1
        if a[i] == b[j]:
            i += 1
            j += 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return steps


def union(a: list[int], b: list[int]) -> list[int]:
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            out.append(a[i])
            i += 1
            j += 1
        elif a[i] < b[j]:
            out.append(a[i])
            i += 1
        else:
            out.append(b[j])
            j += 1
    out.extend(a[i:])
    out.extend(b[j:])
    return out


def difference(a: list[int], b: list[int]) -> list[int]:
    """a AND NOT b"""
    out, i, j = [], 0, 0
    while i < len(a):
        if j >= len(b) or a[i] < b[j]:
            out.append(a[i])
            i += 1
        elif a[i] == b[j]:
            i += 1
            j += 1
        else:
            j += 1
    return out


def phrase_docs(index, tokens: list[str]) -> list[int]:
    """位置索引的片語查詢:逐詞做位置交集,要求下一個詞剛好在前一個詞的後一格。"""
    first = index.postings(tokens[0])
    if first is None:
        return []
    docs = first.doc_ids
    ends = [set(p) for p in first.positions]  # 每篇文件裡目前片語結尾的位置
    for token in tokens[1:]:
        nxt = index.postings(token)
        if nxt is None:
            return []
        new_docs, new_ends, i, j = [], [], 0, 0
        while i < len(docs) and j < len(nxt.doc_ids):
            if docs[i] == nxt.doc_ids[j]:
                hits = {p for p in nxt.positions[j] if p - 1 in ends[i]}
                if hits:
                    new_docs.append(docs[i])
                    new_ends.append(hits)
                i += 1
                j += 1
            elif docs[i] < nxt.doc_ids[j]:
                i += 1
            else:
                j += 1
        docs, ends = new_docs, new_ends
        if not docs:
            break
    return docs


def proximity_docs(index, a: str, b: str, k: int) -> list[int]:
    """鄰近查詢 a /k b(IIR 圖 2.12):兩個詞都出現、且有一組位置相距不超過 k 的文件。"""
    pa, pb = index.postings(a), index.postings(b)
    if pa is None or pb is None:
        return []
    out, i, j = [], 0, 0
    while i < len(pa.doc_ids) and j < len(pb.doc_ids):
        if pa.doc_ids[i] == pb.doc_ids[j]:
            xs, ys, x, y = pa.positions[i], pb.positions[j], 0, 0
            while x < len(xs) and y < len(ys):  # 兩個位置串列都已排序,用雙指標找最近的一對
                if abs(xs[x] - ys[y]) <= k:
                    out.append(pa.doc_ids[i])
                    break
                if xs[x] < ys[y]:
                    x += 1
                else:
                    y += 1
            i += 1
            j += 1
        elif pa.doc_ids[i] < pb.doc_ids[j]:
            i += 1
        else:
            j += 1
    return out


# --------------------------------------------------------------------------- 剖析
def has_operators(query: str) -> bool:
    q = query.translate(_QUOTES)
    return bool(re.search(rf'(?<!\S)(AND|OR|NOT)(?!\S)|["()*]|(?<!\S)/\d+(?!\S)|(?<!\S)(?:{_FIELD_WORDS})[::]\S', q))


def _lex(query: str):
    query = query.translate(_QUOTES).replace("(", "(").replace(")", ")")
    pos = 0
    while pos < len(query):
        m = _LEX.match(query, pos)
        if not m or m.end() == pos:
            break
        pos = m.end()
        if m.lastgroup == "lp":
            yield ("(", None)
        elif m.lastgroup == "rp":
            yield (")", None)
        elif m.lastgroup == "phrase":
            yield ("PHRASE", m.group("phrase"))
        elif m.group("word") in OPERATORS:
            yield (m.group("word"), None)
        elif _NEAR.fullmatch(m.group("word")):
            yield ("NEAR", int(m.group("word")[1:]))
        else:
            yield ("WORD", m.group("word"))


def _atom(kind: str, value: str):
    if kind == "WORD" and value[:1] in "##":   # 布林查詢裡的 #標籤 就是 tag: 欄位
        value = "tag:" + value[1:]
    field = _FIELD.fullmatch(value) if kind == "WORD" else None
    if field:
        name, raw = FIELD_NAMES[field.group(1).lower()], field.group(2)
        if name == "tag":   # 和建欄位索引時同一套正規化
            tags = hashtags("#" + raw.lstrip("##"))
            return ("field", "tag", tags[0]) if tags else None
        value = normalize(raw).strip().lstrip("@")
        if name == "attitude":
            value = _ATTITUDE_OF.get(value, value)
        return ("field", name, value)
    if kind == "WORD" and "*" in value:
        pattern = normalize(value).strip()
        return ("wild", pattern) if pattern.strip("*") else None
    tokens = tokenize(value)
    if not tokens:
        return None
    return ("term", tokens[0]) if len(tokens) == 1 else ("phrase", tokens)


class _Parser:
    def __init__(self, query: str):
        self.toks = list(_lex(query))
        self.i = 0

    def _peek(self):
        return self.toks[self.i][0] if self.i < len(self.toks) else None

    def parse(self):
        node = self._or()
        return node

    def _or(self):
        nodes = [self._and()]
        while self._peek() == "OR":
            self.i += 1
            nodes.append(self._and())
        nodes = [n for n in nodes if n is not None]
        if not nodes:
            return None
        return nodes[0] if len(nodes) == 1 else ("or", nodes)

    def _and(self):
        nodes = []
        while self._peek() not in (None, "OR", ")"):
            if self._peek() == "AND":
                self.i += 1
                continue
            node = self._not()
            while self._peek() == "NEAR":  # a /k b:左右都要是單一詞,否則退回成 AND
                k = self.toks[self.i][1]
                self.i += 1
                right = self._not() if self._peek() not in (None, "OR", ")", "AND", "NEAR") else None
                if node is not None and right is not None and node[0] == "term" and right[0] == "term":
                    node = ("near", [node[1], right[1]], k)
                elif right is not None:
                    node = ("and", [n for n in (node, right) if n is not None])
            if node is not None:
                nodes.append(node)
        if not nodes:
            return None
        return nodes[0] if len(nodes) == 1 else ("and", nodes)

    def _not(self):
        if self._peek() == "NOT":
            self.i += 1
            inner = self._not()
            return ("not", inner) if inner is not None else None
        kind, value = self.toks[self.i]
        self.i += 1
        if kind == "(":
            node = self._or()
            if self._peek() == ")":
                self.i += 1
            return node
        if kind in ("WORD", "PHRASE"):
            return _atom(kind, value)
        return None


def parse(query: str):
    """查詢字串 -> 語法樹。節點:term / phrase / wild / near / field / and / or / not。"""
    return _Parser(query).parse()


# --------------------------------------------------------------------------- 執行
class BooleanSearcher:
    def __init__(self, index, kgram=None, compounds: bool = True, fields: dict | None = None):
        self.index = index
        self.kgram = kgram
        self.compounds = compounds  # 中文詞是否也比對包含它的複合詞
        self.fields = fields or {}  # 參數索引:欄位名 -> {值: 排序過的 docID}
        self.comparisons = [0]      # 交集時累計的比較次數

    def _term_docs(self, term: str) -> list[int]:
        terms = [term]
        if self.compounds and self.kgram is not None and len(term) >= 2:
            terms += self.kgram.containing(term)
        docs: list[int] = []
        for t in terms:
            p = self.index.postings(t)
            if p is not None:
                docs = union(docs, p.doc_ids)
        return docs

    def evaluate(self, node) -> list[int]:
        if node is None:
            return []
        kind = node[0]
        if kind == "term":
            return self._term_docs(node[1])
        if kind == "phrase":
            return phrase_docs(self.index, node[1])
        if kind == "near":
            return proximity_docs(self.index, node[1][0], node[1][1], node[2])
        if kind == "field":
            return list(self.fields.get(node[1], {}).get(node[2], ()))
        if kind == "wild":
            docs: list[int] = []
            for term in (self.kgram.wildcard(node[1]) if self.kgram else []):
                docs = union(docs, self.index.postings(term).doc_ids)
            return docs
        if kind == "or":
            docs = []
            for child in node[1]:
                docs = union(docs, self.evaluate(child))
            return docs
        if kind == "not":
            return difference(self.index.all_docs(), self.evaluate(node[1]))
        if kind == "and":
            positives = [self.evaluate(c) for c in node[1] if c[0] != "not"]
            negatives = [self.evaluate(c[1]) for c in node[1] if c[0] == "not"]
            if positives:
                positives.sort(key=len)  # 查詢最佳化:從最短的 postings 開始交集
                docs = positives[0]
                for other in positives[1:]:
                    docs = intersect_with_skips(docs, other, self.comparisons)
                    if not docs:
                        break
            else:
                docs = self.index.all_docs()
            for neg in negatives:
                docs = difference(docs, neg)
            return docs
        raise ValueError(f"unknown node {kind}")

    def expandable_terms(self, node) -> list[str]:
        """不在 NOT 底下的單詞節點;片語和萬用字元展開的詞不做複合詞擴展。"""
        if node is None or node[0] in ("not", "phrase", "wild", "near", "field"):
            return []
        if node[0] == "term":
            return [node[1]]
        return [t for child in node[1] for t in self.expandable_terms(child)]

    def positive_terms(self, node, limit_wild: int = 30) -> list[str]:
        """語法樹裡不在 NOT 底下的詞,給排序與標示關鍵字用。"""
        if node is None:
            return []
        kind = node[0]
        if kind == "term":
            return [node[1]]
        if kind in ("phrase", "near"):
            return list(node[1])
        if kind == "wild":
            return self.kgram.wildcard(node[1], limit=limit_wild) if self.kgram else []
        if kind in ("not", "field"):
            return []
        out: list[str] = []
        for child in node[1]:
            out.extend(self.positive_terms(child, limit_wild))
        return out
