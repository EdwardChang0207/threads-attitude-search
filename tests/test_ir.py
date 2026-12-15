"""核心演算法的單元測試:用一個小語料驗證每個模組的行為。

    cd threads_search && python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ir import classify  # noqa: E402
from ir.boolean import BooleanSearcher, difference, has_operators, intersect, parse, phrase_docs, union  # noqa: E402
from ir.cluster import kmeans  # noqa: E402
from ir.evaluate import average_precision, ndcg_at_k, precision_at_k  # noqa: E402
from ir.feedback import rocchio_expand  # noqa: E402
from ir.index import (InvertedIndex, SPIMIIndexer, decode_postings, encode_postings,  # noqa: E402
                      vb_decode, vb_encode, vb_encode_number)
from ir.ranking import Ranker  # noqa: E402
from ir.text import normalize, tokenize  # noqa: E402
from ir.tolerant import KGramIndex, edit_distance, kgrams  # noqa: E402

DOCS = [
    "apple banana apple cherry",          # 0
    "banana cherry",                      # 1
    "apple apple apple",                  # 2
    "cherry date eggplant fig",           # 3
    "new york times",                     # 4
    "new deal in york",                   # 5
    "banana bread recipe with banana",    # 6
]


def build(tmp_path, block_size):
    indexer = SPIMIIndexer(block_size=block_size)
    for doc in DOCS:
        indexer.add(tokenize(doc))
    indexer.finish(tmp_path)
    return InvertedIndex(tmp_path)


@pytest.fixture()
def index(tmp_path):
    return build(tmp_path, block_size=3)  # 故意切成多個區塊,測合併


# ---------------------------------------------------------------- 壓縮
def test_vb_matches_textbook_examples():
    # IIR 表 5.4:824 -> 00000110 10111000,5 -> 10000101,214577 -> 00001101 00001100 10110001
    assert vb_encode_number(824) == bytes([0b00000110, 0b10111000])
    assert vb_encode_number(5) == bytes([0b10000101])
    assert vb_encode_number(214577) == bytes([0b00001101, 0b00001100, 0b10110001])


def test_vb_roundtrip():
    numbers = [0, 1, 127, 128, 16383, 16384, 10 ** 9]
    assert vb_decode(vb_encode(numbers)) == numbers


def test_postings_roundtrip():
    postings = [(0, [0, 3]), (5, [1]), (130, [2, 9, 400])]
    decoded = decode_postings(encode_postings(postings))
    assert decoded.doc_ids == [0, 5, 130]
    assert decoded.tfs == [2, 1, 3]
    assert decoded.positions == [[0, 3], [1], [2, 9, 400]]


# ---------------------------------------------------------------- 索引
def test_spimi_blocks_merge_to_same_index(tmp_path):
    many = build(tmp_path / "many", block_size=2)
    one = build(tmp_path / "one", block_size=100)
    assert many.meta["n_blocks"] > 1 and one.meta["n_blocks"] == 1
    assert many.terms == one.terms
    for term in one.terms:
        assert many.postings(term).doc_ids == one.postings(term).doc_ids
        assert many.postings(term).positions == one.postings(term).positions


def test_index_statistics(index):
    assert index.n_docs == len(DOCS)
    assert index.df("apple") == 2 and index.cf("apple") == 5
    assert index.postings("apple").doc_ids == [0, 2]
    assert index.postings("apple").positions[0] == [0, 2]
    assert index.total_tokens == sum(len(d.split()) for d in DOCS)
    assert index.meta["bytes_compressed"] < index.meta["bytes_uncompressed"]


# ---------------------------------------------------------------- 布林
def test_merge_primitives():
    assert intersect([1, 3, 5, 9], [2, 3, 9, 10]) == [3, 9]
    assert union([1, 3, 5], [2, 3, 9]) == [1, 2, 3, 5, 9]
    assert difference([1, 3, 5, 9], [3, 4, 9]) == [1, 5]


def test_boolean_queries(index):
    s = BooleanSearcher(index, KGramIndex(index.terms))
    run = lambda q: s.evaluate(parse(q))  # noqa: E731
    assert run("apple AND banana") == [0]
    assert run("apple banana") == [0]                      # 相鄰詞預設 AND
    assert run("apple OR date") == [0, 2, 3]
    assert run("banana AND NOT apple") == [1, 6]
    assert run("NOT banana") == [2, 3, 4, 5]
    assert run("(apple OR date) AND cherry") == [0, 3]
    assert run("apple OR banana AND cherry") == [0, 1, 2]  # AND 優先於 OR


def test_phrase_needs_adjacent_positions(index):
    assert phrase_docs(index, ["new", "york"]) == [4]
    s = BooleanSearcher(index, KGramIndex(index.terms))
    assert s.evaluate(parse('"new york"')) == [4]
    assert s.evaluate(parse("new AND york")) == [4, 5]


def test_operator_detection():
    assert has_operators("apple AND banana") and has_operators('"new york"') and has_operators("app*")
    assert not has_operators("apple banana") and not has_operators("android phone")


# ---------------------------------------------------------------- 容錯
def test_kgrams_and_edit_distance():
    assert kgrams("ab") == ["$a", "ab", "b$"]
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("apple", "apple") == 0


def test_wildcard_and_spelling(index):
    kg = KGramIndex(index.terms)
    assert kg.wildcard("ban*") == ["banana"]
    assert kg.wildcard("*e") == ["apple", "date", "recipe"]
    assert kg.wildcard("b*a*") == ["banana", "bread"]
    assert "eggplant" in kg.containing("plant")
    df = {"banana": 3, "cherry": 3, "apple": 2}
    assert kg.suggest("bananna", lambda t: df.get(t, 0)) == "banana"
    assert kg.suggest("zzzzzz", lambda t: df.get(t, 0)) is None
    s = BooleanSearcher(index, kg)
    assert s.evaluate(parse("ban*")) == [0, 1, 6]


# ---------------------------------------------------------------- 排序
def test_ranking_models(index):
    ranker = Ranker(index)
    for model in ("tfidf", "bm25", "lm"):
        ranked = ranker.rank(model, {"apple": 1.0}, k=10)
        assert [d for d, _, _ in ranked] == [2, 0], model   # 文件 2 全是 apple,應排第一
    cosine = ranker.tfidf({"apple": 1.0})
    assert all(0 < v <= 1 + 1e-9 for v in cosine.values())
    assert ranker.rank("bm25", {"nosuchterm": 1.0}) == []
    only = ranker.rank("bm25", {"banana": 1.0}, allowed={1})
    assert [d for d, _, _ in only] == [1]


def test_static_score_can_reorder(index):
    static = [0.0] * index.n_docs
    static[0] = 1.0
    ranker = Ranker(index, static=static)
    assert ranker.rank("bm25", {"apple": 1.0}, static_weight=0.0)[0][0] == 2
    assert ranker.rank("bm25", {"apple": 1.0}, static_weight=0.9)[0][0] == 0


def test_rocchio_adds_cooccurring_terms(index):
    expanded, added = rocchio_expand(index, {"bread": 1.0}, [6], n_terms=2)
    assert "bread" in expanded and set(added) <= {"banana", "recipe", "with"}
    assert all(expanded[t] <= 0.75 for t in added)


# ---------------------------------------------------------------- 評估
def test_metrics():
    rels = {"a": 2, "b": 0, "c": 1}
    ranked = ["a", "b", "c"]
    assert precision_at_k(ranked, rels, k=2) == 0.5
    assert average_precision(ranked, rels) == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert ndcg_at_k(["a", "c", "b"], rels, k=3) == pytest.approx(1.0)
    assert ndcg_at_k(ranked, rels, k=3) < 1.0
    assert average_precision(["x"], {"x": 0}) == 0.0


# ---------------------------------------------------------------- 分群與分類
def test_kmeans_separates_two_groups():
    x = np.array([[1, 0], [0.98, 0.2], [0.95, 0.31], [0, 1], [0.2, 0.98], [0.31, 0.95]], dtype=float)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    labels, _, rss = kmeans(x, 2)
    assert labels[0] == labels[1] == labels[2] != labels[3] == labels[4] == labels[5]
    assert rss < 0.5


def _toy():
    pos = [["good", "great", "love"], ["great", "happy"], ["love", "good", "nice"], ["happy", "nice", "great"]]
    neg = [["bad", "awful", "hate"], ["awful", "sad"], ["hate", "bad", "poor"], ["sad", "poor", "awful"]]
    return (pos + neg) * 3, (["pos"] * 4 + ["neg"] * 4) * 3


@pytest.mark.parametrize("cls", classify.MODEL_CLASSES)
def test_classifiers_learn_toy_data(cls):
    docs, labels = _toy()
    model = cls(n_features=50).fit(docs, labels)
    pred, conf = model.predict([["great", "love"], ["awful", "hate"]])
    assert pred == ["pos", "neg"]
    assert all(0.5 <= c <= 1.0 for c in conf)


def test_prf_and_cross_validation():
    report = classify.prf(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert report["accuracy"] == 0.75
    assert report["per_class"]["a"]["precision"] == 1.0 and report["per_class"]["a"]["recall"] == 0.5
    assert report["confusion"] == [[1, 1], [0, 2]]
    docs, labels = _toy()
    cv = classify.cross_validate(docs, labels, k=3)
    assert cv["Naive Bayes"]["accuracy"] == 1.0
    assert cv["多數類別基準"]["accuracy"] == 0.5


# ---------------------------------------------------------------- 中文前處理
def test_chinese_normalization_and_tokens():
    assert normalize("ＡＢＣ 臺北") == "abc 台北"
    assert "http" not in normalize("看這裡 https://example.com/x 好吃")
    tokens = tokenize("我想去台北車站吃拉麵!")
    assert "".join(tokens) == "我想去台北車站吃拉麵"   # 標點不進索引,字都保留
