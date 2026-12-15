"""依 iStudy 課程單元補上的功能:壓縮比較、跳躍指標、鄰近查詢、近似前 K、BIM、
明確相關回饋、評估曲線與 kappa、語音校正、N-gram、詞向量、混合檢索、RAG。

    cd threads_search && python -m pytest -q
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ir import rag  # noqa: E402
from ir.boolean import (BooleanSearcher, has_operators, intersect, intersect_with_skips, merge_steps,  # noqa: E402
                        parse, proximity_docs)
from ir.embed import Embeddings, reciprocal_rank_fusion, train_sgns  # noqa: E402
from ir.evaluate import interpolated_precision, kappa, r_precision  # noqa: E402
from ir.feedback import rocchio_expand  # noqa: E402
from ir.index import (InvertedIndex, SPIMIIndexer, dictionary_sizes, front_decode, front_encode,  # noqa: E402
                      gamma_decode, gamma_encode)
from ir.ngram import NgramLM  # noqa: E402
from ir.ranking import Ranker  # noqa: E402
from ir.text import tokenize  # noqa: E402
from ir.tolerant import PhoneticIndex, pinyin_key, soundex  # noqa: E402

DOCS = [
    "apple banana apple cherry",                 # 0
    "banana cherry",                             # 1
    "apple apple apple",                         # 2
    "cherry date eggplant fig",                  # 3
    "new york times",                            # 4
    "new deal in york",                          # 5
    "banana bread recipe with banana",           # 6
    "apple pie and then a long way to cherry",   # 7
]


@pytest.fixture()
def index(tmp_path):
    indexer = SPIMIIndexer(block_size=3)
    for doc in DOCS:
        indexer.add(tokenize(doc))
    indexer.finish(tmp_path)
    return InvertedIndex(tmp_path)


# ---------------------------------------------------------------- Ch.5 壓縮
def test_gamma_matches_textbook_examples():
    # IIR 表 5.5:13 -> 1110,101;24 -> 11110,1000;1 -> 0
    assert gamma_encode([13]) == "1110101"
    assert gamma_encode([24]) == "111101000"
    assert gamma_encode([1]) == "0"
    numbers = [1, 2, 3, 4, 9, 13, 24, 511, 1025]
    assert gamma_decode(gamma_encode(numbers)) == numbers


def test_front_coding_roundtrip_and_saves_space():
    terms = ["automata", "automate", "automatic", "automation", "拉麵", "拉麵店"]
    assert front_decode(front_encode(terms)) == terms
    assert len(front_encode(terms)) < sum(len(t.encode()) + 1 for t in terms)
    sizes = dictionary_sizes(sorted(f"term{i:05d}" for i in range(2000)))
    assert sizes["fixed"] > sizes["string"] > sizes["blocked"] > sizes["front"]


def test_index_reports_gamma_and_dictionary_sizes(index):
    assert index.meta["bytes_gamma"] > 0
    assert set(index.meta["dictionary_bytes"]) == {"fixed", "string", "blocked", "front"}


# ---------------------------------------------------------------- Ch.2 跳躍指標、鄰近查詢
def test_skip_pointers_same_answer_fewer_steps():
    a = list(range(0, 4000, 2))
    b = [6, 1000, 1001, 3998]
    counter = [0]
    assert intersect_with_skips(a, b, counter) == intersect(a, b) == [6, 1000, 3998]
    assert counter[0] < merge_steps(a, b) / 5
    rng = np.random.default_rng(0)
    for _ in range(30):
        x = sorted(set(rng.integers(0, 300, rng.integers(1, 120)).tolist()))
        y = sorted(set(rng.integers(0, 300, rng.integers(1, 120)).tolist()))
        assert intersect_with_skips(x, y) == intersect(x, y)


def test_proximity_query(index):
    assert proximity_docs(index, "apple", "cherry", 2) == [0]        # doc 7 裡兩個詞隔太遠
    assert proximity_docs(index, "apple", "cherry", 20) == [0, 7]
    assert proximity_docs(index, "cherry", "apple", 1) == [0]        # 不分先後
    searcher = BooleanSearcher(index)
    assert parse("apple /2 cherry") == ("near", ["apple", "cherry"], 2)
    assert searcher.evaluate(parse("apple /2 cherry")) == [0]
    assert searcher.evaluate(parse("apple /20 cherry AND NOT banana")) == [7]
    assert searcher.positive_terms(parse("apple /2 cherry")) == ["apple", "cherry"]
    assert has_operators("apple /3 cherry") and not has_operators("24/7 open")


def test_field_filter_uses_parametric_index(index):
    searcher = BooleanSearcher(index, fields={"author": {"alice": [0, 2, 7]}, "topic": {}})
    assert parse("author:Alice") == ("field", "author", "alice")
    assert searcher.evaluate(parse("author:alice AND cherry")) == [0, 7]
    assert searcher.evaluate(parse("作者:@alice apple")) == [0, 2, 7]
    assert searcher.evaluate(parse("author:nobody")) == []
    assert has_operators("topic:拉麵")


# ---------------------------------------------------------------- Ch.7、Ch.11 計分
def test_bim_ignores_term_frequency(index):
    ranker = Ranker(index)
    scores = ranker.bim({"apple": 1.0})
    assert scores[0] == scores[2] == scores[7]            # apple 出現 2、3、1 次,BIM 分數一樣
    bm25 = ranker.bm25({"apple": 1.0})
    assert bm25[2] > bm25[7]                              # BM25 會看 tf 和長度


def test_champion_lists_score_fewer_docs(index, monkeypatch):
    import ir.ranking as ranking
    monkeypatch.setattr(ranking, "CHAMPION_R", 1)
    ranker = Ranker(index)
    full = ranker.rank("bm25", {"apple": 1.0, "banana": 1.0}, 10)
    scored_full = ranker.last_scored
    fast = ranker.rank("bm25", {"apple": 1.0, "banana": 1.0}, 10, fast=True)
    assert ranker.last_scored < scored_full
    assert {d for d, _, _ in fast} <= {d for d, _, _ in full}
    assert ranker.champions("apple") == {2}               # tf 最高的那一篇


# ---------------------------------------------------------------- Ch.9 明確相關回饋
def test_rocchio_negative_feedback_removes_terms(index):
    _, positive_only = rocchio_expand(index, {"apple": 1.0}, [0], min_support=1)
    assert "banana" in positive_only and "cherry" in positive_only
    _, with_negative = rocchio_expand(index, {"apple": 1.0}, [0], nonrelevant_docs=[1, 6], gamma=1.0, min_support=1)
    assert "banana" not in with_negative


# ---------------------------------------------------------------- Ch.8 評估
def test_interpolated_precision_and_r_precision():
    rels = {"a": 1, "b": 1, "c": 0, "d": 1}
    ranked = ["a", "c", "b", "x", "d"]
    curve = interpolated_precision(ranked, rels)
    assert len(curve) == 11 and curve[0] == 1.0
    assert curve[5] == pytest.approx(2 / 3)                # 召回率 0.5 之後最好的精確率
    assert curve[10] == pytest.approx(3 / 5)
    assert all(x >= y for x, y in zip(curve, curve[1:]))   # 內插後不會上升
    assert r_precision(ranked, rels) == pytest.approx(2 / 3)


def test_kappa_matches_textbook_example():
    # IIR 表 8.2:兩人都說相關 300、都說不相關 70、分歧 20 + 10,kappa ≈ 0.776
    a = [1] * 300 + [1] * 20 + [0] * 10 + [0] * 70
    b = [1] * 300 + [0] * 20 + [1] * 10 + [0] * 70
    assert kappa(a, b) == pytest.approx(0.776, abs=0.001)
    assert kappa([1, 0, 1], [1, 0, 1]) == 1.0


# ---------------------------------------------------------------- Ch.3 語音校正
def test_soundex():
    assert soundex("Hermann") == soundex("herman") == "H655"   # IIR 3.4 的例子
    assert soundex("Robert") == soundex("Rupert") == "R163"
    assert soundex("apple") != soundex("orange")


def test_chinese_homophone_correction():
    pytest.importorskip("pypinyin")
    assert pinyin_key("壽司郎") == pinyin_key("壽司朗")
    assert pinyin_key("張三") == pinyin_key("章山")              # 捲舌不捲舌、ㄢ 併成一類
    df = {"壽司郎": 40, "壽司": 90, "拉麵": 50}
    phonetic = PhoneticIndex(df, lambda t: df.get(t, 0))
    assert phonetic.sounds_like("壽司朗") == ["壽司郎"]
    assert phonetic.correct("想吃壽司朗") == "想吃壽司郎"
    assert phonetic.correct("想吃壽司郎") is None
    assert phonetic.correct("想吃壽司朗", accept=lambda piece, cand: False) is None


# ---------------------------------------------------------------- Ch.12 N-gram
def test_bigram_model_probabilities_and_perplexity():
    docs = [["i", "am", "sam"], ["sam", "i", "am"], ["i", "do", "not", "like", "green", "eggs"]]
    lm = NgramLM(docs)
    assert lm.bigram["i"]["am"] == 2 and lm.context["i"] == 3
    assert lm.p_interp("i", "am", lam=1.0) == pytest.approx(2 / 3)       # 最大概似估計
    assert lm.p_laplace("i", "am") == pytest.approx(3 / (3 + lm.vocab_size))
    assert sum(lm.p_laplace("i", w) for w in list(lm.unigram) + ["<unk>"]) == pytest.approx(1.0)
    assert lm.s_backoff("i", "am") == pytest.approx(2 / 3)
    assert lm.s_backoff("i", "eggs") == pytest.approx(0.4 * lm.p_unigram("eggs"))
    assert lm.next_words("i", 2) == ["am", "do"]
    seen, unseen = [["i", "am", "sam"]], [["eggs", "sam", "green"]]
    assert lm.perplexity(seen, "interp") < lm.perplexity(unseen, "interp")
    assert lm.export(min_context=2)["i"] == ["am"]


# ---------------------------------------------------------------- 詞向量
def test_skipgram_learns_cooccurrence():
    # 兩組詞各自只和同組的詞一起出現:訓練後同組的向量應該比較近
    rng = np.random.default_rng(1)
    docs = [[int(x) for x in rng.choice([0, 1, 2], 6)] for _ in range(150)] + \
           [[int(x) for x in rng.choice([3, 4, 5], 6)] for _ in range(150)]
    w_in, _ = train_sgns(docs, 6, dim=16, window=2, negative=3, epochs=8, subsample=1.0, seed=0)
    unit = w_in / np.linalg.norm(w_in, axis=1, keepdims=True)
    assert unit[0] @ unit[1] > unit[0] @ unit[4] + 0.3
    assert unit[3] @ unit[5] > unit[3] @ unit[2] + 0.3


def test_embeddings_retrieval_api(tmp_path):
    docs = [["cat", "kitten", "pet"]] * 40 + [["stock", "market", "price"]] * 40
    emb = Embeddings.build(docs, idf=lambda t: 1.0, usable=lambda t: True, min_count=1,
                           dim=16, window=2, negative=3, epochs=8, subsample=1.0)
    assert emb.neighbors("cat", 2)[0][0] in ("kitten", "pet")
    dense = emb.dense({"kitten": 1.0}, lambda t: 1.0)
    assert dense[0] > dense[40]                              # 沒出現查詢詞的文件也排得出高低
    desm = emb.desm({"market": 1.0})
    assert desm[40] > desm[0]
    assert emb.dense({"unknown": 1.0}, lambda t: 1.0) is None
    emb.save(tmp_path / "e.npz")
    again = Embeddings.load(tmp_path / "e.npz")
    assert again.terms == emb.terms and np.allclose(again.doc_in, emb.doc_in, atol=1e-5)


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 9]], k=60)
    assert [d for d, _ in fused][:2] == [1, 3]               # 兩邊都排前面的勝出
    assert dict(fused)[1] == pytest.approx(1 / 61 + 1 / 62)
    assert {d for d, _ in fused} == {1, 2, 3, 9}


# ---------------------------------------------------------------- RAG
class FakeLLM:
    def __init__(self, model="fake", reply="壽司郎很受歡迎 [1],但也有人覺得要排很久 [3]。[9]"):
        self.model, self.reply, self.prompts = model, reply, []

    def resolve_model(self):
        return self.model

    def generate(self, prompt, model, temperature=0.2):
        self.prompts.append(prompt)
        return self.reply


PASSAGES = [{"n": 1, "username": "a", "text": "壽司郎好吃"}, {"n": 2, "username": "b", "text": "今天下雨"},
            {"n": 3, "username": "c", "text": "壽司郎排隊排很久"}]


def test_rag_prompt_and_citations():
    llm = FakeLLM()
    out = rag.answer("壽司郎評價如何?", PASSAGES, generator=llm, compare=True)
    assert "[1] @a:壽司郎好吃" in out["prompt"] and "問題:壽司郎評價如何?" in out["prompt"]
    assert out["cited"] == [1, 3]                            # [9] 不是提供的來源,不算
    assert out["model"] == "fake" and out["baseline"] == llm.reply
    assert len(llm.prompts) == 2 and "壽司郎好吃" not in llm.prompts[1]   # 對照組不給貼文


def test_rag_english_prompt_asks_for_english_answer():
    llm = FakeLLM()
    out = rag.answer("What do people think of Sushiro?", PASSAGES, generator=llm, compare=True, lang="en")
    assert "answer in English" in out["prompt"] and "Question: What do people think of Sushiro?" in out["prompt"]
    assert "[1] @a:壽司郎好吃" in out["prompt"]              # 貼文原文照舊附上
    assert llm.prompts[1].startswith("Answer in English")
    assert "繁體中文" not in out["prompt"]
    zh = rag.answer("壽司郎評價如何?", PASSAGES, generator=FakeLLM(), lang="fr")   # 不認得的語言退回中文
    assert "繁體中文" in zh["prompt"]


def test_course_map_has_both_languages():
    from ir.course import COURSE_MAP
    for row in COURSE_MAP:
        assert row["unit"] and row["unit_en"] and row["done"] and row["done_en"] and row["when_en"]
        assert bool(row["missing"]) == bool(row["missing_en"])   # 有缺的項目兩種語言都要寫


def test_grouped_citations_are_counted():
    assert rag.cited_numbers("看法不一 [3, 4, 5],也有人反對 [1、2]。另見 [6][7] 與 [2026]", 6) == [1, 2, 3, 4, 5, 6]
    assert rag.cited_numbers("沒有引用", 6) == []


def test_rag_without_llm_does_not_invent_an_answer():
    out = rag.answer("壽司郎評價如何?", PASSAGES, generator=FakeLLM(model=None))
    assert out["answer"] is None and out["error"] == "no_llm" and out["passages"] == PASSAGES


def test_ollama_unreachable_means_no_model():
    assert rag.OllamaGenerator(host="http://127.0.0.1:9").resolve_model() is None
