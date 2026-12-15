"""LLM zero-shot 態度分類、hashtag / 表情符號欄位、人工整理詞典的單元測試(不需要真的模型)。

    cd threads_search && python -m pytest -q
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ir import zeroshot  # noqa: E402
from ir.attitude import EN, GUIDE, LABELS, RULES, ZH  # noqa: E402
from ir.proposal import PROPOSAL_MAP  # noqa: E402
from ir.text import add_words, curated_words, emojis, hashtags, tokenize  # noqa: E402


class FakeLLM:
    """照順序吐出預先準備好的回覆,並記下收到的提示與參數。"""

    def __init__(self, replies, model="fake"):
        self.replies, self.model, self.calls = list(replies), model, []

    def resolve_model(self):
        return self.model

    def generate(self, prompt, model, temperature=0.2, fmt=None, num_predict=None):
        self.calls.append({"prompt": prompt, "temperature": temperature, "fmt": fmt})
        return self.replies.pop(0)


def test_attitude_scheme_is_complete_in_both_languages():
    assert LABELS == ("admiring", "sarcastic", "critical", "objective")
    assert set(ZH) == set(EN) == set(GUIDE) == set(LABELS)
    assert all(GUIDE[c]["zh"] and GUIDE[c]["en"] for c in LABELS)
    assert len(RULES["zh"]) == len(RULES["en"]) >= 3


def test_prompt_is_zero_shot_and_lists_every_class():
    prompt = zeroshot.build_prompt("黃仁勳  又穿皮衣\n了")
    for label in LABELS:
        assert label in prompt and ZH[label] in prompt and GUIDE[label]["zh"] in prompt
    assert "黃仁勳 又穿皮衣 了" in prompt                 # 空白與換行壓成一個空格
    assert prompt.count("貼文:") == 1                      # 只有待判斷的那一篇,沒有示範例子
    assert len(zeroshot.build_prompt("字" * 5000)) < 1500   # 過長的貼文會截斷


def test_parse_label_handles_json_and_loose_text():
    assert zeroshot.parse_label('{"reason": "在稱讚", "label": "admiring"}') == "admiring"
    assert zeroshot.parse_label("我認為是 Sarcastic,因為在說反話") == "sarcastic"
    assert zeroshot.parse_label('{"label": "angry"}') is None
    assert zeroshot.parse_label("") is None


def test_classifier_constrains_output_and_uses_temperature_zero():
    llm = FakeLLM(['{"reason": "直接抱怨", "label": "critical"}'])
    clf = zeroshot.ZeroShotClassifier(llm)
    assert clf.classify("服務很差") == "critical"
    call = llm.calls[0]
    assert call["temperature"] == 0.0
    assert call["fmt"]["properties"]["label"]["enum"] == list(LABELS)


def test_label_posts_resumes_and_restarts_on_new_prompt_version(tmp_path, monkeypatch):
    posts = [{"id": str(i), "text": f"貼文 {i}"} for i in range(5)]
    out = tmp_path / "labels_llm.json"
    reply = '{"reason": "x", "label": "objective"}'
    zeroshot.label_posts(posts[:3], out, zeroshot.ZeroShotClassifier(FakeLLM([reply] * 3)), save_every=2)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["model"] == "fake" and saved["prompt_version"] == zeroshot.PROMPT_VERSION and len(saved["labels"]) == 3
    # 接著跑:已經標過的三篇不會再問模型
    llm = FakeLLM(['{"reason": "x", "label": "admiring"}'] * 2)
    state = zeroshot.label_posts(posts, out, zeroshot.ZeroShotClassifier(llm))
    assert len(llm.calls) == 2 and state["labels"]["4"] == "admiring" and state["labels"]["0"] == "objective"
    # 換了提示版本,舊結果不能沿用,要全部重標
    monkeypatch.setattr(zeroshot, "PROMPT_VERSION", "v999")
    llm = FakeLLM([reply] * 5)
    zeroshot.label_posts(posts, out, zeroshot.ZeroShotClassifier(llm))
    assert len(llm.calls) == 5
    # 模型吐出認不得的東西時記成客觀,不會中斷
    state = zeroshot.label_posts([{"id": "x", "text": "?"}], tmp_path / "other.json", zeroshot.ZeroShotClassifier(FakeLLM(["???"])))
    assert state["labels"]["x"] == "objective"


def test_hashtags_and_emoji_are_extracted_as_separate_fields():
    text = "今天去 #好市多 買東西😍 #黑五必買! #Costco, #好市多 全形的#臺北也算 😍🔥"
    assert hashtags(text) == ["好市多", "黑五必買", "costco", "台北也算"]   # 去重、轉小寫、異體字統一、去掉結尾標點
    assert emojis(text) == ["😍", "🔥"]
    assert hashtags("沒有標籤") == [] and emojis("沒有表情") == []
    assert "😍" not in tokenize(text)                        # 表情符號不進內文的詞項


def test_curated_dictionary_keeps_names_whole(tmp_path):
    (tmp_path / "userdict.txt").write_text("# 人名\n蘿蔔絲餅子\n\n皮衣教父  # 黃仁勳的暱稱\nabc\n", encoding="utf-8")
    words = curated_words(tmp_path)
    assert words == ["蘿蔔絲餅子", "皮衣教父", "abc"]
    assert curated_words(tmp_path / "missing") == []
    assert "蘿蔔絲餅子" not in tokenize("今天遇到蘿蔔絲餅子本人")
    add_words(words, curated=True)                           # 人工整理的詞不限長度
    assert "蘿蔔絲餅子" in tokenize("今天遇到蘿蔔絲餅子本人")
    assert "皮衣教父" in tokenize("皮衣教父又來台灣了")


def test_proposal_map_rows_are_bilingual_with_known_status():
    assert len(PROPOSAL_MAP) >= 10
    for row in PROPOSAL_MAP:
        assert row["status"] in {"done", "partial", "changed", "pending"}
        assert all(row[k] for k in ("item", "promised", "now", "item_en", "promised_en", "now_en"))


def test_unknown_short_name_is_matched_as_a_phrase():
    """詞典不認得的人名不能被拆成單字去比對:「黃某某」不該因為貼文裡有一個「黃」字就算找到。"""
    from ir.engine import SearchEngine
    engine = SearchEngine(Path(__file__).resolve().parents[1])
    name = "黃鱷梨"                                         # 語料與詞典裡都沒有的名字
    pieces = tokenize(name)
    assert len(pieces) >= 2
    assert engine._unknown_runs(name) == [pieces]
    out = engine.search(name)
    assert out["phrases"] == [name] and out["total"] == 0   # 沒有貼文把這幾個字連著寫
    assert engine._unknown_runs("去台南") == []             # 斷出來的單字是停用詞,不算不認得
    assert engine._unknown_runs("好市多黑五值得買什麼") == []  # 長句不當片語
    assert engine.search("沈伯洋")["phrases"] == []          # 詞典認得的名字照常查
