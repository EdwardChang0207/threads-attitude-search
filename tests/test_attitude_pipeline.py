"""態度分類與評估流程的測試:參考答案的選擇、每篇的標註來源、PRF 類別順序、交叉驗證預測、人工 qrels 覆蓋。

全部用合成資料或 tmp_path,不讀寫真正的 data/ 與 index/。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build  # noqa: E402
from ir import classify  # noqa: E402
from ir.attitude import LABELS  # noqa: E402


def _manual(n: int) -> dict[str, str]:
    return {f"m{i}": LABELS[i % 4] for i in range(n)}


# ---------------------------------------------------------------- 參考答案
def test_gold_is_silver_below_threshold():
    manual, silver = _manual(build.MIN_MANUAL - 1), {"s1": "critical", "s2": "objective", "gone": "admiring"}
    corpus = list(manual) + ["s1", "s2"]
    gold, source, n_manual = build.select_gold(manual, silver, corpus)
    assert source == "silver" and n_manual == build.MIN_MANUAL - 1
    assert gold == {"s1": "critical", "s2": "objective"}   # 不在語料裡的 id 不算


def test_gold_is_manual_at_threshold():
    manual, silver = _manual(build.MIN_MANUAL), {"s1": "critical"}
    gold, source, n_manual = build.select_gold(manual, silver, list(manual) + ["s1"])
    assert source == "manual" and n_manual == build.MIN_MANUAL and gold == manual


def test_manual_outside_corpus_does_not_count():
    manual = _manual(build.MIN_MANUAL)
    corpus = list(manual)[:-1]   # 少一筆在語料裡 -> 不滿門檻
    _, source, n_manual = build.select_gold(manual, {}, corpus)
    assert source == "silver" and n_manual == build.MIN_MANUAL - 1


def test_valid_labels_accepts_both_formats_and_drops_bad_codes():
    raw = {"a": {"label": "sarcastic", "annotator": "x", "at": "t"}, "b": "objective", "c": "positive", "d": {"label": None}}
    assert build.valid_labels(raw) == {"a": "sarcastic", "b": "objective"}
    assert build.valid_labels(None) == {}


# ---------------------------------------------------------------- 每篇的來源
def test_post_label_sources():
    manual, silver, predicted = {"p": "critical"}, {"p": "admiring", "q": "objective"}, ("sarcastic", 0.61234)
    # 人工標註永遠優先
    assert build.post_label("p", manual, silver, "silver", predicted) == {"t": "critical", "conf": 1.0, "src": "manual"}
    assert build.post_label("p", manual, silver, "manual", predicted)["src"] == "manual"
    # 暫代標註只在參考答案還是暫代標註時才用
    assert build.post_label("q", manual, silver, "silver", predicted) == {"t": "objective", "conf": 1.0, "src": "silver"}
    assert build.post_label("q", manual, silver, "manual", predicted) == {"t": "sarcastic", "conf": 0.612, "src": "model"}
    assert build.post_label("r", manual, silver, "silver", predicted)["src"] == "model"


# ---------------------------------------------------------------- PRF 與交叉驗證
def test_prf_keeps_class_order_with_absent_class():
    report = classify.prf(["admiring", "critical"], ["admiring", "objective"], LABELS)
    assert report["classes"] == list(LABELS)
    assert list(report["per_class"]) == list(LABELS)
    assert report["per_class"]["sarcastic"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    assert len(report["confusion"]) == 4 and all(len(row) == 4 for row in report["confusion"])
    assert report["confusion"][LABELS.index("critical")][LABELS.index("objective")] == 1


def _toy():
    words = {"admiring": ["love", "great"], "critical": ["bad", "awful"], "objective": ["news", "today"]}
    docs, labels = [], []
    for i in range(10):
        for label, (w1, w2) in words.items():
            docs.append([w1, w2, f"x{i}"])
            labels.append(label)
    return docs, labels


def test_cv_predictions_and_fixed_classes():
    docs, labels = _toy()   # 沒有 sarcastic
    pred = classify.cv_predict(docs, labels, k=5)
    assert set(pred) == {cls.name for cls in classify.MODEL_CLASSES} | {"多數類別基準"}
    assert all(len(p) == len(labels) and None not in p for p in pred.values())
    assert pred["Naive Bayes"] == labels   # 玩具資料很好分,每篇在沒看過自己的那一折都會判對
    cv = classify.cross_validate(docs, labels, classes=LABELS, pred=pred)
    for metrics in cv.values():
        assert metrics["classes"] == list(LABELS)
    assert cv["Naive Bayes"]["accuracy"] == 1.0
    assert cv["Naive Bayes"]["per_class"]["sarcastic"]["support"] == 0
    # 不傳 pred 時自己算,結果一樣
    assert classify.cross_validate(docs, labels, k=5, classes=LABELS)["Naive Bayes"] == cv["Naive Bayes"]


# ---------------------------------------------------------------- 整條分類流程(tmp_path)
def test_train_classifiers_outputs(tmp_path, monkeypatch):
    data, index = tmp_path / "data", tmp_path / "index"
    data.mkdir()
    index.mkdir()
    texts = {"admiring": "love this great", "sarcastic": "wow genius sure", "critical": "bad awful terrible",
             "objective": "news today schedule"}
    posts, silver = [], {}
    for i in range(48):
        label = LABELS[i % 4]
        posts.append({"id": f"p{i}", "text": f"{texts[label]} n{i}"})
        if i < 40:
            silver[f"p{i}"] = label
    (data / "labels_silver.json").write_text(json.dumps(silver))
    (data / "labels_manual.json").write_text(json.dumps({"p0": {"label": "critical", "annotator": "t", "at": "x"}}))
    (data / "labels_llm.json").write_text('{"model": "m", "prompt_version": "v", "labels": {"p1": "objective", "p2": "critical"')
    monkeypatch.setattr(build, "DATA", data)
    monkeypatch.setattr(build, "INDEX", index)

    build.train_classifiers(posts)   # labels_llm.json 寫到一半(不合法)也不能出錯
    report = json.loads((index / "classifier_report.json").read_text())
    pred = json.loads((index / "predictions.json").read_text())
    assert len(pred) == len(posts)
    assert pred[0] == {"t": "critical", "conf": 1.0, "src": "manual"}
    assert pred[1]["src"] == "silver" and pred[45]["src"] == "model"
    assert report["gold_source"] == "silver" and report["n_gold"] == 40 and report["n_manual"] == 1
    assert report["labels"] == list(LABELS) and list(report["distribution"]) == list(LABELS)
    assert set(report["cv"]) == {"Naive Bayes", "Rocchio", "kNN", "線性 SVM", "多數類別基準"}
    assert report["best"] in report["cv"] and report["best"] != "多數類別基準"
    assert report["llm"] is None and report["nb_same_subset"] is None
    assert list(report["top_features"]) == list(LABELS)

    (data / "labels_llm.json").write_text(json.dumps(
        {"model": "m", "prompt_version": "v", "labels": {"p1": "objective", "p2": "critical", "p5": "admiring", "p99": "x"}}))
    build.train_classifiers(posts)
    report = json.loads((index / "classifier_report.json").read_text())
    assert report["llm"]["n"] == 3 and report["llm"]["metrics"]["classes"] == list(LABELS)
    assert report["llm"]["metrics"]["accuracy"] == 1 / 3   # 只有 p2 判對;p1、p5 是 sarcastic,p99 不是合法代碼
    assert report["nb_same_subset"]["classes"] == list(LABELS)
    assert sum(sum(row) for row in report["nb_same_subset"]["confusion"]) == 3
    err = next(e for e in report["errors"] if e["id"] == "p1")
    assert err["gold"] == "sarcastic" and err["llm"] == "objective"
    assert all(e["gold"] == "sarcastic" for e in report["errors"])


# ---------------------------------------------------------------- 人工相關性判斷
def test_manual_qrels_override_and_kappa():
    llm = {"q1": {f"d{i}": (1 if i % 2 else 0) for i in range(30)}, "q2": {"x": 2}}
    manual = {"q1": {f"d{i}": 1 for i in range(25)}, "q3": {"y": 1}}
    merged, n_manual, k = build.merge_qrels(llm, manual)
    assert merged["q1"]["d0"] == 1 and merged["q1"]["d29"] == 1   # 人工覆蓋,沒判到的保留
    assert merged["q2"] == {"x": 2} and merged["q3"] == {"y": 1}
    assert llm["q1"]["d0"] == 0   # 不改動原本的 qrels
    assert n_manual == 26
    assert k["n"] == 25 and abs(k["agree"] - 12 / 25) < 1e-9


def test_manual_qrels_too_few_for_kappa():
    llm = {"q1": {f"d{i}": 1 for i in range(30)}}
    merged, n_manual, k = build.merge_qrels(llm, {"q1": {f"d{i}": 0 for i in range(19)}})
    assert n_manual == 19 and k is None and merged["q1"]["d0"] == 0
    assert build.merge_qrels(llm, {}) == (llm, 0, None)


def test_read_json_tolerates_missing_and_partial(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text('{"labels": {')
    assert build.read_json(bad, {}) == {}
    assert build.read_json(tmp_path / "missing.json") is None
