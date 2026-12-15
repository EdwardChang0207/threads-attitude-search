"""查詢引擎的態度過濾、結果分析、hashtag / 表情符號欄位、布林欄位條件,以及人工標註 API。

預測結果在記憶體裡自己造(不讀也不寫 index/);標註 API 一律寫到 tmp_path,不碰真正的 data/。
"""
import datetime as dt
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ir.attitude import LABELS  # noqa: E402
from ir.boolean import has_operators, parse  # noqa: E402
from ir.engine import TREND_DAYS, SearchEngine  # noqa: E402
from ir.text import emojis, hashtags, normalize  # noqa: E402


@pytest.fixture(scope="module")
def engine():
    return SearchEngine(ROOT)


def random_pred(engine, seed=0):
    rng = random.Random(seed)
    return [{"t": rng.choice(LABELS), "conf": 0.5, "src": "model"} for _ in engine.posts]


def all_results(engine, query, **kw):
    out, page = [], 1
    while True:
        r = engine.search(query, page=page, size=50, **kw)
        out += r["results"]
        if page * 50 >= r["total"]:
            return r, out
        page += 1


# --------------------------------------------------------------------------- 態度過濾
def test_attitude_filter_keeps_order_and_counts(engine):
    engine.pred = random_pred(engine)
    full, everything = all_results(engine, "拉麵")
    assert full["attitude"] is None and full["total"] == full["total_all"] == len(everything)
    for label in LABELS:
        r, filtered = all_results(engine, "拉麵", attitude=label)
        expected = [x["id"] for x in everything if x["label"]["t"] == label]
        assert r["attitude"] == label
        assert r["total_all"] == full["total"] and r["total"] == len(expected)
        assert [x["id"] for x in filtered] == expected          # 過濾後保持原本的排名順序
        assert r["analysis"]["attitude"] == full["analysis"]["attitude"]   # 分析看的是過濾前


def test_invalid_attitude_is_ignored(engine):
    engine.pred = random_pred(engine)
    r = engine.search("拉麵", attitude="積極")
    assert r["attitude"] is None and r["total"] == r["total_all"]


def test_result_label_shape(engine):
    engine.pred = [{"t": "critical", "conf": 0.8, "src": "silver", "extra": 1} for _ in engine.posts]
    label = engine.search("拉麵")["results"][0]["label"]
    assert label == {"t": "critical", "conf": 0.8, "src": "silver"}


# --------------------------------------------------------------------------- 結果分析
def test_analysis_fields(engine):
    engine.pred = random_pred(engine)
    a = engine.search("沈伯洋")["analysis"]
    for gone in ("sentiment", "cross"):
        assert gone not in a
    assert set(a["attitude"]) == set(LABELS) and sum(a["attitude"].values()) == a["n"]
    assert set(a["terms_by_attitude"]) == set(LABELS)
    assert all(isinstance(v, list) and len(v) <= 6 for v in a["terms_by_attitude"].values())
    assert a["has_labels"] is True
    for c in a["clusters"]:
        assert {"terms", "size", "sample_ids", "attitude"} <= set(c) and "sentiment" not in c
        assert set(c["attitude"]) == set(LABELS) and sum(c["attitude"].values()) == c["size"]


def test_terms_by_attitude_are_class_specific(engine):
    # 有「黑五」的貼文標成批評,其餘標成客觀:批評的代表詞應該有黑五,客觀的不該有
    engine.pred = [{"t": "critical" if "黑五" in normalize(p.get("text") or "") else "objective", "conf": 1.0,
                    "src": "model"} for p in engine.posts]
    terms = engine.search("好市多")["analysis"]["terms_by_attitude"]
    assert "黑五" in terms["critical"] and "黑五" not in terms["objective"]
    assert not set(terms["critical"]) & set(terms["objective"])
    assert "好市多" not in terms["critical"] + terms["objective"]    # 查詢詞不算
    assert terms["admiring"] == [] and terms["sarcastic"] == []        # 少於 2 篇的類別


def test_trend_window_and_zero_fill(engine):
    engine.pred = random_pred(engine)
    a = engine.search("拉麵")["analysis"]
    trend = a["trend"]
    assert len(trend) == TREND_DAYS
    days = [dt.date.fromisoformat(x["date"]) for x in trend]
    assert all((b - a_).days == 1 for a_, b in zip(days, days[1:]))       # 連續的日子,沒有貼文補 0
    assert days[-1] == dt.datetime.fromtimestamp(engine.newest, dt.timezone.utc).date()
    assert any(x["count"] == 0 for x in trend)
    dated = sum(1 for p in engine.search_ids("拉麵", k=1000) if engine.posts[engine.doc_of[p]].get("taken_at"))
    assert sum(x["count"] for x in trend) + a["trend_older"] == dated


def test_trend_counts_by_utc_day(engine):
    newest = engine.doc_of[max(engine.posts, key=lambda p: p.get("taken_at") or 0)["id"]]
    trend, older = engine._trend([newest, newest])
    assert trend[-1]["count"] == 2 and older == 0 and sum(x["count"] for x in trend) == 2


# --------------------------------------------------------------------------- hashtag 與表情符號
def test_hashtag_filter(engine):
    engine.pred = random_pred(engine)
    tag, docs = max(engine.fields["tag"].items(), key=lambda kv: len(kv[1]))
    r = engine.search(f"#{tag}", size=50)
    assert r["tags"] == [tag] and r["total"] == len(docs)
    assert all(tag in hashtags(x["text"]) and x["score"] is None for x in r["results"])
    likes = [x["like_count"] or 0 for x in r["results"]]
    assert likes == sorted(likes, reverse=True)


def test_hashtag_with_text(engine):
    engine.pred = random_pred(engine)
    tag_docs = set(engine.fields["tag"]["好市多"])
    r = engine.search("#好市多 好市多", size=50)
    assert r["tags"] == ["好市多"] and 0 < r["total"] <= len(tag_docs)
    assert all(engine.doc_of[x["id"]] in tag_docs and x["score"] is not None for x in r["results"])


def test_emoji_filter_alone_and_with_text(engine):
    engine.pred = random_pred(engine)
    emo, docs = max(engine.fields["emoji"].items(), key=lambda kv: len(kv[1]))
    r = engine.search(emo)
    assert r["emoji"] == [emo] and r["total"] == len(docs)
    hearts = engine.search("❤")
    both = engine.search("好市多 ❤️", size=50)    # 帶變體選擇符的寫法也要認得
    assert both["emoji"] == ["❤"] and 0 < both["total"] < hearts["total"]
    assert all("❤" in emojis(x["text"]) and "好市多" in normalize(x["text"]) for x in both["results"])


def test_unknown_tag_gives_nothing(engine):
    r = engine.search("#這個標籤不存在吧")
    assert r["total"] == 0 and r["analysis"] is None


# --------------------------------------------------------------------------- 布林欄位條件
def test_boolean_field_parsing():
    assert parse("態度:批評") == ("field", "attitude", "critical")
    assert parse("attitude:Critical") == ("field", "attitude", "critical")
    assert parse("標籤:#好市多") == ("field", "tag", "好市多") == parse("tag:好市多") == parse("#好市多")
    for q in ("態度:批評", "attitude:critical", "tag:x", "標籤:x"):
        assert has_operators(q)
    assert not has_operators("#好市多")      # 單獨的 #標籤 走一般查詢,由引擎轉成過濾


def test_boolean_attitude_and_tag_fields(engine):
    engine.pred = random_pred(engine)
    r = engine.search("態度:批評 AND 蔣萬安", size=50)
    assert r["boolean"] and r["total"] > 0
    assert all(x["label"]["t"] == "critical" for x in r["results"])
    same = engine.search("attitude:critical AND 蔣萬安", size=50)
    assert [x["id"] for x in same["results"]] == [x["id"] for x in r["results"]]
    tagged = set(engine.fields["tag"]["好市多"])
    r = engine.search("#好市多 OR 標籤:好市多", size=50)
    assert {engine.doc_of[x["id"]] for x in r["results"]} == tagged
    r = engine.search("好市多 AND NOT #好市多", size=50)
    assert r["total"] > 0 and not tagged & {engine.doc_of[x["id"]] for x in r["results"]}


# --------------------------------------------------------------------------- 舊格式與統計
def test_old_format_predictions_mean_no_labels(engine):
    engine.pred = [{"s": "中性", "s_conf": 0.3, "gold": False, "a": "積極", "a_conf": 0.6} for _ in engine.posts]
    assert engine.pred is None
    r = engine.search("拉麵", attitude="critical")
    assert r["attitude"] is None and r["total"] == r["total_all"]
    assert r["results"][0]["label"] is None
    assert r["analysis"]["has_labels"] is False and r["analysis"]["attitude"] == {k: 0 for k in LABELS}
    assert engine.search("態度:批評")["total"] == 0
    corpus = engine.stats()["corpus"]
    assert "attitude" not in corpus and "label_sources" not in corpus and "sentiment" not in corpus


def test_stats_additions(engine):
    engine.pred = random_pred(engine)
    s = engine.stats()
    assert sum(s["corpus"]["attitude"].values()) == len(engine.posts)
    assert s["corpus"]["label_sources"] == {"manual": 0, "silver": 0, "model": len(engine.posts)}
    assert "gold" not in s["corpus"] and "sentiment" not in s["corpus"]
    h, e = s["fields"]["hashtags"], s["fields"]["emoji"]
    assert h["n_tags"] > 0 and h["n_posts"] > 0 and len(h["top"]) == 15 and {"tag", "count"} == set(h["top"][0])
    assert e["n_emoji"] > 0 and len(e["top"]) == 15 and {"emoji", "count"} == set(e["top"][0])
    assert isinstance(s["fields"]["userdict"], int)
    assert s["proposal"] and set(s["annotation"]) == {"attitude", "relevance"}


# --------------------------------------------------------------------------- 人工標註 API
@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import server
    posts = server.engine.posts
    (tmp_path / "attitude_sample.json").write_text(json.dumps([p["id"] for p in posts[:5]]))
    pool = [{"id": "q02", "query": "b", "need": "nb", "docs": [{"id": posts[9]["id"], "text": "y"}]},
            {"id": "q01", "query": "a", "need": "na", "docs": [{"id": posts[8]["id"], "text": "x"},
                                                              {"id": posts[7]["id"], "text": "z"}]}]
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    monkeypatch.setattr(server, "DATA", tmp_path)
    return TestClient(server.app), posts


def test_annotate_cycle(client, tmp_path):
    c, posts = client
    guide = c.get("/api/annotate/guide").json()
    assert guide["labels"] == list(LABELS) and set(guide["zh"]) == set(LABELS)

    first = c.get("/api/annotate/next", params={"annotator": "amy"}).json()
    assert first["done"] == 0 and first["total"] == 5
    assert set(first["post"]) == {"id", "text", "username", "created_at", "url"}     # 不透露任何標籤
    assert c.get("/api/annotate/next").json() == first                              # 順序固定

    r = c.post("/api/annotate", json={"id": first["post"]["id"], "label": "sarcastic", "annotator": "amy"}).json()
    assert r == {"ok": True, "done": 1, "total": 5}
    saved = json.loads((tmp_path / "labels_manual.json").read_text())
    assert saved[first["post"]["id"]]["label"] == "sarcastic" and saved[first["post"]["id"]]["annotator"] == "amy"
    second = c.get("/api/annotate/next").json()
    assert second["done"] == 1 and second["post"]["id"] != first["post"]["id"]

    r = c.post("/api/annotate", json={"id": first["post"]["id"], "label": None, "annotator": "amy"}).json()
    assert r["done"] == 0 and first["post"]["id"] not in json.loads((tmp_path / "labels_manual.json").read_text())
    assert c.get("/api/annotate/next").json() == first
    assert not list(tmp_path.glob(".*.tmp"))                                        # 暫存檔都換掉了


def test_annotate_validation(client):
    c, posts = client
    good = posts[0]["id"]
    for body in ({"id": good, "label": "樂觀"}, {"id": posts[100]["id"], "label": "critical"},
                 {"id": good}, ["not", "a", "dict"]):
        assert c.post("/api/annotate", json=body).status_code == 400


def test_judge_cycle_and_validation(client, tmp_path):
    c, posts = client
    nxt = c.get("/api/judge/next").json()
    assert nxt["total"] == 3 and nxt["done"] == 0
    assert nxt["query"] == {"id": "q01", "query": "a", "need": "na"}
    assert nxt["doc"]["id"] == min(posts[8]["id"], posts[7]["id"])                    # 依查詢、再依文件排序

    r = c.post("/api/judge", json={"qid": "q01", "doc_id": nxt["doc"]["id"], "rel": 2}).json()
    assert r == {"ok": True, "done": 1, "total": 3}
    assert json.loads((tmp_path / "qrels_manual.json").read_text()) == {"q01": {nxt["doc"]["id"]: 2}}
    assert c.get("/api/judge/next").json()["doc"]["id"] != nxt["doc"]["id"]

    r = c.post("/api/judge", json={"qid": "q01", "doc_id": nxt["doc"]["id"], "rel": None}).json()
    assert r["done"] == 0 and json.loads((tmp_path / "qrels_manual.json").read_text()) == {}

    for body in ({"qid": "q01", "doc_id": nxt["doc"]["id"], "rel": 3},
                 {"qid": "q01", "doc_id": nxt["doc"]["id"], "rel": True},
                 {"qid": "q09", "doc_id": nxt["doc"]["id"], "rel": 1},
                 {"qid": "q01", "doc_id": nxt["doc"]["id"]}):
        assert c.post("/api/judge", json=body).status_code == 400


def test_search_endpoint_attitude_param(client):
    c, _ = client
    r = c.get("/api/search", params={"q": "拉麵", "attitude": ""}).json()
    assert r["attitude"] is None and "total_all" in r and "tags" in r and "emoji" in r
