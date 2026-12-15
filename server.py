#!/usr/bin/env python3
"""後端 API 與前端頁面。

    python server.py              # http://127.0.0.1:8765
    python server.py --port 9000

要先跑過 `python build.py` 產生 index/。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from ir import annotate  # noqa: E402
from ir.attitude import EN, GUIDE, LABELS, RULES, ZH  # noqa: E402
from ir.engine import MODELS, SearchEngine  # noqa: E402

app = FastAPI(title="Threads 貼文查詢系統")
engine = SearchEngine(BASE)
DATA = BASE / "data"   # 人工標註寫在這裡;測試時換成暫存資料夾


@app.get("/api/search")
def search(
    q: str = Query("", description="查詢字串;支援 AND / OR / NOT、\"片語\"、萬用字元 *、鄰近 /k、author: topic:"),
    model: str = Query("bm25", description=" | ".join(MODELS)),
    page: int = Query(1, ge=1),
    size: int = Query(10, ge=1, le=50),
    popularity: bool = Query(False, description="排序時加入按讚數(靜態品質分數)"),
    expand: bool = Query(False, description="用前 10 名做 Rocchio 擬相關回饋擴展查詢"),
    fast: bool = Query(False, description="只對冠軍串列裡的文件計分(近似前 K 名)"),
    rel: str = Query("", description="使用者標為相關的貼文 id,逗號分隔(明確相關回饋)"),
    nonrel: str = Query("", description="使用者標為不相關的貼文 id,逗號分隔"),
    attitude: str = Query("", description="只顯示某一種態度:" + " | ".join(LABELS) + ";空字串表示不過濾"),
):
    if model not in MODELS:
        raise HTTPException(400, f"model 必須是 {', '.join(MODELS)} 其中之一")
    ids = lambda s: [x for x in s.split(",") if x][:20]  # noqa: E731
    return engine.search(q, model=model, page=page, size=size, popularity=popularity, expand=expand,
                         fast=fast, rel=ids(rel), nonrel=ids(nonrel), attitude=attitude or None)


@app.get("/api/complete")
def complete(q: str = Query("", description="搜尋框目前的內容")):
    return engine.complete(q)


@app.get("/api/rag")
def rag_answer(
    q: str = Query("", description="問題"),
    k: int = Query(6, ge=1, le=12, description="交給語言模型的貼文數"),
    compare: bool = Query(False, description="另外產生一份不給貼文的回答,對照有無 RAG 的差別"),
    lang: str = Query("zh", description="回答的語言:zh 或 en"),
):
    return engine.rag(q, k=k, compare=compare, lang=lang)


@app.get("/api/similar/{post_id}")
def similar(post_id: str):
    if post_id not in engine.doc_of:
        raise HTTPException(404, "找不到這篇貼文")
    return engine.similar(post_id)


@app.get("/api/stats")
def stats():
    return engine.stats()


@app.get("/")
def home():
    return FileResponse(BASE / "web" / "index.html")


# --------------------------------------------------------------------------- 人工標註
def _require(body, *keys) -> None:
    """格式不對一律回 400;少了 label / rel 不能當成「刪除」,要明確送 null 才算。"""
    if not isinstance(body, dict) or any(k not in body for k in keys):
        raise HTTPException(400, "需要 JSON 物件,欄位:" + ", ".join(keys))


@app.get("/annotate")
def annotate_page():
    return FileResponse(BASE / "web" / "annotate.html")


@app.get("/api/annotate/guide")
def annotate_guide():
    return {"labels": list(LABELS), "zh": ZH, "en": EN, "guide": GUIDE, "rules": RULES}


@app.get("/api/annotate/next")
def annotate_next(annotator: str = Query("", description="標註者名稱")):
    return annotate.next_post(DATA, {p["id"]: p for p in engine.posts})


@app.post("/api/annotate")
def annotate_save(body: Any = Body(None)):
    """{"id", "label", "annotator"};label 為 null 表示刪掉這筆(復原)。"""
    _require(body, "id", "label")
    try:
        done, total = annotate.set_label(DATA, body.get("id"), body.get("label"), body.get("annotator"))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "done": done, "total": total}


@app.get("/api/judge/next")
def judge_next():
    return annotate.next_pair(DATA)


@app.post("/api/judge")
def judge_save(body: Any = Body(None)):
    """{"qid", "doc_id", "rel"};rel 是 0 / 1 / 2,null 表示刪掉。"""
    _require(body, "qid", "doc_id", "rel")
    try:
        done, total = annotate.set_judgment(DATA, body.get("qid"), body.get("doc_id"), body.get("rel"))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "done": done, "total": total}


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
