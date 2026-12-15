"""人工標註與人工相關判斷的檔案讀寫。

態度標註寫進 data/labels_manual.json,相關判斷寫進 data/qrels_manual.json。
每個函式都收資料夾路徑當參數,測試時可以指到暫存資料夾,不會動到真正的資料。
寫檔先寫暫存檔再 os.replace,中途當掉也不會留下寫一半的 JSON。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import tempfile
import threading
from pathlib import Path

from .attitude import LABELS

SEED = 20251214          # 固定的洗牌順序:主題混在一起,而且每次呼叫順序都一樣
_LOCK = threading.Lock()  # 讀-改-寫要一次做完,兩個人同時送出才不會互相蓋掉


def read_json(path: Path, default):
    """檔案不存在或暫時不是合法 JSON(別的程式寫到一半)時回傳 default。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, obj) -> None:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# --------------------------------------------------------------------------- 態度標註
def sample(data_dir) -> list[str]:
    return [str(i) for i in read_json(Path(data_dir) / "attitude_sample.json", [])]


def manual_labels(data_dir) -> dict:
    labels = read_json(Path(data_dir) / "labels_manual.json", {})
    return labels if isinstance(labels, dict) else {}


def attitude_progress(data_dir) -> tuple[int, int]:
    ids, done = sample(data_dir), manual_labels(data_dir)
    return sum(1 for i in ids if i in done), len(ids)


def next_post(data_dir, posts_by_id: dict) -> dict:
    """還沒有人工標註的下一篇。只給貼文本身,不透露語言模型或暫代標註的答案,以免影響判斷。"""
    order = sample(data_dir)
    random.Random(SEED).shuffle(order)
    labels = manual_labels(data_dir)
    done = sum(1 for i in order if i in labels)
    for pid in order:
        if pid not in labels and pid in posts_by_id:
            p = posts_by_id[pid]
            post = {"id": pid, "text": p.get("text") or "", "username": p["author"].get("username"),
                    "created_at": p.get("created_at"), "url": p.get("url")}
            return {"done": done, "total": len(order), "post": post}
    return {"done": done, "total": len(order), "post": None}


def set_label(data_dir, post_id, label, annotator) -> tuple[int, int]:
    """存一筆標註;label 是 None 時刪掉(復原)。輸入不合法時丟 ValueError。"""
    post_id = str(post_id or "")
    if post_id not in set(sample(data_dir)):
        raise ValueError("id 不在標註樣本裡")
    if label is not None and label not in LABELS:
        raise ValueError(f"label 必須是 {', '.join(LABELS)} 其中之一,或 null")
    path = Path(data_dir) / "labels_manual.json"
    with _LOCK:
        labels = manual_labels(data_dir)
        if label is None:
            labels.pop(post_id, None)
        else:
            labels[post_id] = {"label": label, "annotator": str(annotator or "anonymous").strip()[:40] or "anonymous",
                               "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        write_json(path, labels)
    return attitude_progress(data_dir)


# --------------------------------------------------------------------------- 相關判斷
def pool_pairs(data_dir) -> list[tuple[dict, dict]]:
    """池裡所有 (查詢, 文件) 配對,依查詢再依文件排序。"""
    pool = sorted(read_json(Path(data_dir) / "pool.json", []), key=lambda q: q["id"])
    return [(q, d) for q in pool for d in sorted(q["docs"], key=lambda d: d["id"])]


def manual_qrels(data_dir) -> dict:
    qrels = read_json(Path(data_dir) / "qrels_manual.json", {})
    return qrels if isinstance(qrels, dict) else {}


def judge_progress(data_dir) -> tuple[int, int]:
    pairs, qrels = pool_pairs(data_dir), manual_qrels(data_dir)
    return sum(1 for q, d in pairs if d["id"] in qrels.get(q["id"], {})), len(pairs)


def next_pair(data_dir) -> dict:
    pairs, qrels = pool_pairs(data_dir), manual_qrels(data_dir)
    done = sum(1 for q, d in pairs if d["id"] in qrels.get(q["id"], {}))
    for q, d in pairs:
        if d["id"] not in qrels.get(q["id"], {}):
            return {"done": done, "total": len(pairs), "query": {"id": q["id"], "query": q["query"], "need": q.get("need")},
                    "doc": {"id": d["id"], "text": d.get("text") or ""}}
    return {"done": done, "total": len(pairs), "query": None, "doc": None}


def set_judgment(data_dir, qid, doc_id, rel) -> tuple[int, int]:
    """存一筆相關判斷(0 不相關、1 部分相關、2 相關);rel 是 None 時刪掉。"""
    qid, doc_id = str(qid or ""), str(doc_id or "")
    if (qid, doc_id) not in {(q["id"], d["id"]) for q, d in pool_pairs(data_dir)}:
        raise ValueError("這組 (qid, doc_id) 不在 pool.json 裡")
    if rel is not None and (isinstance(rel, bool) or rel not in (0, 1, 2)):
        raise ValueError("rel 必須是 0、1、2 或 null")
    path = Path(data_dir) / "qrels_manual.json"
    with _LOCK:
        qrels = manual_qrels(data_dir)
        if rel is None:
            qrels.get(qid, {}).pop(doc_id, None)
            if qid in qrels and not qrels[qid]:
                del qrels[qid]
        else:
            qrels.setdefault(qid, {})[doc_id] = int(rel)
        write_json(path, qrels)
    return judge_progress(data_dir)
