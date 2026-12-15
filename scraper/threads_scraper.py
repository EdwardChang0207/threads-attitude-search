#!/usr/bin/env python3
"""Threads 熱門貼文爬蟲(未登入的公開首頁動態)。

原理
----
未登入時 https://www.threads.com/ 會顯示該地區(台灣)的熱門貼文,
每次載入的 HTML 內嵌 5 篇(``<script type="application/json" data-sjs>`` 裡的
``thread_items``),每次重新載入都會換一批。
本程式用 Playwright 反覆載入首頁(只抓 HTML 文件本身,其餘資源一律不載入)、
解析內嵌資料成乾淨的欄位並去重。

首頁的熱門池只有近 24 小時、約數百篇,所以第二階段會拿首頁貼文帶出的「主題」
(topic)去載入公開的主題搜尋頁 ``/search?q=<主題>&serp_type=tags``,
每頁內嵌約 17–20 篇該主題的熱門貼文。

不登入、不偽裝指紋、不繞過登入牆或任何驗證;遇到連續失敗或被限流就停止。

用法
----
    # 一次跑完:開 4 個 worker 平行抓到 3000 篇後合併輸出
    python3 threads_scraper.py crawl --workers 4 --target 3000 --out threads_hot_posts.json

    # 或分開執行(每個 worker 寫自己的分片,彼此共用同一個 shard 目錄來計算全域進度)
    python3 threads_scraper.py worker --worker 0 --shard-dir shards --target 3000
    python3 threads_scraper.py topics --worker 10 --slot 0 --workers 1 --shard-dir shards --target 3000
    python3 threads_scraper.py merge  --shard-dir shards --out threads_hot_posts.json --limit 3000

需求: pip install playwright && python3 -m playwright install chromium
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import pathlib
import random
import re
import subprocess
import sys
import time
import urllib.parse
import zlib

URL = "https://www.threads.com/"
SEARCH_URL = "https://www.threads.com/search?q={q}&serp_type={serp}"
HOME_SOURCE = "threads.com logged-out home feed (TW)"
EMBEDDED_JSON = re.compile(r'<script type="application/json"[^>]*>(.*?)</script>', re.S)
MEDIA_TYPES = {1: "image", 2: "video", 8: "carousel", 19: "text"}

EXIT_OK = 0          # 全域目標達成
EXIT_BLOCKED = 2     # 連續失敗/被限流,停止
EXIT_LIMIT = 3       # 到達載入次數或時間上限
EXIT_EXHAUSTED = 4   # 幾乎抓不到新貼文(熱門池已見底)


# --------------------------------------------------------------------------- 解析
def _iso(ts) -> str | None:
    if not ts:
        return None
    return dt.datetime.fromtimestamp(int(ts), tz=dt.timezone.utc).isoformat()


def parse_post(post: dict) -> dict | None:
    """把 GraphQL 的 post 節點轉成精簡紀錄;無法辨識時回傳 None。"""
    pk = post.get("pk") or post.get("id")
    if not pk:
        return None
    info = post.get("text_post_app_info") or {}
    user = post.get("user") or {}
    caption = post.get("caption") or {}
    fragments = ((info.get("text_fragments") or {}).get("fragments")) or []

    mentions, links, plain = [], [], []
    for frag in fragments:
        if frag.get("plaintext"):
            plain.append(frag["plaintext"])
        mentioned = ((frag.get("mention_fragment") or {}).get("mentioned_user")) or {}
        if mentioned.get("username"):
            mentions.append(mentioned["username"])
        link = frag.get("link_fragment") or {}
        href = frag.get("linkified_web_url") or link.get("uri") or link.get("url")
        if href:
            links.append(href)

    text = caption.get("text")
    if text is None:
        text = "".join(plain)

    username = user.get("username")
    code = post.get("code")
    url = post.get("permalink") or (
        f"https://www.threads.com/@{username}/post/{code}" if username and code else None
    )

    media_type = post.get("media_type")
    carousel = post.get("carousel_media") or []
    if carousel:
        media_count = len(carousel)
    elif media_type in (1, 2):
        media_count = 1
    else:
        media_count = 0

    quoted = None
    quoted_post = (info.get("share_info") or {}).get("quoted_post")
    if quoted_post:
        q_user = (quoted_post.get("user") or {}).get("username")
        q_code = quoted_post.get("code")
        quoted = {
            "username": q_user,
            "url": f"https://www.threads.com/@{q_user}/post/{q_code}" if q_user and q_code else None,
            "text": (quoted_post.get("caption") or {}).get("text"),
        }

    preview = info.get("link_preview_attachment") or {}
    link_preview = None
    if preview:
        link_preview = {"url": preview.get("url"), "title": preview.get("title")}

    tag = info.get("tag_header") or {}
    return {
        "id": str(pk),
        "code": code,
        "url": url,
        "author": {
            "id": str(user.get("pk") or user.get("id") or "") or None,
            "username": username,
            "full_name": user.get("full_name"),
            "is_verified": bool(user.get("is_verified")),
        },
        "text": text or "",
        "created_at": _iso(post.get("taken_at")),
        "taken_at": post.get("taken_at"),
        "like_count": post.get("like_count"),
        "reply_count": info.get("direct_reply_count"),
        "repost_count": info.get("repost_count"),
        "quote_count": info.get("quote_count"),
        "share_count": info.get("reshare_count"),
        "topic": tag.get("display_name"),
        "language": post.get("detected_language"),
        "media_type": MEDIA_TYPES.get(media_type, f"other:{media_type}"),
        "media_count": media_count,
        "mentions": mentions,
        "links": links,
        "link_preview": link_preview,
        "quoted_post": quoted,
        "is_reply": bool(info.get("is_reply")),
    }


def _find_threads(node, found: list) -> None:
    """遞迴找出所有帶有 thread_items 的節點(不依賴外層包裝的結構)。"""
    if isinstance(node, dict):
        if isinstance(node.get("thread_items"), list):
            found.append(node)
        else:
            for value in node.values():
                _find_threads(value, found)
    elif isinstance(node, list):
        for value in node:
            _find_threads(value, found)


def extract_threads(html: str) -> list[dict]:
    """從首頁 HTML 內嵌的 JSON 取出討論串節點。"""
    threads: list[dict] = []
    for block in EMBEDDED_JSON.findall(html):
        if "thread_items" not in block:
            continue
        try:
            _find_threads(json.loads(block), threads)
        except ValueError:
            continue
    return threads


def parse_threads(threads: list[dict]) -> list[dict]:
    """討論串節點 -> 貼文紀錄(每串取首篇,同作者的續篇放進 thread_continuation)。"""
    records = []
    for thread in threads:
        posts = [it.get("post") for it in thread.get("thread_items") or [] if it.get("post")]
        if not posts:
            continue
        head = parse_post(posts[0])
        if not head:
            continue
        head["thread_continuation"] = [
            ((p.get("caption") or {}).get("text") or "") for p in posts[1:]
            if (p.get("user") or {}).get("username") == head["author"]["username"]
        ]
        records.append(head)
    return records


# --------------------------------------------------------------------------- 分片 I/O
def read_shard_ids(path: pathlib.Path) -> set[str]:
    ids = set()
    if not path.exists():
        return ids
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                ids.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                continue  # 其他 worker 正寫到一半的行
    return ids


def global_ids(shard_dir: pathlib.Path) -> set[str]:
    ids: set[str] = set()
    for path in shard_dir.glob("shard_*.jsonl"):
        ids |= read_shard_ids(path)
    return ids


# --------------------------------------------------------------------------- worker
def run_worker(args) -> int:
    from playwright.sync_api import TimeoutError as PWTimeout
    from playwright.sync_api import sync_playwright

    shard_dir = pathlib.Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard = shard_dir / f"shard_{args.worker:02d}.jsonl"
    tag = f"[w{args.worker:02d}]"

    own = read_shard_ids(shard)
    known = global_ids(shard_dir) | own
    started = time.time()
    failures = 0          # 連續失敗次數
    stale = 0             # 連續 0 新貼文的載入次數
    recent_new: list[int] = []  # 最近每次載入的新貼文數

    def log(msg: str) -> None:
        print(f"{tag} {msg}", flush=True)

    def block(route) -> None:
        # 只需要 HTML 文件本身;腳本、樣式、圖片等一律不載入,減少雙方負擔
        if route.request.resource_type == "document":
            route.continue_()
        else:
            route.abort()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)

        def new_page():
            ctx = browser.new_context(locale="zh-TW", viewport={"width": 1280, "height": 900})
            ctx.route("**/*", block)
            return ctx, ctx.new_page()

        ctx, page = new_page()
        loads_in_ctx = 0
        code = EXIT_LIMIT
        out = shard.open("a", encoding="utf-8")
        try:
            for load in range(1, args.max_loads + 1):
                if time.time() - started > args.max_minutes * 60:
                    log(f"到達時間上限 {args.max_minutes} 分鐘,停止")
                    break

                nav_status = None
                records: list[dict] | None = None
                error = None
                try:
                    nav = page.goto(URL, wait_until="domcontentloaded", timeout=45000)
                    nav_status = nav.status if nav else None
                    records = parse_threads(extract_threads(nav.text() if nav else ""))
                except PWTimeout:
                    error = "載入逾時"
                except Exception as exc:  # noqa: BLE001 - 網路/解析錯誤都視為一次失敗
                    error = f"{type(exc).__name__}: {str(exc)[:120]}"

                if nav_status in (403, 429) or (not records and "/login" in page.url):
                    error = f"疑似被限流或要求登入 (status={nav_status}, url={page.url})"

                if error or not records:
                    failures += 1
                    wait = min(15 * 2 ** (failures - 1), 180)
                    log(f"load {load} 失敗 #{failures}: {error or f'頁面沒有內嵌貼文 (status={nav_status})'};{wait}s 後重試")
                    if failures >= args.max_failures:
                        log("連續失敗過多,停止(不嘗試繞過)。")
                        code = EXIT_BLOCKED
                        break
                    time.sleep(wait)
                    ctx.close()
                    ctx, page = new_page()
                    loads_in_ctx = 0
                    continue

                failures = 0
                loads_in_ctx += 1
                scraped_at = dt.datetime.now(dt.timezone.utc).isoformat()
                fresh = list({r["id"]: r for r in records if r["id"] not in known}.values())
                for rec in fresh:
                    rec["scraped_at"] = scraped_at
                    rec["source"] = HOME_SOURCE
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    known.add(rec["id"])
                    own.add(rec["id"])
                out.flush()

                stale = 0 if fresh else stale + 1
                recent_new.append(len(fresh))
                recent_new[:] = recent_new[-args.window:]

                if load % args.sync_every == 0:
                    known |= global_ids(shard_dir)
                log(f"load {load}: +{len(fresh)}/{len(records)} 新 (本片 {len(own)}, 全域 {len(known)}/{args.target})")

                if len(known) >= args.target:
                    known |= global_ids(shard_dir)
                    log(f"全域目標達成:{len(known)} 篇")
                    code = EXIT_OK
                    break
                if len(recent_new) >= args.window and sum(recent_new) < args.min_new:
                    log(f"最近 {args.window} 次載入只多 {sum(recent_new)} 篇,熱門池大概見底,停止")
                    code = EXIT_EXHAUSTED
                    break

                if loads_in_ctx >= args.recycle or stale >= 3:
                    ctx.close()
                    ctx, page = new_page()
                    loads_in_ctx = 0
                    stale = 0
                time.sleep(args.delay + random.uniform(0, args.delay))
        finally:
            out.close()
            browser.close()

    log(f"結束 code={code} 本片 {len(own)} 篇,全域 {len(global_ids(shard_dir))} 篇,耗時 {time.time() - started:.0f}s")
    return code


# --------------------------------------------------------------------------- topics
def shard_topics(shard_dir: pathlib.Path) -> list[str]:
    """所有分片裡出現過的主題,依出現次數由多到少。"""
    counts: collections.Counter = collections.Counter()
    for path in shard_dir.glob("shard_*.jsonl"):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    topic = json.loads(line).get("topic")
                except ValueError:
                    continue
                if topic:
                    counts[topic] += 1
    return [topic for topic, _ in counts.most_common()]


def run_topics(args) -> int:
    """第二階段:載入各主題的公開搜尋頁,收集該主題的熱門貼文。"""
    from playwright.sync_api import TimeoutError as PWTimeout
    from playwright.sync_api import sync_playwright

    shard_dir = pathlib.Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard = shard_dir / f"shard_{args.worker:02d}.jsonl"
    done_path = shard_dir / f"topics_done_{args.worker:02d}.txt"
    tag = f"[t{args.worker:02d}]"
    serp_types = [x for x in args.serp_types.split(",") if x]

    def log(msg: str) -> None:
        print(f"{tag} {msg}", flush=True)

    def mine(topic: str) -> bool:
        return zlib.crc32(topic.encode("utf-8")) % args.workers == args.slot

    done = set(done_path.read_text(encoding="utf-8").splitlines()) if done_path.exists() else set()
    skipped: set[str] = set()   # 這次執行中失敗過的,不再重試
    own = read_shard_ids(shard)
    known = global_ids(shard_dir) | own
    started = time.time()
    failures = 0
    empty_streak = 0
    pages = 0

    def block(route) -> None:
        if route.request.resource_type == "document":
            route.continue_()
        else:
            route.abort()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not args.headed)

        def new_page():
            ctx = browser.new_context(locale="zh-TW", viewport={"width": 1280, "height": 900})
            ctx.route("**/*", block)
            return ctx, ctx.new_page()

        ctx, page = new_page()
        code = None
        out = shard.open("a", encoding="utf-8")
        done_fh = done_path.open("a", encoding="utf-8")
        try:
            while code is None:
                progressed = False
                for serp in serp_types:
                    while code is None:
                        batch = [
                            t for t in shard_topics(shard_dir)
                            if mine(t) and f"{serp}\t{t}" not in done and f"{serp}\t{t}" not in skipped
                        ]
                        if not batch:
                            break
                        for topic in batch:
                            key = f"{serp}\t{topic}"
                            if time.time() - started > args.max_minutes * 60:
                                log(f"到達時間上限 {args.max_minutes} 分鐘,停止")
                                code = EXIT_LIMIT
                                break
                            if args.max_pages and pages >= args.max_pages:
                                log(f"到達頁數上限 {args.max_pages},停止")
                                code = EXIT_LIMIT
                                break

                            url = SEARCH_URL.format(q=urllib.parse.quote(topic), serp=serp)
                            nav_status, records, error = None, None, None
                            try:
                                nav = page.goto(url, wait_until="domcontentloaded", timeout=45000)
                                nav_status = nav.status if nav else None
                                records = parse_threads(extract_threads(nav.text() if nav else ""))
                            except PWTimeout:
                                error = "載入逾時"
                            except Exception as exc:  # noqa: BLE001
                                error = f"{type(exc).__name__}: {str(exc)[:120]}"
                            if nav_status in (403, 429) or "/login" in page.url:
                                error = f"疑似被限流或要求登入 (status={nav_status}, url={page.url[:80]})"
                            pages += 1

                            if error:
                                failures += 1
                                skipped.add(key)
                                wait = min(15 * 2 ** (failures - 1), 180)
                                log(f"「{topic}」({serp}) 失敗 #{failures}: {error};{wait}s 後繼續")
                                if failures >= args.max_failures:
                                    log("連續失敗過多,停止(不嘗試繞過)。")
                                    code = EXIT_BLOCKED
                                    break
                                time.sleep(wait)
                                ctx.close()
                                ctx, page = new_page()
                                continue

                            failures = 0
                            progressed = True
                            scraped_at = dt.datetime.now(dt.timezone.utc).isoformat()
                            fresh = list({r["id"]: r for r in records if r["id"] not in known}.values())
                            for rec in fresh:
                                rec["scraped_at"] = scraped_at
                                rec["source"] = f"threads.com public topic search ({serp})"
                                rec["source_type"] = "topic_search"
                                rec["search_topic"] = topic
                                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                known.add(rec["id"])
                                own.add(rec["id"])
                            out.flush()
                            done.add(key)
                            done_fh.write(key + "\n")
                            done_fh.flush()

                            empty_streak = 0 if records else empty_streak + 1
                            if pages % args.sync_every == 0:
                                known |= global_ids(shard_dir)
                            log(f"「{topic}」({serp}): +{len(fresh)}/{len(records)} 新 (本片 {len(own)}, 全域 {len(known)}/{args.target})")

                            if len(known) >= args.target:
                                known |= global_ids(shard_dir)
                                log(f"全域目標達成:{len(known)} 篇")
                                code = EXIT_OK
                                break
                            if empty_streak >= args.max_empty:
                                log(f"連續 {empty_streak} 個主題頁沒有貼文,疑似被擋,停止")
                                code = EXIT_BLOCKED
                                break
                            time.sleep(args.delay + random.uniform(0, args.delay))
                    if code is not None:
                        break
                if code is None and not progressed:
                    log("這個 worker 負責的主題都處理完了")
                    code = EXIT_EXHAUSTED
        finally:
            out.close()
            done_fh.close()
            browser.close()

    log(f"結束 code={code} 本片 {len(own)} 篇,全域 {len(global_ids(shard_dir))} 篇,載入 {pages} 頁,耗時 {time.time() - started:.0f}s")
    return code


# --------------------------------------------------------------------------- merge
def _source_type(rec: dict) -> str:
    if rec.get("source_type"):
        return rec["source_type"]
    return "home_feed" if rec.get("source") == HOME_SOURCE else "topic_search"


def run_merge(args) -> int:
    """合併去重。首頁熱門(Threads 自己挑的)全數保留,其餘名額由主題搜尋貼文依按讚數補滿。"""
    shard_dir = pathlib.Path(args.shard_dir)
    posts: dict[str, dict] = {}
    for path in sorted(shard_dir.glob("shard_*.jsonl")):
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                rec["source_type"] = _source_type(rec)
                rec.setdefault("search_topic", None)
                old = posts.get(rec["id"])
                if old is None:
                    posts[rec["id"]] = rec
                elif old["source_type"] != "home_feed" and rec["source_type"] == "home_feed":
                    posts[rec["id"]] = rec
    by_likes = lambda r: r.get("like_count") or 0  # noqa: E731
    home = sorted((r for r in posts.values() if r["source_type"] == "home_feed"), key=by_likes, reverse=True)
    rest = sorted((r for r in posts.values() if r["source_type"] != "home_feed"), key=by_likes, reverse=True)
    chosen = home + rest
    if args.limit:
        chosen = home[: args.limit] + rest[: max(args.limit - len(home), 0)]
    chosen.sort(key=by_likes, reverse=True)
    out = pathlib.Path(args.out)
    out.write_text(json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")
    kept_home = sum(1 for r in chosen if r["source_type"] == "home_feed")
    print(f"合併 {len(posts)} 篇不重複貼文(首頁熱門 {len(home)}、主題搜尋 {len(rest)})"
          f" -> 輸出 {len(chosen)} 篇(首頁熱門 {kept_home}、主題搜尋 {len(chosen) - kept_home})到 {out}")
    return 0


# --------------------------------------------------------------------------- crawl
def run_crawl(args) -> int:
    shard_dir = pathlib.Path(args.shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    shared = [
        "--shard-dir", str(shard_dir), "--target", str(args.target),
        "--delay", str(args.delay), "--max-minutes", str(args.max_minutes),
    ]

    def run_all(cmds) -> list[int]:
        procs = []
        for cmd in cmds:
            procs.append(subprocess.Popen([sys.executable, __file__, *cmd, *shared]))
            time.sleep(2)  # 錯開啟動
        return [p.wait() for p in procs]

    # 第一階段:首頁熱門。平均每次載入不到 1 篇新貼文就視為見底。
    codes = run_all(
        ["worker", "--worker", str(i), "--window", "30", "--min-new", "30"] for i in range(args.workers)
    )
    print("首頁階段結束代碼:", codes)
    if EXIT_BLOCKED not in codes and len(global_ids(shard_dir)) < args.target:
        # 第二階段:各主題的公開搜尋頁
        codes = run_all(
            ["topics", "--worker", str(50 + i), "--slot", str(i), "--workers", str(args.workers)]
            for i in range(args.workers)
        )
        print("主題階段結束代碼:", codes)
    args.limit = args.target
    return run_merge(args)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--shard-dir", default="threads_shards", help="分片(JSONL)目錄")
        p.add_argument("--target", type=int, default=3000, help="全域不重複貼文目標數")
        p.add_argument("--delay", type=float, default=1.0, help="每次載入後的基本等待秒數(另加同額隨機抖動)")
        p.add_argument("--max-minutes", type=float, default=90, help="單一 worker 的時間上限")

    w = sub.add_parser("worker", help="跑單一 worker")
    common(w)
    w.add_argument("--worker", type=int, default=0)
    w.add_argument("--max-loads", type=int, default=5000)
    w.add_argument("--max-failures", type=int, default=6, help="連續失敗幾次就停止")
    w.add_argument("--recycle", type=int, default=30, help="每幾次載入換一個新的瀏覽器 context")
    w.add_argument("--sync-every", type=int, default=5, help="每幾次載入重新讀取其他分片的進度")
    w.add_argument("--window", type=int, default=80, help="判斷熱門池見底的視窗(載入次數)")
    w.add_argument("--min-new", type=int, default=8, help="視窗內新貼文少於此數就停止")
    w.add_argument("--headed", action="store_true", help="顯示瀏覽器視窗")

    t = sub.add_parser("topics", help="第二階段:抓各主題的公開搜尋頁")
    common(t)
    t.add_argument("--worker", type=int, default=10, help="分片編號(不要和首頁 worker 重複)")
    t.add_argument("--slot", type=int, default=0, help="這個 worker 負責第幾份主題(0..workers-1)")
    t.add_argument("--workers", type=int, default=1, help="主題分成幾份")
    t.add_argument("--serp-types", default="tags,default", help="搜尋頁類型,依序處理")
    t.add_argument("--max-pages", type=int, default=0, help="最多載入幾頁(0 = 不限)")
    t.add_argument("--max-failures", type=int, default=6)
    t.add_argument("--max-empty", type=int, default=8, help="連續幾個主題頁沒有貼文就停止")
    t.add_argument("--sync-every", type=int, default=3)
    t.add_argument("--headed", action="store_true")

    m = sub.add_parser("merge", help="合併分片並輸出 JSON")
    m.add_argument("--shard-dir", default="threads_shards")
    m.add_argument("--out", default="threads_hot_posts.json")
    m.add_argument("--limit", type=int, default=3000, help="輸出前 N 篇(依按讚數排序);0 表示全部")

    c = sub.add_parser("crawl", help="平行跑多個 worker 後合併")
    common(c)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--out", default="threads_hot_posts.json")

    args = parser.parse_args()
    return {"worker": run_worker, "topics": run_topics, "merge": run_merge, "crawl": run_crawl}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
