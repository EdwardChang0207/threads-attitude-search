"""LLM zero-shot 態度分類(提案:和 Naive Bayes 用同一份評估資料比較)。

zero-shot 的意思是提示裡只有類別定義,不給任何標好的例子。模型用本機的 Ollama,
用 JSON schema 限制輸出只能是四個類別之一,temperature 設 0 讓結果可重現。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .attitude import GUIDE, LABELS, RULES, ZH
from .rag import OllamaGenerator

PROMPT_VERSION = "v2"
# 先寫一句理由再給類別:小模型先說出判斷依據,分類會比直接猜穩定
SCHEMA = {"type": "object",
          "properties": {"reason": {"type": "string"}, "label": {"type": "string", "enum": list(LABELS)}},
          "required": ["reason", "label"]}


def build_prompt(text: str) -> str:
    classes = "\n".join(f"- {label}({ZH[label]}):{GUIDE[label]['zh']}" for label in LABELS)
    rules = "\n".join(f"{i}. {rule}" for i, rule in enumerate(RULES["zh"], 1))
    body = " ".join((text or "").split())[:600]
    return (
        "你是社群貼文的態度標註員。讀下面這篇 Threads 貼文,判斷作者對貼文談論對象(人、事、物)的態度,"
        "從四類中選最符合的一類:\n"
        f"{classes}\n"
        f"判斷規則:\n{rules}\n"
        '只輸出 JSON:{"reason": "一句話說明依據", "label": "類別的英文名稱"}。\n\n'
        f"貼文:\n{body}"
    )


def parse_label(raw: str) -> str | None:
    """模型的輸出 -> 類別;先當 JSON 解,不行再找類別名稱。認不出來回傳 None。"""
    try:
        label = json.loads(raw).get("label")
        if label in LABELS:
            return label
    except (ValueError, AttributeError):
        pass
    found = re.search("|".join(LABELS), (raw or "").lower())
    return found.group() if found else None


class ZeroShotClassifier:
    def __init__(self, generator=None):
        self.generator = generator or OllamaGenerator()
        self.model = self.generator.resolve_model()

    def classify(self, text: str) -> str | None:
        if self.model is None:
            raise RuntimeError("連不上 Ollama,或還沒下載模型")
        raw = self.generator.generate(build_prompt(text), self.model, temperature=0.0, fmt=SCHEMA, num_predict=120)
        return parse_label(raw)


def label_posts(posts: list[dict], out_path: str | Path, classifier: ZeroShotClassifier | None = None,
                progress=None, save_every: int = 20) -> dict:
    """替 posts 標上 zero-shot 類別並存檔。已經標過的(同一個模型、同一版提示)會跳過,所以中斷後可以接著跑。"""
    classifier = classifier or ZeroShotClassifier()
    out_path = Path(out_path)
    state = {"model": classifier.model, "prompt_version": PROMPT_VERSION, "labels": {}}
    if out_path.exists():
        old = json.loads(out_path.read_text(encoding="utf-8"))
        if old.get("model") == classifier.model and old.get("prompt_version") == PROMPT_VERSION:
            state["labels"] = old.get("labels", {})
    todo = [p for p in posts if p["id"] not in state["labels"]]
    for n, post in enumerate(todo, 1):
        label = classifier.classify(post.get("text") or "")
        state["labels"][post["id"]] = label or "objective"   # 認不出來的當客觀,並不常見
        if n % save_every == 0 or n == len(todo):
            tmp = out_path.with_suffix(".tmp")   # 先寫暫存檔再換名,別的程式不會讀到寫到一半的檔案
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(out_path)
            if progress:
                progress(n, len(todo))
    return state
