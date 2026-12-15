"""檢索增強生成 RAG(講義 LLM、RAG;SLP3 第 11 章;HW3)。

流程:檢索器取回前 k 篇貼文 -> 組成帶編號的提示 -> 呼叫語言模型 -> 回答裡用 [編號] 引用來源。

生成端用本機的 Ollama(HW3 建議的做法)。環境變數:
    OLLAMA_HOST   預設 http://127.0.0.1:11434
    RAG_MODEL     指定模型名稱;沒設就用 Ollama 裡第一個已下載的模型
連不上 Ollama 時不會假裝有答案,而是回傳檢索到的段落與組好的提示。
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

SYSTEM = (
    "你是 Threads 貼文查詢系統的助理。只能根據下面提供的貼文回答問題,"
    "其中有些貼文可能和問題無關,請忽略。每個論點後面用 [編號] 標出依據的貼文。"
    "如果貼文裡找不到答案,就直接說找不到,不要自行補充。用繁體中文、三到五句話回答。"
)
# 英文介面用:貼文仍是中文,只要求模型用英文作答
SYSTEM_EN = (
    "You are the assistant of a search system for Threads posts. Answer the question using only the posts "
    "provided below; some of them may be irrelevant, so ignore those. After each claim, cite the posts it rests on "
    "as [number]. If the posts do not contain the answer, say so plainly and add nothing of your own. "
    "The posts are in Chinese; answer in English, in three to five sentences."
)
BASELINE = {"zh": "用繁體中文、三到五句話回答:{q}", "en": "Answer in English, in three to five sentences: {q}"}


def build_prompt(question: str, passages: list[dict], lang: str = "zh") -> str:
    """passages: [{'n': 1, 'text': ..., 'username': ...}]。lang 決定指示與回答的語言(zh 或 en)。"""
    blocks = [f"[{p['n']}] @{p.get('username') or '?'}:{' '.join((p.get('text') or '').split())[:400]}" for p in passages]
    if lang == "en":
        return f"{SYSTEM_EN}\n\nPosts:\n" + "\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"
    return f"{SYSTEM}\n\n貼文:\n" + "\n".join(blocks) + f"\n\n問題:{question}\n回答:"


def cited_numbers(answer: str, n_passages: int) -> list[int]:
    """回答裡實際引用到的編號,用來檢查模型有沒有引用不存在的來源。

    模型常把幾個來源寫在同一組括號裡([1, 5]、[3、4]),所以整組括號一起拆。
    """
    found = {int(n) for group in re.findall(r"\[([\d\s,、]+)\]", answer or "") for n in re.findall(r"\d+", group)}
    return sorted(n for n in found if 1 <= n <= n_passages)


class OllamaGenerator:
    def __init__(self, host: str | None = None, model: str | None = None, timeout: float = 120.0):
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host
        self.model = model or os.environ.get("RAG_MODEL")
        self.timeout = timeout

    def _call(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(self.host + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as res:
            return json.loads(res.read().decode("utf-8"))

    def resolve_model(self) -> str | None:
        """回傳可用的模型名稱;Ollama 沒開或沒有任何模型時回傳 None。"""
        try:
            models = [m["name"] for m in self._call("/api/tags", timeout=1.5).get("models", [])]
        except (urllib.error.URLError, OSError, ValueError, KeyError):
            return None
        if self.model:
            return self.model if any(m == self.model or m.split(":")[0] == self.model for m in models) else None
        return models[0] if models else None

    def generate(self, prompt: str, model: str, temperature: float = 0.2, fmt: dict | None = None,
                 num_predict: int | None = None) -> str:
        """temperature 設低:RAG 要的是忠於來源,不是多樣性。

        fmt 是 JSON schema,給了就限制模型只能輸出符合的 JSON(分類用);num_predict 限制輸出長度。
        """
        payload = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": temperature}}
        if fmt is not None:
            payload["format"] = fmt
        if num_predict is not None:
            payload["options"]["num_predict"] = num_predict
        out = self._call("/api/generate", payload)
        return (out.get("response") or "").strip()


def answer(question: str, passages: list[dict], generator=None, compare: bool = False, lang: str = "zh") -> dict:
    """passages 是檢索器的結果。compare=True 時另外問一次不給貼文的版本,對照有無 RAG 的差別。"""
    generator = generator or OllamaGenerator()
    lang = lang if lang in BASELINE else "zh"
    prompt = build_prompt(question, passages, lang)
    out = {"question": question, "passages": passages, "prompt": prompt,
           "model": None, "answer": None, "cited": [], "baseline": None, "error": None}
    model = generator.resolve_model()
    if model is None:
        out["error"] = "no_llm"
        return out
    out["model"] = model
    try:
        out["answer"] = generator.generate(prompt, model)
        out["cited"] = cited_numbers(out["answer"], len(passages))
        if compare:
            out["baseline"] = generator.generate(BASELINE[lang].format(q=question), model)
    except (urllib.error.URLError, OSError, ValueError) as err:
        out["error"] = f"llm_failed: {err}"
    return out
