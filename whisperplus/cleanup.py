"""Stage 7 - LLM cleanup (optional, OFF by default).

An instruction-tuned LLM fixes punctuation, capitalisation and the spelling
of terms from your vocabulary file. LLMs love to "improve" text, which would
make the transcript less faithful, so three guards are in place:

  1. A strict prompt: fix only, never add, remove or reorder words.
  2. Each line is sent with a number and must come back with the same number.
  3. Each returned line is compared with the original; if too many words
     changed, the original line is kept.

Always re-run the benchmark with and without cleanup: keep it only if WER
does not go up.
"""
from __future__ import annotations

import difflib
import json
import re
import urllib.request
from typing import Optional

from .types import Segment

SYSTEM = (
    "You correct speech-recognition transcripts. Fix punctuation, capitalisation "
    "and the spelling of the listed vocabulary terms ONLY. Never add, remove, "
    "reorder or paraphrase words. Never answer or comment on the content. "
    "Return every line with its [number] prefix, one per line, nothing else."
)

LINE_RE = re.compile(r"^\s*\[(\d+)\]\s?(.*)$")


def similarity(a: str, b: str) -> float:
    """Word-level similarity between 0 and 1 (case and punctuation ignored)."""
    norm = lambda s: re.sub(r"[^\w\s']", " ", s.lower()).split()
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def accept(original: str, fixed: str, min_similarity: float = 0.85) -> str:
    fixed = fixed.strip()
    if not fixed:
        return original
    return fixed if similarity(original, fixed) >= min_similarity else original


def build_prompt(lines: list[str], vocab: list[str]) -> str:
    vocab_txt = ", ".join(vocab) if vocab else "(none)"
    body = "\n".join(f"[{i}] {t}" for i, t in enumerate(lines))
    return f"Vocabulary terms: {vocab_txt}\n\nTranscript lines:\n{body}"


def parse_reply(reply: str, n: int) -> dict[int, str]:
    out = {}
    for line in reply.splitlines():
        m = LINE_RE.match(line)
        if m and int(m.group(1)) < n:
            out[int(m.group(1))] = m.group(2)
    return out


class TransformersLLM:
    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"):
        from transformers import pipeline
        self.pipe = pipeline("text-generation", model=model_id,
                             device_map="auto", torch_dtype="auto")

    def chat(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        res = self.pipe(msgs, max_new_tokens=1024, do_sample=False)
        return res[0]["generated_text"][-1]["content"]


class OllamaLLM:
    """For running on your own machine with Ollama (e.g. qwen2.5:3b)."""

    def __init__(self, model_id: str = "qwen2.5:3b", host: str = "http://localhost:11434"):
        self.model_id, self.host = model_id, host

    def chat(self, system: str, user: str) -> str:
        payload = {"model": self.model_id, "stream": False, "options": {"temperature": 0},
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"]["content"]


def load_llm(backend: str = "transformers", model_id: Optional[str] = None):
    if backend == "ollama":
        return OllamaLLM(model_id or "qwen2.5:3b")
    return TransformersLLM(model_id or "Qwen/Qwen2.5-1.5B-Instruct")


def clean_segments(segments: list[Segment], llm, vocab: list[str],
                   batch: int = 12) -> tuple[int, int]:
    """Clean segment texts in place. Returns (changed, rejected) counts."""
    changed = rejected = 0
    for i in range(0, len(segments), batch):
        group = segments[i:i + batch]
        lines = [s.text for s in group]
        reply = llm.chat(SYSTEM, build_prompt(lines, vocab))
        fixed = parse_reply(reply, len(lines))
        for j, seg in enumerate(group):
            if j not in fixed:
                continue
            new = accept(seg.text, fixed[j])
            if new == seg.text and fixed[j].strip() != seg.text:
                rejected += 1
            elif new != seg.text:
                changed += 1
            seg.text = new
    return changed, rejected
