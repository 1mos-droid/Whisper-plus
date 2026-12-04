"""Stage 7 - LLM cleanup (optional, OFF by default).

An instruction-tuned LLM fixes punctuation, capitalisation and the spelling
of terms from your vocabulary file. LLMs love to "improve" text, and even one
inserted word ("not") can reverse a sentence's meaning, so the rules are strict:

  1. A strict prompt: fix only, never add, remove or reorder words.
  2. Each line is sent with a number and must come back with the same number.
  3. A returned line is accepted ONLY if it has exactly the same words in the
     same order as the original, ignoring case and punctuation. Numbers are
     stricter: "1.5" must stay "1.5" (not "15"), "-5" must stay "-5".
     The single exception: a word that already resembles a term from your
     vocabulary may become that term ("kakrobiti" -> "Kokrobitey", never
     "the" -> "CHEMSA"); such swaps are listed separately in the JSON.
  4. The model's original text is kept in Segment.raw_text, and the timed
     words are updated to match, so text and timings never disagree.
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


def _bare(s: str) -> str:
    """Lowercase, letters/digits/apostrophes/hyphens only: 'Lord,' -> 'lord'."""
    return re.sub(r"[^\w'-]", "", s.lower()).strip("-")


_EDGE = re.compile(r"^[\"'(\[]+|[\"')\].,;:!?]+$")


def _core(token: str) -> str:
    """A token without its surrounding quotes/brackets/sentence punctuation.
    Inner characters are kept: '1.5,' -> '1.5', '-5.' -> '-5', '$20' -> '$20'."""
    prev = None
    while prev != token:
        prev, token = token, _EDGE.sub("", token)
    return token


def similarity(a: str, b: str) -> float:
    """Word-level similarity between 0 and 1 (case and punctuation ignored)."""
    norm = lambda s: [w for w in (_bare(t) for t in s.split()) if w]
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def _vocab_words(vocab: list[str]) -> set[str]:
    return {_bare(w) for term in vocab for w in term.split() if _bare(w)}


def compare_tokens(x: str, y: str, vocab_words: set[str]) -> str:
    """How token y differs from x: 'same', 'format' (punctuation/case only),
    'vocab' (a near-miss replaced by a vocabulary term) or 'changed'."""
    if x == y:
        return "same"
    if any(ch.isdigit() for ch in x + y):
        # Numbers: '1.5' -> '15', '-5' -> '5', '20%' -> '20' change meaning.
        # Only surrounding punctuation may change.
        return "format" if _core(x) == _core(y) else "changed"
    bx, by = _bare(x), _bare(y)
    if bx == by:
        return "format"
    if by in vocab_words and difflib.SequenceMatcher(None, bx, by).ratio() >= 0.5:
        return "vocab"  # 'kakrobiti' -> 'Kokrobitey' yes; 'the' -> 'CHEMSA' no
    return "changed"


def review_edit(original: str, fixed: str, vocab: Optional[list[str]] = None):
    """Decide on one cleaned line. Returns (accepted_text, vocab_swaps) where
    vocab_swaps lists (old, new) pairs, so they can be reported separately
    from the punctuation/case cleanup."""
    fixed = fixed.strip()
    a, b = original.split(), fixed.split()
    if not fixed or len(a) != len(b):
        return original, []  # a word was added or removed: reject
    words = _vocab_words(vocab or [])
    swaps = []
    for x, y in zip(a, b):
        kind = compare_tokens(x, y, words)
        if kind == "changed":
            return original, []
        if kind == "vocab":
            swaps.append((x, y))
    return fixed, swaps


def accept(original: str, fixed: str, vocab: Optional[list[str]] = None) -> str:
    """Return `fixed` only if it changes nothing but punctuation, case and
    near-miss vocabulary spellings, and leaves every number intact."""
    return review_edit(original, fixed, vocab)[0]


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
    """Clean segment texts in place. Returns (changed, rejected) counts.

    Accepted edits are copied onto the segment's timed words too (same word
    count is guaranteed by review_edit()), the original stays in raw_text,
    and any vocabulary swaps are recorded in seg.vocab_swaps.
    """
    changed = rejected = 0
    for i in range(0, len(segments), batch):
        group = segments[i:i + batch]
        lines = [s.text for s in group]
        reply = llm.chat(SYSTEM, build_prompt(lines, vocab))
        fixed = parse_reply(reply, len(lines))
        for j, seg in enumerate(group):
            if j not in fixed or fixed[j].strip() == seg.text:
                continue
            new, swaps = review_edit(seg.text, fixed[j], vocab)
            if new == seg.text:
                rejected += 1
                continue
            if seg.raw_text is None:
                seg.raw_text = seg.text
            tokens = new.split()
            swapped = {i for i, (x, y) in enumerate(zip(seg.text.split(), tokens))
                       if (x, y) in set(swaps)}
            if seg.words and len(seg.words) == len(tokens):
                for i, (w, t) in enumerate(zip(seg.words, tokens)):
                    w.text = t
                    if i in swapped:  # a glossary term replaced the word
                        w.confidence = w.confidence_source = None
            seg.text = new
            seg.vocab_swaps.extend(f"{a} -> {b}" for a, b in swaps)
            changed += 1
    return changed, rejected
