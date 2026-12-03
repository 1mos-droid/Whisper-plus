"""Custom vocabulary: names, places and terms the model doesn't know.

Two steps use the vocabulary file:
  1. While decoding, each backend is biased towards the terms in its own way
     (Parakeet ONNX: hotwords; Qwen3-ASR: context; Whisper: initial prompt).
  2. Afterwards, fix_case() restores your exact spelling and capitals:
     the model may write "Chemsa" or "legon"; the file says "CHEMSA", "Legon".

fix_case only changes capitalisation of words that already match a term
letter for letter, so it can never introduce a wrong word.
"""
from __future__ import annotations

import re
from pathlib import Path

from .types import Segment, Word


def load(path: str | Path | None) -> list[str]:
    """One term per line; blank lines and # comments are ignored."""
    if not path:
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.lstrip().startswith("#")]


def _pattern(term: str) -> re.Pattern:
    # Match the whole term, any case, not inside a longer word.
    words = [re.escape(w) for w in term.split()]
    return re.compile(r"(?<![\w'])" + r"\s+".join(words) + r"(?![\w'])", re.IGNORECASE)


def fix_text(text: str, vocab: list[str]) -> str:
    for term in sorted(vocab, key=len, reverse=True):  # longest terms first
        text = _pattern(term).sub(term, text)
    return text


def fix_words(words: list[Word], vocab: list[str]) -> None:
    singles = {t.lower(): t for t in vocab if " " not in t.strip()}
    for w in words:
        m = re.match(r"^(\W*)([\w'-]+)(\W*)$", w.text)
        if m and m.group(2).lower() in singles:
            w.text = m.group(1) + singles[m.group(2).lower()] + m.group(3)


def fix_case(segments: list[Segment], words: list[Word], vocab: list[str]) -> int:
    """Apply the vocabulary's spelling to words and segment texts. Returns edits made."""
    if not vocab:
        return 0
    fix_words(words, vocab)
    changed = 0
    for seg in segments:
        new = fix_text(seg.text, vocab)
        if new != seg.text:
            changed += 1
            if seg.raw_text is None:
                seg.raw_text = seg.text  # keep what the model actually wrote
            seg.text = new
    return changed
