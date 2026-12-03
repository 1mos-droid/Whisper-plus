"""Stage 5 - stitch chunk results into one timeline and group words into segments.

A "segment" is the unit people read: about one sentence, one speaker.
We start a new segment when:
  * the speaker changes,
  * there is a pause longer than `max_pause` seconds,
  * the previous word ended a sentence (. ? !) and the segment is not tiny,
  * or the segment is already longer than `max_len` seconds.
"""
from __future__ import annotations

import re

from .types import Chunk, ChunkResult, Segment, Word

SENTENCE_END = (".", "?", "!")


def stitch(chunks: list[Chunk], results: list[ChunkResult]) -> tuple[list[Word], list[Segment]]:
    """Shift each chunk's word times by the chunk start.

    Returns (all_words, chunk_segments). chunk_segments is the fallback used
    when a backend gave no word timestamps: one segment per chunk.
    """
    words: list[Word] = []
    fallback: list[Segment] = []
    for c, r in zip(chunks, results):
        if not r.text:
            continue
        shifted = [Word(start=round(c.start + w.start, 3),
                        end=round(c.start + w.end, 3), text=w.text)
                   for w in r.words if w.text]
        restore_punctuation(r.text, shifted)
        words.extend(shifted)
        fallback.append(Segment(start=c.start, end=c.end, text=r.text, words=shifted))
    return words, fallback


def _bare(s: str) -> str:
    return re.sub(r"[^\w']", "", s.lower())


def restore_punctuation(text: str, words: list[Word], lookahead: int = 6) -> None:
    """Copy punctuation and capitals from the chunk text onto its words, in place.

    Some aligners (Qwen3-ForcedAligner) return bare words like "lord", while
    the text says "Lord,". Segments are built from words, so without this the
    transcript would lose its punctuation and sentence breaks. We walk both
    sequences together and, where the bare forms match, take the text's token.
    """
    tokens = text.split()
    if len(tokens) < 2 or not words:  # no spaces (e.g. Chinese): leave as is
        return
    j = 0
    for w in words:
        target = _bare(w.text)
        if not target:
            continue
        for k in range(j, min(j + lookahead, len(tokens))):
            if _bare(tokens[k]) == target:
                w.text = tokens[k]
                j = k + 1
                break


def group_words(words: list[Word], max_pause: float = 1.0, max_len: float = 15.0,
                min_len: float = 1.5) -> list[Segment]:
    segments: list[Segment] = []
    cur: list[Word] = []

    def flush():
        if cur:
            segments.append(Segment(
                start=cur[0].start, end=cur[-1].end,
                text=join_words(cur), speaker=cur[0].speaker, words=list(cur)))
            cur.clear()

    for w in words:
        if cur:
            prev = cur[-1]
            length = prev.end - cur[0].start
            if (w.speaker != prev.speaker
                    or w.start - prev.end > max_pause
                    or (prev.text.endswith(SENTENCE_END) and length >= min_len)
                    or length >= max_len):
                flush()
        cur.append(w)
    flush()
    return segments


def join_words(words: list[Word]) -> str:
    """Join tokens with spaces, but don't put a space before punctuation."""
    out = ""
    for w in words:
        t = w.text.strip()
        if not t:
            continue
        if out and not t[0] in ",.?!;:%)'" and not out.endswith(("(", "'")):
            out += " "
        out += t
    return out
