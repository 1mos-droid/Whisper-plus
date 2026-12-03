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


def stitch(chunks: list[Chunk], results: list[ChunkResult],
           min_coverage: float = 0.6) -> tuple[list[Word], list[Segment]]:
    """Put every chunk's result on one timeline. Never drops a chunk.

    Returns (timed_words, coarse_segments):
      * a chunk whose words have timestamps contributes its words, shifted by
        the chunk start and clamped inside the chunk;
      * a chunk with text but no usable word timings (or timings that cover
        less than `min_coverage` of its text) becomes ONE coarse segment
        spanning the chunk, marked approx=True, so its text is kept.
    """
    if len(results) != len(chunks):
        raise ValueError(f"ASR backend returned {len(results)} results for "
                         f"{len(chunks)} chunks; refusing to guess which audio is missing")
    words: list[Word] = []
    coarse: list[Segment] = []
    for c, r in zip(chunks, results):
        text = (r.text or "").strip()
        if not text:
            continue
        shifted = []
        for w in r.words:
            if not w.text or not w.text.strip():
                continue
            start = min(max(c.start + w.start, c.start), c.end)
            end = min(max(c.start + w.end, start), c.end)
            shifted.append(Word(start=round(start, 3), end=round(end, 3), text=w.text.strip()))
        shifted.sort(key=lambda w: w.start)
        n_text = len(text.split())
        if shifted and n_text > 1 and len(shifted) >= min_coverage * n_text:
            restore_punctuation(text, shifted)
            words.extend(shifted)
        elif shifted and n_text <= 1:  # e.g. Chinese/Japanese: no spaces to count
            words.extend(shifted)
        else:
            coarse.append(Segment(start=c.start, end=c.end, text=text, approx=True))
    return words, coarse


def build_segments(words: list[Word], coarse: list[Segment]) -> list[Segment]:
    """Group timed words into sentences and merge in the coarse segments, in time order."""
    segments = group_words(words) + list(coarse)
    segments.sort(key=lambda s: (s.start, s.end))
    return segments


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


_NO_SPACE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0e00-\u0e7f]")


def join_words(words: list[Word]) -> str:
    """Join tokens with spaces, but no space before punctuation, and none
    between Chinese/Japanese/Thai characters (those languages don't use spaces)."""
    out = ""
    for w in words:
        t = w.text.strip()
        if not t:
            continue
        if (out and t[0] not in ",.?!;:%)'" and not out.endswith(("(", "'"))
                and not (_NO_SPACE.match(t[0]) and _NO_SPACE.match(out[-1]))):
            out += " "
        out += t
    return out
