"""Stage 5 - stitch chunk results into one timeline and group words into segments.

A "segment" is the unit people read: about one sentence, one speaker.
We start a new segment when:
  * the speaker changes,
  * there is a pause longer than `max_pause` seconds,
  * the previous word ended a sentence (. ? !) and the segment is not tiny,
  * or the segment is already longer than `max_len` seconds.
"""
from __future__ import annotations

import difflib
import re

from .types import Chunk, ChunkResult, Segment, Word

SENTENCE_END = (".", "?", "!")


def stitch(chunks: list[Chunk], results: list[ChunkResult],
           min_coverage: float = 0.6) -> tuple[list[Word], list[Segment]]:
    """Put every chunk's result on one timeline. Never drops a chunk or a word.

    The recognised TEXT is the source of truth; word timestamps only place it
    in time. For each chunk:
      * text and timed words are lined up; every word of the text is kept.
        Words that have a timestamp use it; words without one get a time
        spread between their neighbours and are marked approx=True;
      * if fewer than `min_coverage` of the words have timestamps, the chunk
        becomes ONE coarse segment spanning the chunk, marked approx=True.
    Returns (words, coarse_segments).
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
        timed = []
        for w in r.words:
            if not w.text or not w.text.strip():
                continue
            start = min(max(c.start + w.start, c.start), c.end)
            end = min(max(c.start + w.end, start), c.end)
            timed.append(Word(start=start, end=end, text=w.text.strip(),
                              confidence=w.confidence, confidence_source=w.confidence_source))
        timed.sort(key=lambda w: w.start)
        aligned, n_timed = align_words_to_text(text, timed, c.start, c.end)
        if aligned is not None and n_timed >= min_coverage * len(aligned):
            words.extend(aligned)
        else:
            coarse.append(Segment(start=c.start, end=c.end, text=text, approx=True))
    return words, coarse


def align_words_to_text(text: str, timed: list[Word], lo: float, hi: float):
    """Rebuild the chunk's words from its TEXT, borrowing timestamps.

    Returns (words, number_with_real_timestamps), or (None, 0) when the text
    can't be split into words (Chinese/Japanese) and the timed words don't
    spell it exactly.
    """
    tokens = text.split()
    if len(tokens) <= 1 and len(text) > 1 and _NO_SPACE.search(text):
        # No spaces to split on: accept the timed words only if they spell the text.
        if timed and _bare("".join(w.text for w in timed)) == _bare(text):
            return [Word(w.start, w.end, w.text, confidence=w.confidence,
                         confidence_source=w.confidence_source) for w in timed], len(timed)
        return None, 0
    a = [_bare(t) for t in tokens]
    b = [_bare(w.text) for w in timed]
    times: list = [None] * len(tokens)
    source: list = [None] * len(tokens)  # the timed word each text word matched
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                times[i1 + k] = (timed[j1 + k].start, timed[j1 + k].end)
                source[i1 + k] = timed[j1 + k]
    out, k = [], 0
    while k < len(tokens):
        if times[k] is not None:
            s0, e0 = times[k]
            m = source[k]  # same word, so its confidence carries over
            out.append(Word(s0, e0, tokens[k], confidence=m.confidence,
                            confidence_source=m.confidence_source))
            k += 1
            continue
        # a run of words with no timestamp: share out the gap they sit in
        j = k
        while j < len(tokens) and times[j] is None:
            j += 1
        gap_lo = out[-1].end if out else lo
        gap_hi = times[j][0] if j < len(tokens) else hi
        gap_hi = max(gap_hi, gap_lo)
        step = (gap_hi - gap_lo) / (j - k)
        for n in range(j - k):
            out.append(Word(gap_lo + n * step, gap_lo + (n + 1) * step, tokens[k + n], approx=True))
        k = j
    for w in out:
        w.start, w.end = round(w.start, 3), round(max(w.end, w.start), 3)
    return out, sum(1 for t in times if t is not None)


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
                text=join_words(cur), speaker=cur[0].speaker, words=list(cur),
                approx=any(w.approx for w in cur)))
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
