"""Stage 3 - chunking.

Models are trained on clips of up to ~30 s, so long recordings must be cut.
Cutting at random points splits words in half; cutting at the silences that
VAD found never does. So we greedily pack neighbouring speech regions into
chunks of at most `max_len` seconds.

Because every cut lands in a pause, chunks never overlap and stitching is
just "shift each chunk's word times by the chunk's start time".
"""
from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE
from .types import Chunk


def plan_chunks(
    speech: list[tuple[float, float]],
    max_len: float = 25.0,
    max_gap: float = 2.0,
) -> list[tuple[float, float]]:
    """Merge speech regions into chunk boundaries.

    A new chunk starts when adding the next region would make the chunk
    longer than `max_len`, or when the silence before it is longer than
    `max_gap` (long silences are dropped entirely, never transcribed).
    A single region longer than max_len is hard-split as a last resort.
    """
    if not (max_len > 0 and max_len != float("inf")):
        raise ValueError(f"max_len must be a positive number of seconds, got {max_len}")
    chunks: list[list[float]] = []
    for start, end in sorted(speech):
        # Last resort: split an over-long region into equal pieces.
        while end - start > max_len:
            chunks.append([start, start + max_len])
            start += max_len
        if chunks:
            cur = chunks[-1]
            gap = start - cur[1]
            if gap <= max_gap and end - cur[0] <= max_len:
                cur[1] = max(cur[1], end)
                continue
        chunks.append([start, end])
    return [(a, b) for a, b in chunks]  # keep full precision until export


def cut(audio: np.ndarray, bounds: list[tuple[float, float]]) -> list[Chunk]:
    out = []
    for start, end in bounds:
        a = int(start * SAMPLE_RATE)
        b = min(int(end * SAMPLE_RATE), len(audio))
        if b - a < SAMPLE_RATE * 0.1:  # skip slivers under 100 ms
            continue
        out.append(Chunk(start=start, end=end, audio=audio[a:b]))
    return out
