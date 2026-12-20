"""Stage 2 - voice activity detection (VAD).

Silero VAD looks at the audio in ~32 ms frames and outputs, for each frame,
the probability that someone is speaking. Frames above `threshold` count as
speech; short gaps are bridged and a little padding is kept on each side so
we never clip the first or last syllable.

Why this matters: Whisper-style models "hallucinate" (invent sentences)
when fed long silence, music or applause. If the model never sees those
parts, it cannot invent text for them.
"""
from __future__ import annotations

import numpy as np

from .audio import SAMPLE_RATE

_model = None


def load_model():
    """A new Silero VAD model.

    The ONNX copy (run by onnxruntime) is used when possible: PyTorch 2.16
    removed torch.jit.load, which the TorchScript copy needs, so a fresh
    install would otherwise fail at this stage. Both give the same answers.
    """
    from silero_vad import load_silero_vad
    try:
        import onnxruntime  # noqa: F401
        return load_silero_vad(onnx=True)
    except ImportError:
        return load_silero_vad()


def _get_model():
    global _model
    if _model is None:
        _model = load_model()
    return _model


def detect_speech(
    audio: np.ndarray,
    threshold: float = 0.5,
    min_silence_ms: int = 400,
    speech_pad_ms: int = 200,
    max_speech_s: float = 25.0,
) -> list[tuple[float, float]]:
    """Return a list of (start_s, end_s) speech regions.

    max_speech_s: Silero splits any region longer than this at the quietest
    point inside it, which keeps every region short enough for one ASR pass.
    """
    import torch
    from silero_vad import get_speech_timestamps

    stamps = get_speech_timestamps(
        torch.from_numpy(audio),
        _get_model(),
        sampling_rate=SAMPLE_RATE,
        threshold=threshold,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
        max_speech_duration_s=max_speech_s,
        return_seconds=False,  # sample indices: exact, no rounding to 0.1 s
    )
    return [(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in stamps]


def subtract(regions: list[tuple[float, float]], kept: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The parts of `regions` not covered by any `kept` interval."""
    kept = sorted(kept)
    out = []
    for a, b in sorted(regions):
        cur = a
        for k0, k1 in kept:
            if k1 <= cur or k0 >= b:
                continue
            if k0 > cur:
                out.append((cur, k0))
            cur = max(cur, k1)
            if cur >= b:
                break
        if cur < b:
            out.append((cur, b))
    return out


def find_skipped(audio: np.ndarray, kept: list[tuple[float, float]],
                 threshold: float = 0.25, min_len: float = 1.0) -> list[dict]:
    """Audio that was left out of the model's input but may contain speech.

    The normal VAD pass decides what the model hears. This second pass is
    deliberately lenient (lower threshold, shorter pauses) and only looks at
    what was left out: any omitted stretch of at least `min_len` seconds in
    which it hears possible speech is reported, so a reviewer can listen to
    it. Plain silence is not reported. Nothing here changes the transcript.
    """
    lenient = detect_speech(audio, threshold=threshold, min_silence_ms=200,
                            speech_pad_ms=100, max_speech_s=float("inf"))
    gaps = [(a, b) for a, b in subtract(lenient, kept) if b - a >= min_len]
    return [{"start": round(a, 3), "end": round(b, 3), "seconds": round(b - a, 2)} for a, b in gaps]
