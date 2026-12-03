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


def _get_model():
    global _model
    if _model is None:
        from silero_vad import load_silero_vad
        _model = load_silero_vad()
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
