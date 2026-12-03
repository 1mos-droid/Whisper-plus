"""Speaker diarization - "who spoke when" - and merging it with the words.

pyannote turns short windows of audio into speaker embeddings (vectors that
describe a voice), then clusters similar vectors together. Each cluster is a
speaker. It runs on the full normalised audio, independently of the ASR.

The pyannote models are free but gated: create a Hugging Face account,
accept the terms on the model page, and pass a read token (HF_TOKEN).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .audio import SAMPLE_RATE
from .types import SpeakerTurn, Word

PIPELINES = ["pyannote/speaker-diarization-community-1",  # pyannote.audio 4.x
             "pyannote/speaker-diarization-3.1"]          # pyannote.audio 3.x


def _load_pipeline(token: Optional[str]):
    from pyannote.audio import Pipeline

    last_err = None
    for name in PIPELINES:
        for kw in ("token", "use_auth_token"):  # the keyword changed in v4
            try:
                pipe = Pipeline.from_pretrained(name, **{kw: token})
                if pipe is not None:
                    return pipe
            except TypeError as e:  # wrong keyword for this version
                last_err = e
            except Exception as e:  # model not accepted / not found
                last_err = e
                break
    raise RuntimeError(
        "Could not load a pyannote pipeline. Accept the model terms on Hugging Face "
        f"and set HF_TOKEN. Last error: {last_err}")


def diarize(audio: np.ndarray, token: Optional[str] = None,
            num_speakers: Optional[int] = None,
            min_speakers: Optional[int] = None,
            max_speakers: Optional[int] = None) -> list[SpeakerTurn]:
    import torch

    pipe = _load_pipeline(token)
    if torch.cuda.is_available():
        pipe.to(torch.device("cuda"))
    kwargs = {k: v for k, v in dict(num_speakers=num_speakers, min_speakers=min_speakers,
                                     max_speakers=max_speakers).items() if v}
    waveform = torch.from_numpy(audio).unsqueeze(0)  # shape (channels, samples)
    out = pipe({"waveform": waveform, "sample_rate": SAMPLE_RATE}, **kwargs)
    annotation = getattr(out, "speaker_diarization", out)  # v4 wraps the result
    turns = [SpeakerTurn(float(seg.start), float(seg.end), str(label))
             for seg, _, label in annotation.itertracks(yield_label=True)]
    return rename_speakers(turns)


def rename_speakers(turns: list[SpeakerTurn]) -> list[SpeakerTurn]:
    """SPEAKER_03 -> 'Speaker 1' etc., numbered by who talks first."""
    mapping: dict[str, str] = {}
    for t in sorted(turns, key=lambda t: t.start):
        if t.speaker not in mapping:
            mapping[t.speaker] = f"Speaker {len(mapping) + 1}"
    return [SpeakerTurn(t.start, t.end, mapping[t.speaker]) for t in turns]


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def speaker_for(start: float, end: float, turns: list[SpeakerTurn]) -> Optional[str]:
    """Pick the speaker whose turns overlap [start, end] the most.

    If nothing overlaps (a word in a gap between turns), fall back to the
    nearest turn in time.
    """
    if not turns:
        return None
    totals: dict[str, float] = {}
    for t in turns:
        o = overlap(start, end, t.start, t.end)
        if o > 0:
            totals[t.speaker] = totals.get(t.speaker, 0.0) + o
    if totals:
        return max(totals, key=totals.get)
    mid = (start + end) / 2
    nearest = min(turns, key=lambda t: min(abs(mid - t.start), abs(mid - t.end)))
    return nearest.speaker


def assign_speakers(words: list[Word], turns: list[SpeakerTurn]) -> None:
    """Stage 6 - label every word with a speaker, in place."""
    for w in words:
        w.speaker = speaker_for(w.start, w.end, turns)
