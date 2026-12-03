"""Speaker diarization - "who spoke when" - and merging it with the words.

pyannote turns short windows of audio into speaker embeddings (vectors that
describe a voice), then clusters similar vectors together. Each cluster is a
speaker. It runs on the full normalised audio, independently of the ASR.

Two engines:
  * onnx (default): sherpa-onnx with pyannote's segmentation model and TitaNet
    embeddings. Downloads from GitHub, needs no account, runs on CPU.
  * pyannote: the full pyannote.audio pipeline. The models are free but gated:
    create a Hugging Face account, accept the terms on the model page and pass
    a read token (HF_TOKEN).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .audio import SAMPLE_RATE
from .types import SpeakerTurn, Word

PIPELINES = ["pyannote/speaker-diarization-community-1",  # pyannote.audio 4.x
             "pyannote/speaker-diarization-3.1"]          # pyannote.audio 3.x


def _load_pipeline(token: Optional[str]):
    try:
        from pyannote.audio import Pipeline
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "The pyannote engine needs: pip install \"whisper-plus[pyannote] @ "
            "git+https://github.com/1mos-droid/Whisper-plus\" (or use --diarize-engine onnx)") from e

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


def diarize(audio: np.ndarray, engine: str = "onnx", token: Optional[str] = None,
            num_speakers: Optional[int] = None,
            min_speakers: Optional[int] = None,
            max_speakers: Optional[int] = None,
            threshold: float = 0.5) -> list[SpeakerTurn]:
    """engine='onnx'     : no account or token; CPU; good for 2-4 clear speakers.
       engine='pyannote' : pyannote's full pipeline; usually more accurate on hard
                           audio (many speakers, crosstalk); needs HF_TOKEN.
    """
    if engine == "onnx":
        return diarize_onnx(audio, num_speakers=num_speakers, threshold=threshold)
    return diarize_pyannote(audio, token, num_speakers, min_speakers, max_speakers)


def diarize_onnx(audio: np.ndarray, num_speakers: Optional[int] = None,
                 threshold: float = 0.5) -> list[SpeakerTurn]:
    """pyannote's segmentation model + NVIDIA TitaNet voice embeddings, in ONNX.

    1. segmentation finds short stretches where one voice is active
    2. TitaNet turns each stretch into a voice "fingerprint" vector
    3. clustering groups similar fingerprints; each group is a speaker
       (threshold: lower = more speakers; or fix num_speakers if you know it)
    """
    import sherpa_onnx

    from .downloads import fetch

    seg = fetch("pyannote-seg-3.0") / "model.onnx"
    emb = fetch("titanet-small")
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg))),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(emb)),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_speakers or -1, threshold=threshold),
        min_duration_on=0.3, min_duration_off=0.5)
    if not cfg.validate():
        raise RuntimeError("Invalid ONNX diarization config (model files missing?)")
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    result = sd.process(audio).sort_by_start_time()
    turns = [SpeakerTurn(float(r.start), float(r.end), str(r.speaker)) for r in result]
    return rename_speakers(turns)


def diarize_pyannote(audio: np.ndarray, token: Optional[str] = None,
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
    # pyannote 4 returns several views; the "exclusive" one has no overlapping
    # turns, which is what you want when assigning each word to one speaker.
    annotation = (getattr(out, "exclusive_speaker_diarization", None)
                  or getattr(out, "speaker_diarization", out))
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
