"""The whole pipeline, wired together. Each numbered step is one stage.

    1 normalise -> 2 VAD -> 3 chunk -> 4 ASR -> 5 stitch/segment
      -> (diarize, in parallel on the full audio) -> 6 merge speakers
      -> 7 LLM cleanup -> 8 outputs
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import audio as audio_mod
from .chunking import cut, plan_chunks
from .diarize import assign_speakers, diarize, speaker_for
from .segment import group_words, stitch
from .types import Transcript


@dataclass
class Config:
    model: str = "parakeet-onnx"
    device: str = "auto"
    language: Optional[str] = "en"
    batch_size: int = 8
    # VAD / chunking
    vad_threshold: float = 0.5
    max_chunk_s: float = 25.0
    # diarization
    diarize: bool = False
    diarize_engine: str = "onnx"          # "onnx" (no token) or "pyannote"
    diarize_threshold: float = 0.5
    hf_token: Optional[str] = None
    num_speakers: Optional[int] = None
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    # cleanup
    cleanup: bool = False
    cleanup_backend: str = "transformers"
    cleanup_model: Optional[str] = None
    vocab: list[str] = field(default_factory=list)
    work_dir: str = ".whisperplus_cache"


class Transcriber:
    """Loads the models once, then transcribes as many files as you like."""

    def __init__(self, cfg: Config):
        from .asr import load_backend

        self.cfg = cfg
        extra = {"batch_size": cfg.batch_size}
        self.backend = load_backend(cfg.model, device=cfg.device, **extra)
        self.llm = None
        if cfg.cleanup:
            from .cleanup import load_llm
            self.llm = load_llm(cfg.cleanup_backend, cfg.cleanup_model)

    def transcribe(self, path: str | Path, log=print) -> Transcript:
        cfg, t = self.cfg, {}
        clock = time.perf_counter

        s = clock()
        wav = audio_mod.normalise(path, cfg.work_dir)          # 1
        audio = audio_mod.load(wav)
        duration = len(audio) / audio_mod.SAMPLE_RATE
        t["normalise"] = clock() - s
        log(f"[1/8] normalised {Path(path).name}: {duration / 60:.1f} min")

        s = clock()
        from .vad import detect_speech
        speech = detect_speech(audio, threshold=cfg.vad_threshold,
                               max_speech_s=cfg.max_chunk_s)    # 2
        t["vad"] = clock() - s
        speech_s = sum(b - a for a, b in speech)
        log(f"[2/8] VAD found {speech_s / 60:.1f} min of speech in {len(speech)} regions")

        chunks = cut(audio, plan_chunks(speech, max_len=cfg.max_chunk_s))  # 3
        log(f"[3/8] {len(chunks)} chunks")

        s = clock()
        results = self.backend.transcribe(                     # 4
            chunks, language=cfg.language,
            prompt=", ".join(cfg.vocab) if cfg.vocab else None)
        t["asr"] = clock() - s
        log(f"[4/8] ASR ({cfg.model}) took {t['asr']:.1f}s")

        words, fallback = stitch(chunks, results)              # 5
        has_words = len(words) > 0

        turns = []
        if cfg.diarize:
            s = clock()
            turns = diarize(audio, engine=cfg.diarize_engine, token=cfg.hf_token,
                            num_speakers=cfg.num_speakers, min_speakers=cfg.min_speakers,
                            max_speakers=cfg.max_speakers, threshold=cfg.diarize_threshold)
            t["diarize"] = clock() - s
            n = len({x.speaker for x in turns})
            log(f"[*] diarization found {n} speakers in {t['diarize']:.1f}s")

        if has_words:                                          # 6
            if turns:
                assign_speakers(words, turns)
            segments = group_words(words)
        else:
            segments = fallback
            for seg in segments:
                seg.speaker = speaker_for(seg.start, seg.end, turns) if turns else None
        log(f"[5-6/8] {len(segments)} segments"
            + ("" if has_words else " (model gave no word times: one per chunk)"))

        if self.llm is not None:                               # 7
            from .cleanup import clean_segments
            s = clock()
            changed, rejected = clean_segments(segments, self.llm, cfg.vocab)
            t["cleanup"] = clock() - s
            log(f"[7/8] cleanup changed {changed} segments, rejected {rejected} risky edits")

        t["total"] = sum(t.values())
        t["rtfx"] = round(duration / t["total"], 1) if t["total"] else None
        return Transcript(source=str(path), model=cfg.model, duration=round(duration, 2),
                          segments=segments, words=words, timings=t)
