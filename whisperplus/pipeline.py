"""The whole pipeline, wired together. Each numbered step is one stage.

    1 normalise -> 2 VAD -> 3 chunk -> 4 ASR -> 5 stitch/segment
      -> (diarize, in parallel on the full audio) -> 6 merge speakers
      -> vocabulary casing -> 7 LLM cleanup -> 8 outputs

Reliability rules (each one exists because a test caught the opposite):
  * every chunk's text survives stitching, timed or not (segment.stitch)
  * each file is processed in its own private temp folder, deleted after
  * no speech found -> no model call, status "no_speech"
  * audio sent but every chunk came back empty -> status "no_text_returned"
  * diarization and cleanup are optional extras: if they fail, the plain
    transcript is still returned, with status "partial" and a warning
"""
from __future__ import annotations

import bisect

import math
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import audio as audio_mod
from .chunking import cut, plan_chunks
from .diarize import UNKNOWN, TurnIndex, assign_speakers, diarize
from .segment import build_segments, stitch
from .types import Transcript


# Progress stages, in order, with where each starts on a 0..1 bar for the
# whole file. Recognition gets most of the bar: it's most of the time.
STAGES = ("normalise", "vad", "chunk", "asr", "speakers", "segment", "cleanup", "outputs")
STAGE_START = {"normalise": 0.0, "vad": 0.04, "chunk": 0.12, "asr": 0.14, "speakers": 0.86,
               "segment": 0.92, "cleanup": 0.95, "outputs": 0.97}


@dataclass
class Config:
    model: str = "parakeet-onnx"
    device: str = "auto"
    language: Optional[str] = "en"
    batch_size: int = 8
    # VAD / chunking
    vad_threshold: float = 0.5
    max_chunk_s: float = 25.0
    # report omitted stretches where a lenient detector (this threshold) hears
    # possible speech, if at least skip_min_s long; 0 turns the check off.
    # None = half the VAD threshold (0.25 at the default 0.5), so the check is
    # always more lenient than the main pass whatever --vad-threshold is.
    skip_check_threshold: Optional[float] = None
    skip_min_s: float = 1.0
    # diarization
    diarize: bool = False
    diarize_engine: str = "onnx"          # "onnx" (no token) or "pyannote"
    diarize_threshold: float = 0.5
    hf_token: Optional[str] = None
    num_speakers: Optional[int] = None
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None
    # vocabulary and cleanup
    vocab: list[str] = field(default_factory=list)
    vocab_boost: float = 3.0              # hotword bonus (parakeet-onnx); 0 = off
    cleanup: bool = False
    cleanup_backend: str = "transformers"
    cleanup_model: Optional[str] = None
    # where per-file temp folders go (None = the system temp dir)
    work_dir: Optional[str] = None
    keep_temp: bool = False

    def validate(self) -> list[str]:
        """Problems that would make a run fail or silently misbehave."""
        errs = []
        if not (isinstance(self.max_chunk_s, (int, float)) and math.isfinite(self.max_chunk_s)
                and 1 <= self.max_chunk_s <= 30):
            errs.append(f"max chunk must be between 1 and 30 seconds (got {self.max_chunk_s})")
        if not 0 < self.vad_threshold < 1:
            errs.append(f"VAD threshold must be between 0 and 1 (got {self.vad_threshold})")
        sc = self.skip_check_threshold
        if sc is not None:  # an explicit value must make sense with the VAD threshold
            if not 0 <= sc < 1:
                errs.append(f"skip-check threshold must be 0 (off) or below 1 (got {sc})")
            elif 0 < sc and sc >= self.vad_threshold:
                errs.append(f"skip-check threshold ({sc}) must be lower than the VAD threshold "
                            f"({self.vad_threshold}), or 0 to turn it off; leave it unset to use half "
                            "the VAD threshold")
        if self.batch_size < 1:
            errs.append("batch size must be at least 1")
        for name in ("num_speakers", "min_speakers", "max_speakers"):
            v = getattr(self, name)
            if v is not None and v < 1:
                errs.append(f"{name.replace('_', ' ')} must be at least 1 (got {v})")
        lo, hi, n = self.min_speakers, self.max_speakers, self.num_speakers
        if lo and hi and lo > hi:
            errs.append(f"min speakers ({lo}) is more than max speakers ({hi})")
        if n and ((lo and n < lo) or (hi and n > hi)):
            errs.append(f"num speakers ({n}) is outside min/max ({lo}-{hi})")
        if self.diarize_engine not in ("onnx", "pyannote"):
            errs.append(f"unknown diarize engine '{self.diarize_engine}'")
        if self.vocab_boost < 0:
            errs.append("vocab boost can't be negative")
        return errs

    @property
    def effective_skip_threshold(self) -> float:
        if self.skip_check_threshold is None:
            return round(self.vad_threshold / 2, 3)
        return self.skip_check_threshold

    def notes(self) -> list[str]:
        """Settings that are accepted but have no effect, so users aren't misled."""
        out = []
        if self.model.endswith("-onnx") and self.device == "cuda":
            out.append("ONNX models run on CPU here; --device cuda has no effect on them")
        if self.diarize and self.diarize_engine == "onnx" and (self.min_speakers or self.max_speakers):
            out.append("the onnx diarizer ignores --min/--max-speakers; use --num-speakers "
                       "or --diarize-threshold")
        if self.vocab and not self.model.startswith(("parakeet-onnx", "parakeet-v3-onnx",
                                                     "qwen", "whisper")):
            out.append(f"{self.model} isn't biased towards your vocabulary while decoding; "
                       "only the spelling/case fix applies")
        return out


def transcript_status(chunks, segments, warnings) -> str:
    """'no_text_returned' when audio WAS sent to the model and every chunk came
    back empty: not silence (that's 'no_speech', decided before the model)
    and not a failure. 'partial' when an optional stage failed. Else 'ok'."""
    if chunks and not segments:
        return "no_text_returned"
    if any(w.startswith(("diarization failed", "cleanup failed")) for w in warnings):
        return "partial"
    return "ok"


def find_empty_chunks(chunks, results) -> list[dict]:
    """Chunks sent to the model that came back with no text ("audio processed,
    no text returned"). Doesn't claim they held speech."""
    return [{"start": round(c.start, 3), "end": round(c.end, 3), "seconds": round(c.end - c.start, 2)}
            for c, r in zip(chunks, results) if not (r.text or "").strip()]


def find_passed_over(speech, words, coarse, min_len: float = 0.6, slack: float = 0.3) -> list[tuple[float, float]]:
    """Speech regions the model returned no words for.

    A model reading a long chunk can skip a short sentence inside it
    (Parakeet does this with an unusual voice between two others), while the
    same audio on its own reads fine. A region counts as passed over when it
    is at least `min_len` long, no word's middle falls within `slack` of it,
    and no coarse (untimed) segment covers it."""
    mids = sorted((w.start + w.end) / 2 for w in words)
    out = []
    for a, b in speech:
        if b - a < min_len:
            continue
        i = bisect.bisect_left(mids, a - slack)
        if i < len(mids) and mids[i] <= b + slack:
            continue
        if any(c.start < b and c.end > a for c in coarse):
            continue
        out.append((a, b))
    return out


class Transcriber:
    """Loads the models once, then transcribes as many files as you like."""

    def __init__(self, cfg: Config):
        problems = cfg.validate()
        if problems:
            raise ValueError("Invalid settings:\n  - " + "\n  - ".join(problems))
        from .asr import load_backend

        self.cfg = cfg
        extra = {"batch_size": cfg.batch_size}
        if cfg.vocab and cfg.vocab_boost > 0:
            extra.update(vocab=cfg.vocab, vocab_boost=cfg.vocab_boost)
        self.backend = load_backend(cfg.model, device=cfg.device, **extra)
        from .vad import _get_model
        _get_model()  # load VAD now, so per-file timings measure real work
        self.llm = None
        if cfg.cleanup:
            from .cleanup import load_llm
            self.llm = load_llm(cfg.cleanup_backend, cfg.cleanup_model)

    def transcribe(self, path: str | Path, log=print, progress=None) -> Transcript:
        """Transcribe one file.

        progress, if given, is called as progress(stage, fraction, detail) with
        stage one of STAGES and fraction 0..1 for the whole file. It only
        reports; it never changes what the model hears (see _asr_in_groups).
        """
        if self.cfg.work_dir:
            Path(self.cfg.work_dir).mkdir(parents=True, exist_ok=True)
        job_dir = Path(tempfile.mkdtemp(prefix="wp_job_", dir=self.cfg.work_dir))
        try:
            return self._transcribe(Path(path), job_dir, log, progress)
        finally:
            if not self.cfg.keep_temp:
                shutil.rmtree(job_dir, ignore_errors=True)

    def _asr_in_groups(self, chunks, report):
        """Run the backend over the chunks, reporting progress between groups.

        Each group is a whole multiple of the backend's own batch size (its
        batch_size attribute, else the configured one), and every backend
        batches its input in order, so every chunk keeps the same batch
        partner it would have had in one call (the empty-chunk fixture shows
        partners can change the result). Without a reporter: one call.
        """
        cfg = self.cfg
        prompt = ", ".join(cfg.vocab) if cfg.vocab else None
        if report is None:
            return self.backend.transcribe(chunks, language=cfg.language, prompt=prompt)
        unit = max(int(getattr(self.backend, "batch_size", None) or cfg.batch_size), 1)
        group = unit * max(1, 4 // unit)  # about 4 chunks (2 min of audio) per report
        results = []
        for i in range(0, len(chunks), group):
            results += self.backend.transcribe(chunks[i:i + group], language=cfg.language, prompt=prompt)
            report(min(len(results), len(chunks)), len(chunks))
        return results

    def _transcribe(self, path: Path, job_dir: Path, log, progress=None) -> Transcript:
        cfg, t, warnings = self.cfg, {}, []
        clock = time.perf_counter

        def stage(name, frac, detail=""):
            if progress is not None:
                progress(name, round(min(max(frac, 0.0), 1.0), 4), detail)

        stage("normalise", 0.0, f"Converting {path.name}")

        s = clock()
        wav = audio_mod.normalise(path, job_dir)               # 1
        audio = audio_mod.load(wav)
        duration = len(audio) / audio_mod.SAMPLE_RATE
        t["normalise"] = clock() - s
        log(f"[1/8] normalised {path.name}: {duration / 60:.1f} min")
        stage("vad", STAGE_START["vad"], f"Listening for speech in {duration / 60:.1f} min of audio")

        s = clock()
        from .vad import detect_speech
        speech = detect_speech(audio, threshold=cfg.vad_threshold,
                               max_speech_s=cfg.max_chunk_s)    # 2
        t["vad"] = clock() - s
        speech_s = sum(b - a for a, b in speech)
        log(f"[2/8] VAD found {speech_s / 60:.1f} min of speech in {len(speech)} regions")

        chunks = cut(audio, plan_chunks(speech, max_len=cfg.max_chunk_s))  # 3
        stage("chunk", STAGE_START["chunk"], f"{len(chunks)} chunks from {len(speech)} speech regions")

        # What did the model NOT hear that might be speech? (doesn't change input)
        skipped = []
        if cfg.effective_skip_threshold > 0:
            from .vad import find_skipped
            s = clock()
            skipped = find_skipped(audio, [(c.start, c.end) for c in chunks],
                                   threshold=cfg.effective_skip_threshold, min_len=cfg.skip_min_s)
            t["skip_check"] = clock() - s
            if skipped:
                total = sum(g["seconds"] for g in skipped)
                warnings.append(f"{len(skipped)} stretch(es), {total:.1f} s in all, may contain speech "
                                "but were not transcribed: see 'skipped'")
                log(f"[!] {len(skipped)} possibly-spoken stretch(es) ({total:.1f} s) left out; "
                    "listed for review")

        if not chunks:
            log("[3/8] no speech found: skipping the model")
            return Transcript(source=str(path), model=cfg.model, duration=round(duration, 3),
                              segments=[], words=[], timings=t, status="no_speech",
                              warnings=warnings, skipped=skipped)
        log(f"[3/8] {len(chunks)} chunks")

        # Diarization doesn't depend on the ASR result, so it runs in a
        # background thread at the same time (both release Python's GIL).
        # On Colab the ASR uses the GPU and diarization the CPU: near-free.
        pool = ThreadPoolExecutor(max_workers=1)
        diar_future = None
        if cfg.diarize:
            def run_diarization():
                s0 = clock()
                res = diarize(audio, engine=cfg.diarize_engine, token=cfg.hf_token,
                              num_speakers=cfg.num_speakers, min_speakers=cfg.min_speakers,
                              max_speakers=cfg.max_speakers, threshold=cfg.diarize_threshold)
                return res, clock() - s0
            diar_future = pool.submit(run_diarization)

        try:
            s = clock()
            a0, a1 = STAGE_START["asr"], STAGE_START["speakers"]
            stage("asr", a0, f"Recognising 0 of {len(chunks)} chunks")
            report = None
            if progress is not None:
                def report(done, total):
                    stage("asr", a0 + (a1 - a0) * done / total, f"Recognising {done} of {total} chunks")
            results = self._asr_in_groups(chunks, report)       # 4
            t["asr"] = clock() - s
            log(f"[4/8] ASR ({cfg.model}) took {t['asr']:.1f}s")
            # Log chunks the model processed but returned no text for. Kept
            # apart from `skipped` (audio never sent): different failure.
            empty_chunks = find_empty_chunks(chunks, results)
            if empty_chunks:
                log(f"[i] audio processed, no text returned: {len(empty_chunks)} chunk(s) "
                    f"({sum(e['seconds'] for e in empty_chunks):.1f} s), logged in 'empty_chunks'")
            words, coarse = stitch(chunks, results)            # 5 (raises on a bad backend)
            # read again, on its own, any stretch of speech the model passed over
            # (only from chunks that held more than that stretch: alone, it
            # would read the same again)
            missed = [(a, b) for a, b in find_passed_over(speech, words, coarse)
                      if any(c.start <= a + 0.05 and c.end >= b - 0.05 and (c.end - c.start) > (b - a) + 1.0
                             for c in chunks)]
            if missed:
                again = cut(audio, missed)
                more_words, more_coarse = stitch(again, self._asr_in_groups(again, None))
                if more_words or more_coarse:
                    words = sorted(words + more_words, key=lambda w: w.start)
                    coarse = sorted(coarse + more_coarse, key=lambda c: c.start)
                    log(f"[i] read {len(again)} passed-over stretch(es) of speech again on their own")
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        if coarse:
            warnings.append(f"{len(coarse)} chunk(s) had no word timings; their times are approximate")

        turns = []
        if diar_future is not None:
            stage("speakers", STAGE_START["speakers"], "Working out who spoke when")
            s = clock()
            try:
                turns, t_diar = diar_future.result()
                t["diarize_wait"] = clock() - s  # only the part not hidden behind ASR
                n = len({x.speaker for x in turns})
                log(f"[*] diarization found {n} speakers ({t_diar:.1f}s, in parallel)")
            except Exception as e:  # optional stage: keep the transcript
                warnings.append(f"diarization failed, speakers not labelled: {e}")
                log(f"[!] diarization failed ({e}); continuing without speaker labels")
        pool.shutdown(wait=False)

        stage("segment", STAGE_START["segment"], "Stitching words into sentences")
        if turns:                                              # 6
            assign_speakers(words, turns)
        segments = build_segments(words, coarse)
        if turns:
            index = TurnIndex(turns)
            for seg in segments:
                if seg.approx:
                    seg.speaker = index.speaker_for(seg.start, seg.end)
            unknown = sum(1 for w in words if w.speaker == UNKNOWN)
            if unknown:
                warnings.append(f"{unknown} word(s) were far from any speaker turn: labelled {UNKNOWN}")
        log(f"[5-6/8] {len(segments)} segments")

        if cfg.vocab:
            from .vocab import fix_case
            fix_case(segments, words, cfg.vocab)

        if self.llm is not None:                               # 7
            stage("cleanup", STAGE_START["cleanup"], "Tidying punctuation and capitals")
            from .cleanup import clean_segments
            s = clock()
            try:
                changed, rejected = clean_segments(segments, self.llm, cfg.vocab)
                t["cleanup"] = clock() - s
                log(f"[7/8] cleanup changed {changed} segments, rejected {rejected} unsafe edits")
            except Exception as e:  # optional stage: keep the transcript
                warnings.append(f"cleanup failed, transcript left uncleaned: {e}")
                log(f"[!] cleanup failed ({e}); keeping the uncleaned transcript")

        t["total"] = sum(v for k, v in t.items())
        t["rtfx"] = round(duration / t["total"], 1) if t["total"] else None
        status = transcript_status(chunks, segments, warnings)
        return Transcript(source=str(path), model=cfg.model, duration=round(duration, 3),
                          segments=segments, words=words, timings=t,
                          status=status, warnings=warnings, skipped=skipped,
                          empty_chunks=empty_chunks)
