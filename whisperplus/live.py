"""Live mode, first step: replay a recording in real time and time every phrase.

There is no microphone here on purpose. Feeding a file at real speed gives the
same timing problems as a live class (the model has to keep up with the
speaker) but the input is identical every run, so live results can be scored
against the offline transcript of the very same audio.

Three threads, joined by queues, so a slow model can never stall capture:

    capture  --frames-->  recorder   (writes the WAV, hashes the PCM)
             --frames-->  segmenter  (streaming Silero VAD: pause => phrase)
                                       --phrases-->  decoder  (Parakeet)

* capture   releases one 32 ms frame each time the wall clock says that frame
            would have finished arriving from a microphone.
* recorder  never looks at recognition. If the decoder falls behind, the
            recording is still complete; we prove it by comparing the sample
            count AND a SHA-256 of the PCM with the source (a duplicated frame
            could hide a dropped one in the count alone).
* segmenter ends a phrase when the speaker pauses (min_silence_ms) or, if
            they talk past max_span_s without a pause, makes a "forced cut" at
            the quietest frame of the last 1.5 s.
* decoder   transcribes one phrase at a time and logs when it started and
            finished, so queue wait (falling behind over the recording) is
            kept separate from decode time (slow on this phrase).

Times in the log are seconds from the start of replay (t=0 is when the first
sample "arrived"); audio time a arrives at wall time a / speed.
"""
from __future__ import annotations

import hashlib
import json
import queue
import statistics
import threading
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .audio import SAMPLE_RATE
from .types import Chunk

FRAME = 512  # samples per frame: the window Silero VAD expects at 16 kHz (32 ms)


@dataclass
class LiveConfig:
    model: str = "parakeet-onnx"
    device: str = "cpu"
    vad_threshold: float = 0.5   # same default as offline
    min_silence_ms: int = 400    # same as offline: a pause this long ends a phrase
    speech_pad_ms: int = 200     # same as offline: keep this much audio around speech
    max_span_s: float = 10.0     # longest phrase before a forced cut
    speed: float = 1.0           # 1.0 = real time; tests use a large value
    vocab: list[str] = field(default_factory=list)
    vocab_boost: float = 3.0

    def validate(self) -> list[str]:
        bad = []
        if not 0 < self.vad_threshold < 1:
            bad.append("--vad-threshold must be between 0 and 1")
        if self.min_silence_ms < 32:
            bad.append("--min-silence-ms must be at least 32 (one frame)")
        if not 2 <= self.max_span_s <= 30:
            bad.append("--max-span must be between 2 and 30 seconds")
        if self.speed <= 0:
            bad.append("--speed must be positive")
        return bad


@dataclass
class Phrase:
    """One line of the timing log (all times in seconds)."""
    idx: int
    reason: str            # "pause", "forced" (no pause before max_span_s) or "eof"
    audio_start: float     # phrase audio sent to the model, in recording time
    audio_end: float
    speech_end: float      # recording time where speech actually stopped (before padding)
    speech_end_at: float   # wall time that moment arrived = speech_end / speed
    detected_at: float     # wall time the segmenter decided the phrase was over
    pause_wait: float      # detected_at - speech_end_at (the silence we waited for + VAD lag)
    vad_lag: float         # how far the segmenter was behind the frame that ended the phrase
    queue_depth: int       # phrases already waiting when this one was queued
    decode_start: float = 0.0
    decode_end: float = 0.0
    queue_wait: float = 0.0    # decode_start - detected_at: time spent behind earlier phrases
    decode_s: float = 0.0      # decode_end - decode_start: model time for this phrase
    latency: float = 0.0       # decode_end - speech_end_at: end of speech -> visible text
    text: str = ""


def pcm_int16(path: str | Path) -> np.ndarray:
    """Read a 16 kHz mono 16-bit WAV as int16, the exact bytes we will hash."""
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path} must be 16 kHz mono 16-bit; run audio.normalise() first")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").copy()


def sha256_pcm(pcm: np.ndarray) -> str:
    return hashlib.sha256(pcm.astype("<i2").tobytes()).hexdigest()


class Recorder(threading.Thread):
    """Writes every frame it is given to a WAV file, hashing as it goes.

    Runs on its own thread with its own unbounded queue, so recognition being
    slow (or crashing) cannot cost a single sample of the recording.
    """

    def __init__(self, path: Path):
        super().__init__(daemon=True, name="recorder")
        self.path, self.q = path, queue.Queue()
        self.sha, self.samples, self.error = hashlib.sha256(), 0, None

    def run(self):
        part = self.path.with_suffix(".wav.part")
        try:
            with wave.open(str(part), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SAMPLE_RATE)
                while (frame := self.q.get()) is not None:
                    data = frame.astype("<i2").tobytes()
                    w.writeframes(data)
                    self.sha.update(data)
                    self.samples += len(frame)
            part.replace(self.path)  # only a complete file gets the real name
        except Exception as e:  # reported in the summary, never silently lost
            self.error = repr(e)


class Segmenter:
    """Streaming pause detection: frames in, (start, end, reason) phrases out."""

    def __init__(self, cfg: LiveConfig, vad=None):
        """`vad`: anything with Silero VADIterator's interface (tests pass a fake)."""
        self.cfg = cfg
        if vad is None:
            from silero_vad import VADIterator

            from .vad import _get_model

            vad = VADIterator(_get_model(), threshold=cfg.vad_threshold, sampling_rate=SAMPLE_RATE,
                              min_silence_duration_ms=cfg.min_silence_ms,
                              speech_pad_ms=cfg.speech_pad_ms)
        self.vad = vad
        self.pad = int(SAMPLE_RATE * cfg.speech_pad_ms / 1000)
        self.max_span = int(SAMPLE_RATE * cfg.max_span_s)
        self.start: Optional[int] = None   # sample where the open phrase began
        self.energy: list[float] = []      # per-frame RMS, to find a quiet place to cut
        self.n = 0                         # samples seen so far
        self.stale_ends = 0                # pause ends dropped because they fell behind a forced cut

    def push(self, frame: np.ndarray) -> list[tuple[int, int, int, str]]:
        """Feed one float32 frame; return any phrases it closed.

        Each phrase is (start_sample, end_sample, speech_end_sample, reason).
        """
        self.n += len(frame)
        self.energy.append(float(np.sqrt(np.mean(frame ** 2))) if len(frame) else 0.0)
        out = []
        ev = self.vad(_tensor(frame)) if len(frame) == FRAME else None  # last frame may be short
        if ev and "start" in ev and self.start is None:
            self.start = ev["start"]
        elif ev and "end" in ev and self.start is not None:
            # VADIterator's end = real end + pad - one frame; undo the pad
            # to know when the speaker actually stopped.
            end = min(ev["end"], self.n)
            if end - self.start >= FRAME:
                out.append((self.start, end, max(self.start, end - self.pad), "pause"))
            else:
                # Stale end: the VAD only now confirms a pause that began before
                # our last forced cut, so its endpoint is at or behind the cut
                # (seen: cut at 10.016 s, pause end at 9.960 s). That audio was
                # already decoded with the previous phrase; emitting it would
                # give the decoder a backwards, empty range.
                self.stale_ends += 1
            self.start = None
        if self.start is not None and self.n - self.start >= self.max_span:
            # No pause for max_span_s: cut at the quietest frame in the last
            # 1.5 s so we are less likely to split a word, and keep listening.
            look = max(1, int(1.5 * SAMPLE_RATE / FRAME))
            first = max(0, len(self.energy) - look)
            quiet = first + int(np.argmin(self.energy[first:]))
            cut = max(self.start + SAMPLE_RATE, (quiet + 1) * FRAME)  # at least 1 s long
            cut = min(cut, self.n)
            out.append((self.start, cut, cut, "forced"))
            self.start = cut
        return out

    def flush(self) -> list[tuple[int, int, int, str]]:
        """End of input: whatever phrase is still open becomes the last one."""
        if self.start is None or self.n - self.start < FRAME:
            return []
        start, self.start = self.start, None
        return [(start, self.n, self.n, "eof")]


def _tensor(frame: np.ndarray):
    try:
        import torch
        return torch.from_numpy(frame)
    except ImportError:  # only fake VADs (tests) get here
        return frame


def _pct(xs: list[float], p: float) -> Optional[float]:
    """Nearest-rank percentile (p in 0..100); None for an empty list."""
    if not xs:
        return None
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(np.ceil(p / 100 * len(s))) - 1))
    return round(s[k], 3)


def _stats(xs: list[float]) -> dict:
    return {"median": round(statistics.median(xs), 3) if xs else None,
            "p95": _pct(xs, 95), "max": round(max(xs), 3) if xs else None}


class LiveReplay:
    """Load the models once (the cold start), then replay any number of files."""

    def __init__(self, cfg: LiveConfig, log: Callable[[str], None] = print,
                 backend=None, vad_factory: Optional[Callable[[], object]] = None):
        """`backend` and `vad_factory` exist so tests can run without real models."""
        bad = cfg.validate()
        if bad:
            raise ValueError("; ".join(bad))
        self.cfg, self.log, self.vad_factory = cfg, log, vad_factory
        t = time.monotonic()
        if vad_factory is None:
            import torch

            from .vad import _get_model

            torch.set_num_threads(1)  # VAD is tiny; leave the CPU cores to the ASR model
            _get_model()
        t_vad = time.monotonic()
        if backend is None:
            from .asr import load_backend

            backend = load_backend(cfg.model, device=cfg.device, batch_size=1,
                                   vocab=cfg.vocab or None, vocab_boost=cfg.vocab_boost)
        self.backend = backend
        t_asr = time.monotonic()
        # Warm-up: the first decode allocates buffers and is much slower than
        # the rest; do it now so it counts as startup, not as phrase latency.
        self.backend.transcribe([Chunk(0.0, 1.0, np.zeros(SAMPLE_RATE, dtype=np.float32))])
        t_warm = time.monotonic()
        self.cold_start = {"vad_load_s": round(t_vad - t, 3), "asr_load_s": round(t_asr - t_vad, 3),
                           "warmup_decode_s": round(t_warm - t_asr, 3),
                           "total_s": round(t_warm - t, 3)}

    def run(self, wav: str | Path, out_dir: str | Path, name: str) -> dict:
        """Replay a normalised 16 kHz WAV. Writes the recording and the logs."""
        cfg = self.cfg
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        src = pcm_int16(wav)
        src_sha = sha256_pcm(src)
        frames = [src[i:i + FRAME] for i in range(0, len(src), FRAME)]

        rec = Recorder(out_dir / f"{name}.live.wav")
        seg = Segmenter(cfg, vad=self.vad_factory() if self.vad_factory else None)
        seg.vad.reset_states()  # each replay starts with fresh VAD state
        frame_q: queue.Queue = queue.Queue()
        phrase_q: queue.Queue = queue.Queue()
        phrases: list[Phrase] = []
        capture_lag: list[float] = []
        errors: list[str] = []
        audio = src.astype(np.float32) / 32768.0  # same scaling as audio.load()

        t0 = time.monotonic()
        now = lambda: time.monotonic() - t0  # noqa: E731

        def capture():
            # Frame k (0-based) has fully "arrived" at audio time (k+1)*FRAME.
            for k, f in enumerate(frames):
                due = (k * FRAME + len(f)) / SAMPLE_RATE / cfg.speed
                wait = due - now()
                if wait > 0:
                    time.sleep(wait)
                capture_lag.append(max(0.0, now() - due))
                rec.q.put(f)
                frame_q.put((f, due))
            rec.q.put(None)
            frame_q.put(None)

        def segment():
            try:
                while (item := frame_q.get()) is not None:
                    f, due = item
                    for start, end, sp_end, reason in seg.push(f.astype(np.float32) / 32768.0):
                        queue_phrase(start, end, sp_end, reason, due)
                for start, end, sp_end, reason in seg.flush():
                    queue_phrase(start, end, sp_end, reason, now())
            except Exception as e:
                errors.append(f"segmenter: {e!r}")
            phrase_q.put(None)

        def queue_phrase(start, end, sp_end, reason, frame_due):
            t = now()
            speech_end_at = sp_end / SAMPLE_RATE / cfg.speed
            p = Phrase(idx=len(phrases), reason=reason,
                       audio_start=round(start / SAMPLE_RATE, 3), audio_end=round(end / SAMPLE_RATE, 3),
                       speech_end=round(sp_end / SAMPLE_RATE, 3), speech_end_at=round(speech_end_at, 3),
                       detected_at=round(t, 3), pause_wait=round(t - speech_end_at, 3),
                       vad_lag=round(max(0.0, t - frame_due), 3), queue_depth=phrase_q.qsize())
            phrases.append(p)
            phrase_q.put((p, audio[start:end]))

        def decode():
            while (item := phrase_q.get()) is not None:
                p, chunk = item
                p.decode_start = round(now(), 3)
                try:
                    r = self.backend.transcribe([Chunk(p.audio_start, p.audio_end, chunk)])[0]
                    p.text = r.text.strip()
                except Exception as e:  # one bad phrase must not end the session
                    errors.append(f"decoder phrase {p.idx}: {e!r}")
                p.decode_end = round(now(), 3)
                p.queue_wait = round(p.decode_start - p.detected_at, 3)
                p.decode_s = round(p.decode_end - p.decode_start, 3)
                p.latency = round(p.decode_end - p.speech_end_at, 3)
                if p.text:
                    self.log(f"[{p.audio_start:7.2f}-{p.audio_end:7.2f}s  +{p.latency:.2f}s] {p.text}")

        threads = [threading.Thread(target=fn, name=fn.__name__, daemon=True)
                   for fn in (capture, segment, decode)]
        rec.start()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        rec.join()
        wall = now()

        rec_sha = rec.sha.hexdigest()
        timed = [p for p in phrases if p.reason != "eof"]  # eof phrases have no real pause
        summary = {
            "source": str(wav), "model": cfg.model, "settings": asdict(cfg) | {"vocab": len(cfg.vocab)},
            "audio_s": round(len(src) / SAMPLE_RATE, 3), "wall_s": round(wall, 3),
            "phrases": len(phrases), "empty_phrases": sum(1 for p in phrases if not p.text),
            "forced_cuts": sum(1 for p in phrases if p.reason == "forced"),
            "stale_pause_ends": seg.stale_ends,
            "latency": _stats([p.latency for p in timed]),
            "latency_pause_only": _stats([p.latency for p in phrases if p.reason == "pause"]),
            "pause_wait": _stats([p.pause_wait for p in timed]),
            "vad_lag": _stats([p.vad_lag for p in phrases]),
            "queue_wait": _stats([p.queue_wait for p in phrases]),
            "decode_s": _stats([p.decode_s for p in phrases]),
            "max_queue_depth": max((p.queue_depth for p in phrases), default=0),
            # Falling behind = queue wait growing through the recording. Compare
            # the first and last thirds rather than eyeballing the log.
            "queue_wait_trend": _trend([p.queue_wait for p in phrases]),
            "decode_rtf": round(sum(p.decode_s for p in phrases) / max(1e-9, len(src) / SAMPLE_RATE), 3),
            "capture_lag_max_s": round(max(capture_lag, default=0.0), 3),
            "recording": {"path": str(rec.path), "source_samples": int(len(src)),
                          "recorded_samples": rec.samples, "source_sha256": src_sha,
                          "recorded_sha256": rec_sha, "error": rec.error,
                          "identical": rec.error is None and rec.samples == len(src) and rec_sha == src_sha},
            "errors": errors,
        }
        text = " ".join(p.text for p in phrases if p.text)
        (out_dir / f"{name}.live.txt").write_text(text + "\n", encoding="utf-8")
        with open(out_dir / f"{name}.live.jsonl", "w", encoding="utf-8") as fh:
            for p in phrases:
                fh.write(json.dumps(asdict(p)) + "\n")
        summary["text_path"] = str(out_dir / f"{name}.live.txt")
        return summary


def _trend(xs: list[float]) -> Optional[dict]:
    """Median queue wait in the first and last third of the recording."""
    if len(xs) < 6:
        return None
    k = len(xs) // 3
    return {"first_third_median": round(statistics.median(xs[:k]), 3),
            "last_third_median": round(statistics.median(xs[-k:]), 3)}
