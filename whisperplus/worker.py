"""A long-running worker the web app's Go engine talks to over JSON lines.

    python -m whisperplus.worker

One request per line on stdin, one event per line on stdout. Each request has
an "id" and an "op"; every event the worker sends back carries the same id.
A request always ends with exactly one "result" or "error" event; before
that, "transcribe" sends "progress" and "log" events.

    {"id": "j1", "op": "transcribe", "input": "...", "out_dir": "...",
     "media_dir": "...", "name": "talk", "formats": ["txt", "json"],
     "config": {"model": "parakeet-onnx", "diarize": true, ...},
     "vocab_file": "glossary.txt"}
    {"id": "e1", "op": "export", "transcript": ".../talk.json", "glossary": null}
    {"id": "d1", "op": "doctor"}
    {"id": "p1", "op": "ping"}

stdout is reserved for these events: anything a library prints (including
C extensions writing to file descriptor 1) is redirected to stderr, so it can
never corrupt the stream. Models stay loaded between requests that use the
same settings. Cancelling a job is done by ending this process; outputs are
written atomically, so that never leaves a half-written file.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import fields
from pathlib import Path

PEAKS_PER_SECOND = 20
MAX_PEAKS = 40_000
PLAYBACK_NAME = "playback.m4a"

# Settings the web app may set. Anything else in "config" is refused, so a
# typo can't silently fall back to a default.
CONFIG_KEYS = {"model", "device", "language", "batch_size", "vad_threshold", "max_chunk_s",
               "skip_check_threshold", "diarize", "diarize_engine", "diarize_threshold",
               "num_speakers", "min_speakers", "max_speakers", "vocab_boost", "cleanup",
               "cleanup_backend", "cleanup_model"}


class Emitter:
    """Writes events to the real stdout, one JSON object per line."""

    def __init__(self, stream):
        self.stream = stream
        self.lock = threading.Lock()

    def __call__(self, rid, event, **data):
        line = json.dumps({"id": rid, "event": event, **data}, ensure_ascii=False, default=str)
        with self.lock:
            self.stream.write(line + "\n")
            self.stream.flush()


def build_config(cfg: dict, vocab_file: str | None):
    from .pipeline import Config
    from .vocab import load

    unknown = sorted(set(cfg) - CONFIG_KEYS)
    if unknown:
        raise ValueError(f"unknown setting(s): {', '.join(unknown)}")
    if vocab_file and not Path(vocab_file).is_file():
        raise ValueError(f"glossary file not found: {vocab_file}")
    kwargs = {k: v for k, v in cfg.items() if v is not None}
    if kwargs.get("language") == "":
        kwargs["language"] = None  # empty = auto-detect, as on the command line
    names = {f.name for f in fields(Config)}
    c = Config(**{k: v for k, v in kwargs.items() if k in names})
    c.vocab = load(vocab_file) if vocab_file else []
    c.hf_token = os.environ.get("HF_TOKEN")
    problems = c.validate()
    if problems:
        raise ValueError("invalid settings: " + "; ".join(problems))
    return c


def model_key(c) -> tuple:
    """Settings that change the loaded models. Same key = reuse them."""
    return (c.model, c.device, c.batch_size, tuple(c.vocab) if c.vocab_boost > 0 else (),
            c.vocab_boost, c.cleanup, c.cleanup_backend, c.cleanup_model)


def make_playback(src: Path, media_dir: Path) -> Path:
    """A small mono AAC copy every browser can seek in accurately."""
    media_dir.mkdir(parents=True, exist_ok=True)
    dst = media_dir / PLAYBACK_NAME
    tmp = media_dir / f".{PLAYBACK_NAME}.tmp.m4a"
    r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(src), "-vn", "-ac", "1", "-ar", "44100", "-c:a", "aac",
                        "-b:a", "64k", "-movflags", "+faststart", str(tmp)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"could not make a playback copy: {r.stderr.strip()[-200:]}")
    os.replace(tmp, dst)
    return dst


def compute_peaks(src: Path, duration: float | None = None) -> dict:
    """Loudness envelope for the waveform: the peak of each short window, 0..1.

    Decoded at 8 kHz straight from ffmpeg, so it never needs the whole file
    as floats in memory at once beyond one int16 array.
    """
    import numpy as np

    rate = 8000
    r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(src),
                        "-vn", "-ac", "1", "-ar", str(rate), "-f", "s16le", "-"],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"could not read audio for the waveform: {r.stderr.decode()[-200:]}")
    x = np.frombuffer(r.stdout, dtype=np.int16)
    seconds = len(x) / rate
    n = int(min(max(seconds * PEAKS_PER_SECOND, 1), MAX_PEAKS))
    if len(x) == 0:
        return {"seconds": 0.0, "per_second": 0, "peaks": []}
    edges = np.linspace(0, len(x), n + 1).astype(np.int64)
    a = np.abs(x.astype(np.int32))
    peaks = np.maximum.reduceat(a, edges[:-1]) / 32768.0 if len(a) else np.zeros(n)
    top = float(np.percentile(peaks, 99.5)) or 1.0  # normalise without letting one click flatten it
    peaks = np.clip(peaks / top, 0, 1)
    return {"seconds": round(seconds, 3), "per_second": round(n / seconds, 4) if seconds else 0,
            "peaks": [round(float(p), 3) for p in peaks]}


def summarise(t) -> dict:
    """What the library and job list show without opening the transcript."""
    talk: dict[str, float] = {}
    for s in t.segments:
        if s.speaker:
            talk[s.speaker] = talk.get(s.speaker, 0.0) + max(s.end - s.start, 0.0)
    conf = [w.confidence for w in t.words if w.confidence is not None]
    preview = t.text[:280]
    return {
        "status": t.status, "duration": t.duration, "model": t.model,
        "words": len(t.words), "segments": len(t.segments),
        "speakers": [{"label": k, "seconds": round(v, 2)} for k, v in sorted(talk.items())],
        "warnings": t.warnings, "skipped": len(t.skipped),
        "skipped_seconds": round(sum(g["seconds"] for g in t.skipped), 2),
        "empty_chunks": len(t.empty_chunks),
        "timings": {k: (round(v, 3) if isinstance(v, (int, float)) else v) for k, v in t.timings.items()},
        "mean_confidence": round(sum(conf) / len(conf), 4) if conf else None,
        "preview": preview,
    }


class Worker:
    def __init__(self, emit: Emitter):
        self.emit = emit
        self.tr = None
        self.key = None

    # ------------------------------------------------------------ transcribe
    def transcribe(self, rid: str, req: dict) -> dict:
        from .outputs import write_all
        from .pipeline import STAGE_START, Transcriber

        src = Path(req["input"])
        if not src.is_file():
            raise ValueError(f"input not found: {src}")
        cfg = build_config(req.get("config") or {}, req.get("vocab_file"))
        formats = req.get("formats") or ["txt", "srt", "vtt", "json"]
        for n in cfg.notes():
            self.emit(rid, "log", message=f"note: {n}")

        last = {"t": 0.0, "stage": None}

        def progress(stage, frac, detail=""):
            now = time.monotonic()
            # at most ~8 events a second, but never drop a stage change
            if stage == last["stage"] and now - last["t"] < 0.12:
                return
            last.update(t=now, stage=stage)
            self.emit(rid, "progress", stage=stage, fraction=frac, detail=detail)

        key = model_key(cfg)
        if self.tr is None or key != self.key:
            self.tr = self.key = None
            import gc
            gc.collect()
            progress("load", 0.0, f"Loading {cfg.model} (the first run downloads it)")
            s = time.perf_counter()
            self.tr = Transcriber(cfg)
            self.key = key
            self.emit(rid, "log", message=f"loaded {cfg.model} in {time.perf_counter() - s:.1f}s")
        else:
            self.tr.cfg = cfg  # same models; per-file settings (VAD, speakers) may differ

        t = self.tr.transcribe(src, log=lambda m: self.emit(rid, "log", message=str(m)),
                               progress=progress)
        progress("outputs", STAGE_START["outputs"], "Writing transcript files")
        out_dir = Path(req["out_dir"])
        paths = write_all(t, out_dir, formats, name=req.get("name") or src.stem)

        media = {}
        media_dir = req.get("media_dir")
        if media_dir:
            progress("outputs", 0.985, "Preparing audio for playback")
            md = Path(media_dir)
            try:
                media["playback"] = str(make_playback(src, md))
            except Exception as e:  # playback is a convenience; keep the transcript
                self.emit(rid, "log", message=f"[!] {e}")
            try:
                peaks = compute_peaks(src)
                tmp = md / ".peaks.json.tmp"
                tmp.write_text(json.dumps(peaks), encoding="utf-8")
                os.replace(tmp, md / "peaks.json")
                media["peaks"] = str(md / "peaks.json")
            except Exception as e:
                self.emit(rid, "log", message=f"[!] {e}")
        progress("outputs", 1.0, "Done")
        return {"outputs": [str(p) for p in paths], "media": media, "summary": summarise(t)}

    # ---------------------------------------------------------------- export
    def export(self, rid: str, req: dict) -> dict:
        from .review import ReviewSession

        s = ReviewSession(req["transcript"], None, req.get("glossary"))
        formats = req.get("formats") or ["json", "txt", "srt", "vtt"]
        paths = s.export(formats)
        return {"written": [str(p) for p in paths], "gap_summary": s.gap_summary(),
                "timing": s.log["timing"]}

    # ---------------------------------------------------------------- doctor
    def doctor(self, rid: str, req: dict) -> dict:
        import importlib
        import platform
        import shutil

        checks = []

        def add(key, label, ok, detail="", required=True):
            checks.append({"key": key, "label": label, "ok": ok, "detail": detail, "required": required})

        add("python", "Python", sys.version_info >= (3, 10), platform.python_version())
        ff = shutil.which("ffmpeg")
        ver = ""
        if ff:
            ver = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.split("\n")[0]
        add("ffmpeg", "ffmpeg", bool(ff), ver or "not found: install ffmpeg")
        for mod, need, label in [("numpy", True, "NumPy"), ("soundfile", True, "soundfile"),
                                 ("torch", True, "PyTorch"), ("silero_vad", True, "Silero VAD"),
                                 ("sherpa_onnx", True, "sherpa-onnx"), ("jiwer", True, "jiwer"),
                                 ("faster_whisper", False, "faster-whisper"),
                                 ("nemo", False, "NVIDIA NeMo"), ("qwen_asr", False, "Qwen3-ASR"),
                                 ("pyannote.audio", False, "pyannote"),
                                 ("transformers", False, "transformers")]:
            try:
                m = importlib.import_module(mod)
                add(mod, label, True, getattr(m, "__version__", "installed"), need)
            except Exception:
                add(mod, label, False if need else None,
                    "missing" if need else "not installed (optional)", need)
        try:
            import torch
            cuda = torch.cuda.is_available()
            add("gpu", "GPU", True if cuda else None,
                torch.cuda.get_device_name(0) if cuda else "none: the ONNX models run on CPU", False)
        except Exception:
            pass
        from .downloads import MODELS, cache_dir, is_complete
        d = cache_dir()
        free_gb = shutil.disk_usage(d).free / 1e9
        add("disk", "Disk free at model cache", free_gb > 3, f"{free_gb:.1f} GB in {d}")
        models = [{"name": n, "downloaded": bool(is_complete(n))} for n in MODELS]
        from . import __version__
        return {"checks": checks, "models": models, "cpu_count": os.cpu_count(),
                "version": __version__, "ok": all(c["ok"] for c in checks if c["required"])}

    def handle(self, req: dict) -> None:
        rid = str(req.get("id", ""))
        op = req.get("op")
        try:
            if op == "ping":
                res = {"pong": True, "pid": os.getpid()}
            elif op == "transcribe":
                res = self.transcribe(rid, req)
            elif op == "export":
                res = self.export(rid, req)
            elif op == "doctor":
                res = self.doctor(rid, req)
            else:
                raise ValueError(f"unknown op '{op}'")
        except KeyboardInterrupt:
            raise
        except BaseException as e:  # report every failure; the worker keeps running
            traceback.print_exc(file=sys.stderr)
            msg = str(e) or e.__class__.__name__
            self.emit(rid, "error", message=msg, kind=e.__class__.__name__)
            return
        self.emit(rid, "result", data=res)


def main() -> None:
    # Keep a private handle on the real stdout for events, then point fd 1
    # (and sys.stdout) at stderr, so stray prints can't corrupt the stream.
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    emit = Emitter(proto)
    w = Worker(emit)
    emit("", "ready", pid=os.getpid())
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("expected a JSON object")
        except ValueError as e:
            emit("", "error", message=f"bad request: {e}")
            continue
        w.handle(req)


if __name__ == "__main__":
    main()
