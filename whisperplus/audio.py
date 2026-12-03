"""Stage 1 - normalise audio.

Every model in this project expects 16 kHz, mono, 32-bit float samples.
ffmpeg can read almost any format (mp3, m4a, WhatsApp .opus, video files),
so we always convert through it first. That single step removes a whole class
of "works on my file, breaks on yours" bugs.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000


def normalise(src: str | Path, out_dir: str | Path) -> Path:
    """Convert any audio/video file to a 16 kHz mono 16-bit WAV.

    -ac 1      -> one channel (mono)
    -ar 16000  -> resample to 16 kHz
    -vn        -> drop any video stream
    """
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is not installed (Colab and Kaggle have it by default).")
    src = Path(src)
    if not src.is_file():
        raise FileNotFoundError(f"no such file: {src}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{src.stem}.16k.wav"
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le", str(dst),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not dst.exists() or dst.stat().st_size <= 44:
        why = (r.stderr.strip().splitlines() or ["no audio stream"])[-1]
        raise RuntimeError(f"could not read {src.name} as audio (corrupt or unsupported?): {why}")
    return dst


def load(path: str | Path) -> np.ndarray:
    """Read a normalised WAV into a float32 array in the range [-1, 1]."""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if sr != SAMPLE_RATE:
        raise ValueError(f"{path} is {sr} Hz; run normalise() first")
    if audio.ndim > 1:  # safety net: average channels
        audio = audio.mean(axis=1)
    return audio


def save(path: str | Path, audio: np.ndarray) -> Path:
    sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")
    return Path(path)
