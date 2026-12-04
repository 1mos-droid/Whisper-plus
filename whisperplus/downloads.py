"""Download ONNX model files once and cache them.

The sherpa-onnx project publishes ready-converted ONNX models as GitHub
release assets. Hugging Face isn't needed for them, so there's no account or
token to set up, and they run on a plain CPU without PyTorch.
"""
from __future__ import annotations

import json
import os
import shutil
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

MODELS = {
    # name: (release path, folder or file it unpacks to)
    "parakeet-v2-int8": ("asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
                         "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"),
    "parakeet-v3-int8": ("asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
                         "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
    "whisper-large-v3-int8": ("asr-models/sherpa-onnx-whisper-large-v3.tar.bz2",
                              "sherpa-onnx-whisper-large-v3"),
    "whisper-turbo-int8": ("asr-models/sherpa-onnx-whisper-turbo.tar.bz2",
                           "sherpa-onnx-whisper-turbo"),
    "pyannote-seg-3.0": ("speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
                         "sherpa-onnx-pyannote-segmentation-3-0"),
    "titanet-small": ("speaker-recongition-models/nemo_en_titanet_small.onnx",
                      "nemo_en_titanet_small.onnx"),
}

# The files each model actually needs (relative to its folder; "" = the
# target is itself the file). A model is only "ready" when all of them are
# present and at least a plausible size: a folder holding only the encoder,
# or a completion marker with no model files, does NOT count.
_TRANSDUCER = ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]
REQUIRED = {
    "parakeet-v2-int8": _TRANSDUCER,
    "parakeet-v3-int8": _TRANSDUCER,
    "whisper-large-v3-int8": ["large-v3-encoder.int8.onnx", "large-v3-decoder.int8.onnx",
                              "large-v3-tokens.txt"],
    "whisper-turbo-int8": ["turbo-encoder.int8.onnx", "turbo-decoder.int8.onnx", "turbo-tokens.txt"],
    "pyannote-seg-3.0": ["model.onnx"],
    "titanet-small": [""],
}
MIN_ONNX_BYTES = 100_000  # every real model file here is far bigger


def cache_dir() -> Path:
    d = Path(os.environ.get("WHISPERPLUS_CACHE", Path.home() / ".cache" / "whisperplus"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _marker(dest: Path) -> Path:
    return dest.parent / f".{dest.name}.complete"


def _required_paths(name: str) -> list[Path]:
    _, target = MODELS[name]
    dest = cache_dir() / target
    return [dest / f if f else dest for f in REQUIRED[name]]


def _sizes(name: str) -> dict[str, int]:
    return {str(p.relative_to(cache_dir())): p.stat().st_size for p in _required_paths(name)}


def missing_files(name: str) -> list[str]:
    """Why a model isn't usable: missing, empty or truncated required files."""
    problems = []
    recorded = {}
    _, target = MODELS[name]
    marker = _marker(cache_dir() / target)
    if marker.exists():
        try:
            recorded = json.loads(marker.read_text() or "{}")
        except ValueError:
            recorded = {}
    for p in _required_paths(name):
        rel = str(p.relative_to(cache_dir()))
        if not p.is_file():
            problems.append(f"{rel} missing")
            continue
        size = p.stat().st_size
        if size == 0 or (p.suffix == ".onnx" and size < MIN_ONNX_BYTES):
            problems.append(f"{rel} is too small ({size} bytes)")
        elif rel in recorded and recorded[rel] != size:
            problems.append(f"{rel} changed size since download ({size} vs {recorded[rel]} bytes)")
    return problems


def is_complete(name: str) -> bool:
    """Every required file present, plausible, and (if a marker recorded the
    sizes at download time) exactly that size. A marker alone means nothing."""
    return not missing_files(name)


def _download(url: str, to: Path, attempts: int = 3, timeout: int = 60, log=print) -> None:
    last = None
    for i in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(to, "wb") as f:
                expected = int(r.headers.get("Content-Length") or 0)
                shutil.copyfileobj(r, f, length=1 << 20)
            if expected and to.stat().st_size != expected:
                raise IOError(f"incomplete download ({to.stat().st_size} of {expected} bytes)")
            return
        except Exception as e:
            last = e
            log(f"  download attempt {i}/{attempts} failed: {e}")
            time.sleep(2 * i)
    raise RuntimeError(f"could not download {url}: {last}")


def fetch(name: str, log=print) -> Path:
    """Return the local path of a model, downloading it the first time.

    Safe against interruption and against two processes downloading at once:
      * a lock file serialises downloads into the same cache
      * the archive downloads under a unique temp name, checked against the
        server's size, and is extracted into a private staging folder
      * only then is it moved into place, and a ".complete" marker written
    """
    release_path, target = MODELS[name]
    dest = cache_dir() / target
    if is_complete(name):
        return dest
    with _lock(cache_dir() / ".download.lock"):
        if is_complete(name):  # another process finished it while we waited
            return dest
        log(f"Downloading {name} (first run only) ...")
        staging = Path(tempfile.mkdtemp(prefix=f".stage-{name}-", dir=cache_dir()))
        try:
            archive = staging / Path(release_path).name
            _download(f"{BASE}/{release_path}", archive, log=log)
            if release_path.endswith(".tar.bz2"):
                with tarfile.open(archive, "r:bz2") as tar:
                    try:
                        tar.extractall(staging, filter="data")  # safe extraction
                    except TypeError:  # Python older than 3.10.12 has no filter
                        tar.extractall(staging)
                archive.unlink()
                produced = staging / target
            else:
                produced = archive
            if not produced.exists():
                raise RuntimeError(f"{name}: archive did not contain {target}")
            if dest.exists():  # remove a half-finished copy from an old crash
                shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
            os.replace(produced, dest)
            problems = missing_files(name)
            if problems:
                raise RuntimeError(f"{name} downloaded but is incomplete: {'; '.join(problems)}")
            _marker(dest).write_text(json.dumps(_sizes(name)))
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    return dest


class _lock:
    """A simple cross-process lock using an exclusive file (POSIX flock;
    on Windows it degrades to no lock)."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        self.f = open(self.path, "w")
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_EX)
        except ImportError:
            pass
        return self

    def __exit__(self, *exc):
        try:
            import fcntl
            fcntl.flock(self.f, fcntl.LOCK_UN)
        except ImportError:
            pass
        self.f.close()
