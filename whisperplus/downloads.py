"""Download ONNX model files once and cache them.

The sherpa-onnx project publishes ready-converted ONNX models as GitHub
release assets. Hugging Face isn't needed for them, so there's no account or
token to set up, and they run on a plain CPU without PyTorch.
"""
from __future__ import annotations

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


def cache_dir() -> Path:
    d = Path(os.environ.get("WHISPERPLUS_CACHE", Path.home() / ".cache" / "whisperplus"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _marker(dest: Path) -> Path:
    return dest.parent / f".{dest.name}.complete"


def is_complete(name: str) -> bool:
    """Present AND finished. A folder alone isn't enough: an interrupted
    extraction leaves one behind. Folders from before markers existed count if
    their main files are there."""
    _, target = MODELS[name]
    dest = cache_dir() / target
    if _marker(dest).exists():
        return True
    if dest.is_file():
        return dest.stat().st_size > 0
    if dest.is_dir():
        onnx = list(dest.glob("*.onnx"))
        return bool(onnx) and all(f.stat().st_size > 0 for f in onnx)
    return False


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
            _marker(dest).touch()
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
