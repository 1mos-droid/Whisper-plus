"""Download ONNX model files once and cache them.

The sherpa-onnx project publishes ready-converted ONNX models as GitHub
release assets. Hugging Face isn't needed for them, so there's no account or
token to set up, and they run on a plain CPU without PyTorch.
"""
from __future__ import annotations

import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

MODELS = {
    # name: (release path, folder or file it unpacks to)
    "parakeet-v2-int8": ("asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2",
                         "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"),
    "parakeet-v3-int8": ("asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
                         "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
    "pyannote-seg-3.0": ("speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
                         "sherpa-onnx-pyannote-segmentation-3-0"),
    "titanet-small": ("speaker-recongition-models/nemo_en_titanet_small.onnx",
                      "nemo_en_titanet_small.onnx"),
}


def cache_dir() -> Path:
    d = Path(os.environ.get("WHISPERPLUS_CACHE", Path.home() / ".cache" / "whisperplus"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def fetch(name: str, log=print) -> Path:
    """Return the local path of a model, downloading it the first time."""
    release_path, target = MODELS[name]
    dest = cache_dir() / target
    if dest.exists():
        return dest
    url = f"{BASE}/{release_path}"
    tmp = cache_dir() / (Path(release_path).name + ".part")
    log(f"Downloading {name} (first run only) ...")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    if release_path.endswith(".tar.bz2"):
        with tarfile.open(tmp, "r:bz2") as tar:
            try:
                tar.extractall(cache_dir(), filter="data")  # safe extraction
            except TypeError:  # Python older than 3.10.12 has no filter
                tar.extractall(cache_dir())
        tmp.unlink()
    else:
        tmp.rename(dest)
    return dest
