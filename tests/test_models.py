"""Real-model test: transcribes and diarizes a generated two-speaker clip.

Skipped by default (it downloads ~700 MB). Run it with:
    WHISPERPLUS_RUN_MODELS=1 pytest -q tests/test_models.py
Needs ffmpeg with the 'flite' filter for the synthetic voices.
"""
import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("WHISPERPLUS_RUN_MODELS") != "1",
                                reason="set WHISPERPLUS_RUN_MODELS=1 to run real models")

LINES = [("slt", "Good evening everyone. Tonight we will study the book of Psalms."),
         ("rms", "Thank you pastor. Should we open our Bibles now?"),
         ("slt", "The Lord is my shepherd, I shall not want."),
         ("rms", "Amen. That is a good place to start.")]


def _make_clip(tmp_path):
    parts = []
    for i, (voice, text) in enumerate(LINES):
        p = tmp_path / f"{i}.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        f"flite=text='{text}':voice={voice}", "-ar", "16000", "-ac", "1", str(p)],
                       check=True)
        parts.append(p)
    silence = tmp_path / "gap.wav"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "anullsrc=r=16000:cl=mono", "-t", "1", str(silence)], check=True)
    seq = [parts[0], silence, parts[1], silence, parts[2], silence, parts[3]]
    lst = tmp_path / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in seq))
    out = tmp_path / "convo.mp3"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(lst), str(out)], check=True)
    return out


def test_parakeet_onnx_end_to_end(tmp_path):
    from whisperplus.evaluate import score
    from whisperplus.pipeline import Config, Transcriber

    clip = _make_clip(tmp_path)
    cfg = Config(model="parakeet-onnx", diarize=True, num_speakers=2,
                 work_dir=str(tmp_path / "cache"))
    t = Transcriber(cfg).transcribe(clip, log=lambda *_: None)
    reference = " ".join(text for _, text in LINES)
    assert score(reference, t.text)["wer"] < 10
    speakers = [s.speaker for s in t.segments]
    assert len(set(speakers)) == 2
    assert speakers[0] != speakers[1]


FIXTURES = Path(__file__).parent / "fixtures"


def test_empty_chunk_pair_reproduces():
    """A known failure mode, kept as a reproducible pair (see fixtures/README.md).

    On the reference machine Parakeet returns no text for the bare 4.5 s chunk
    (bit-exact cut from the pilot run), but transcribes the clause with 1 s of
    lead-in. The bare result is on a knife edge: shifting the start by 2-8 ms
    flips it between empty, a fragment and the full clause, so a different CPU
    or onnxruntime build may not reproduce the empty result exactly. Only the
    stable half is asserted; the bare result is reported, not required.
    """
    import warnings

    import soundfile as sf
    from whisperplus.asr import load_backend
    from whisperplus.types import Chunk

    # Decode each clip ON ITS OWN: batched audio is padded to the longest clip
    # in the batch, and that alone flipped the bare result to the full clause.
    be = load_backend("parakeet-onnx", batch_size=1)
    bare, _ = sf.read(FIXTURES / "empty_chunk_bare.flac", dtype="float32")
    lead, _ = sf.read(FIXTURES / "empty_chunk_leadin.flac", dtype="float32")
    r_bare = be.transcribe([Chunk(0, len(bare) / 16000, bare)])[0]
    r_lead = be.transcribe([Chunk(0, len(lead) / 16000, lead)])[0]
    assert "calculation down clearly" in r_lead.text, r_lead.text
    if r_bare.text.strip():
        warnings.warn(f"bare empty-chunk fixture returned text on this machine: {r_bare.text!r} "
                      "(the reference machine returns nothing; see tests/fixtures/README.md)")
