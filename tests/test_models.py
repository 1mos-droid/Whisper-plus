"""Real-model test: transcribes and diarizes a generated two-speaker clip.

Skipped by default (it downloads ~700 MB). Run it with:
    WHISPERPLUS_RUN_MODELS=1 pytest -q tests/test_models.py
Needs ffmpeg with the 'flite' filter for the synthetic voices.
"""
import os
import subprocess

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
