"""Real-model test of live meeting transcription: Parakeet + Silero, in real time.

Skipped by default (it needs the ~650 MB Parakeet download). Run it with:
    WHISPERPLUS_RUN_MODELS=1 pytest -q -s tests/test_live_models.py
Needs ffmpeg with the 'flite' filter for the synthetic voices.

Audio is fed in quarter-second pieces at the speed it would be spoken, the
way the browser sends it, while the live server runs. The test checks the
words, and how long after each sentence ends its final text is written.
"""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("WHISPERPLUS_RUN_MODELS") != "1",
                                reason="set WHISPERPLUS_RUN_MODELS=1 to run real models")

LINES = [("slt", "Good morning everyone. Let's go through the budget for next quarter."),
         ("rms", "Thanks. Marketing needs fifteen thousand cedis for the launch."),
         ("slt", "That works. Kofi will send the revised sheet by Friday."),
         ("rms", "Great. One open question is whether we hire a second designer.")]


def synth(text, voice, path):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"flite=text='{text}':voice={voice}", "-ar", "16000", "-ac", "1",
                    "-f", "s16le", str(path)], check=True)
    return np.frombuffer(Path(path).read_bytes(), dtype="<i2")


def test_live_meeting_in_real_time(tmp_path):
    from whisperplus.evaluate import score
    from whisperplus.live import Server

    gap = np.zeros(16000 * 1, dtype="<i2")
    pieces, ends, t = [], [], 0.0
    for i, (voice, text) in enumerate(LINES):
        a = synth(text, voice, tmp_path / f"{i}.raw")
        pieces += [a, gap]
        t += len(a) / 16000
        ends.append(t)
        t += 1.0
    audio = np.concatenate(pieces).tobytes()

    root = tmp_path / "meetings"
    d = root / "m1"
    (d / "live").mkdir(parents=True)
    (d / "live" / "config.json").write_text(json.dumps({"channels": 1, "model": "parakeet-onnx", "language": "en"}))
    (d / "audio.pcm").write_bytes(b"")

    events = []
    stop = threading.Event()
    server = Server(root, lambda e, **k: events.append((e, k)))
    worker = threading.Thread(target=server.run, args=(stop,), daemon=True)
    worker.start()
    # wait for the model to load before the clock starts
    deadline = time.time() + 300
    while time.time() < deadline and not server.meetings:
        time.sleep(0.1)
    assert server.meetings, f"model never loaded: {events}"

    seen = {}
    piece = 16000 // 4 * 2
    t0 = time.monotonic()
    partial_texts = set()
    for k in range(0, len(audio), piece):
        with open(d / "audio.pcm", "ab") as f:
            f.write(audio[k:k + piece])
        target = t0 + (k + piece) / 32000
        while time.monotonic() < target:
            seg_file = d / "live" / "segments.jsonl"
            if seg_file.exists():
                for line in seg_file.read_text().splitlines():
                    s = json.loads(line)
                    seen.setdefault(s["id"], (s, time.monotonic() - t0))
            pf = d / "live" / "partial.json"
            if pf.exists():
                try:
                    partial_texts.add(json.loads(pf.read_text()).get("text", ""))
                except ValueError:
                    pass
            time.sleep(0.02)
    (d / "live" / "stop").write_text("")
    deadline = time.time() + 30
    while time.time() < deadline and not (d / "live" / "done").exists():
        time.sleep(0.05)
    stop.set()
    for line in (d / "live" / "segments.jsonl").read_text().splitlines():
        s = json.loads(line)
        seen.setdefault(s["id"], (s, time.monotonic() - t0))

    segs = [seen[i][0] for i in sorted(seen)]
    text = " ".join(s["text"] for s in segs)
    ref = " ".join(t for _, t in LINES)
    wer = score(ref, text)["wer"]
    # latency: when the final text for each spoken line appeared, after the line ended
    lat = []
    for end in ends:
        later = [at for s, at in seen.values() if s["end"] >= end - 0.5 and s["start"] < end]
        if later:
            lat.append(min(later) - end)
    print(f"\nlive text: {text}\nWER {wer:.1f}%  latency after each line: {[round(x, 2) for x in lat]} s"
          f"\npartials seen: {len([p for p in partial_texts if p])}")
    assert wer < 15
    assert lat and max(lat) < 3.0
    assert any(p for p in partial_texts)
