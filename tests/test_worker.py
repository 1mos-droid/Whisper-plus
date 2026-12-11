"""The JSON-lines worker the web app drives, and the pieces it relies on (no models needed)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from whisperplus import worker
from whisperplus.pipeline import Config, Transcriber
from whisperplus.review import ReviewSession
from whisperplus.types import Transcript

from test_review import make_transcript

ROOT = Path(__file__).resolve().parents[1]
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


class Proc:
    """A running worker, spoken to the way the Go engine speaks to it."""

    def __init__(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        self.p = subprocess.Popen([sys.executable, "-m", "whisperplus.worker"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def read(self) -> dict:
        line = self.p.stdout.readline()
        assert line, "worker closed its output: " + self.p.stderr.read()[-500:]
        return json.loads(line)

    def send(self, req) -> None:
        self.p.stdin.write((req if isinstance(req, str) else json.dumps(req)) + "\n")
        self.p.stdin.flush()

    def ask(self, req: dict) -> dict:
        self.send(req)
        while True:
            ev = self.read()
            if ev["event"] in ("result", "error"):
                return ev

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=20)
        self.p.stdout.close()
        self.p.stderr.close()


@pytest.fixture
def proc():
    p = Proc()
    yield p
    p.close()


def test_worker_says_ready_then_answers(proc):
    ready = proc.read()
    assert ready["event"] == "ready" and ready["pid"] == proc.p.pid
    ev = proc.ask({"id": "a", "op": "ping"})
    assert ev == {"id": "a", "event": "result", "data": {"pong": True, "pid": proc.p.pid}}


def test_worker_survives_bad_requests(proc, tmp_path):
    proc.read()
    proc.send("this is not json")
    bad = proc.read()
    assert bad["event"] == "error" and "bad request" in bad["message"]
    proc.send("[1, 2]")
    assert proc.read()["event"] == "error"
    ev = proc.ask({"id": "b", "op": "fly"})
    assert ev["event"] == "error" and "unknown op" in ev["message"] and ev["id"] == "b"
    # an unknown setting is refused before any model loads, and the worker carries on
    ev = proc.ask({"id": "c", "op": "transcribe", "input": str(tmp_path / "x.wav"), "out_dir": str(tmp_path),
                   "config": {"model": "parakeet-onnx"}})
    assert ev["event"] == "error" and "input not found" in ev["message"]
    (tmp_path / "x.wav").write_bytes(b"RIFF")
    ev = proc.ask({"id": "c2", "op": "transcribe", "input": str(tmp_path / "x.wav"), "out_dir": str(tmp_path),
                   "config": {"modle": "parakeet-onnx"}})
    assert ev["event"] == "error" and "modle" in ev["message"]
    assert proc.ask({"id": "d", "op": "ping"})["event"] == "result"


def test_worker_exports_reviewed_files(proc, tmp_path):
    p = make_transcript(tmp_path)
    s = ReviewSession(p)
    s.correct({"kind": "words", "start": 2, "end": 3}, "Ghana at Legon.")
    s.rename_speaker("Speaker 2", "Ama")
    proc.read()
    ev = proc.ask({"id": "e", "op": "export", "transcript": str(p), "formats": ["txt", "json"]})
    assert ev["event"] == "result", ev
    written = [Path(x).name for x in ev["data"]["written"]]
    assert written == ["lecture.reviewed.txt", "lecture.reviewed.json"]
    txt = (tmp_path / "lecture.reviewed.txt").read_text()
    assert "Ghana at Legon." in txt and "Ama:" in txt and "Speaker 2" not in txt


def test_stray_prints_cannot_corrupt_the_event_stream(tmp_path):
    # main() points fd 1 at stderr; anything printed after startup must not reach stdout
    code = ("import sys, os; sys.argv=['w']; from whisperplus import worker as w; "
            "import builtins; orig = w.Worker.handle\n"
            "def noisy(self, req):\n    print('noise'); os.write(1, b'raw noise\\n'); orig(self, req)\n"
            "w.Worker.handle = noisy; w.main()")
    p = subprocess.run([sys.executable, "-c", code], input='{"id":"x","op":"ping"}\n',
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=60)
    lines = [json.loads(line) for line in p.stdout.splitlines()]
    assert [e["event"] for e in lines] == ["ready", "result"]
    assert "noise" in p.stderr and "raw noise" in p.stderr


# ------------------------------------------------------------------- config

def test_build_config_refuses_unknown_and_invalid_settings(tmp_path):
    with pytest.raises(ValueError, match="unknown setting"):
        worker.build_config({"model": "parakeet-onnx", "colour": "red"}, None)
    with pytest.raises(ValueError, match="glossary file not found"):
        worker.build_config({"model": "parakeet-onnx"}, str(tmp_path / "missing.txt"))
    with pytest.raises(ValueError, match="invalid settings"):
        worker.build_config({"model": "parakeet-onnx", "vad_threshold": 3}, None)


def test_build_config_reads_glossary_and_auto_language(tmp_path):
    g = tmp_path / "g.txt"
    g.write_text("# notes are skipped\nCHEMSA\nKwame Nkrumah\n")
    c = worker.build_config({"model": "parakeet-onnx", "language": "", "num_speakers": None}, str(g))
    assert c.language is None and c.vocab == ["CHEMSA", "Kwame Nkrumah"]
    assert c.num_speakers is None


def test_model_key_ignores_settings_that_dont_reload_models():
    a = worker.build_config({"model": "parakeet-onnx", "vad_threshold": 0.4}, None)
    b = worker.build_config({"model": "parakeet-onnx", "vad_threshold": 0.6, "diarize": True}, None)
    c = worker.build_config({"model": "parakeet-v3-onnx"}, None)
    assert worker.model_key(a) == worker.model_key(b) != worker.model_key(c)


# ------------------------------------------------------------------- media

@needs_ffmpeg
def test_peaks_and_playback_copy(tmp_path):
    wav = tmp_path / "tone.wav"
    # 1 s of silence then 1 s of tone: the envelope must show both
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
                    "anullsrc=r=16000:cl=mono:d=1", "-f", "lavfi", "-i", "sine=f=440:r=16000:d=1",
                    "-filter_complex", "[0][1]concat=n=2:v=0:a=1", str(wav)], check=True)
    pk = worker.compute_peaks(wav)
    assert abs(pk["seconds"] - 2.0) < 0.05
    n = len(pk["peaks"])
    assert n == round(2.0 * worker.PEAKS_PER_SECOND)
    assert max(pk["peaks"][: n // 2 - 2]) < 0.01 and min(pk["peaks"][n // 2 + 2:]) > 0.5
    out = worker.make_playback(wav, tmp_path / "media")
    assert out.name == worker.PLAYBACK_NAME and out.stat().st_size > 1000
    assert not list((tmp_path / "media").glob(".*"))  # no temp file left behind


@needs_ffmpeg
def test_playback_failure_is_reported_and_leaves_nothing(tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(RuntimeError, match="playback copy"):
        worker.make_playback(bad, tmp_path / "media")
    assert not any((tmp_path / "media").iterdir())


def test_summarise_counts_talk_time_and_confidence(tmp_path):
    from whisperplus.review import load_transcript
    t = load_transcript(make_transcript(tmp_path))
    tr = Transcript(t.source, t.model, t.duration, t.segments, t.words)
    s = worker.summarise(tr)
    assert s["words"] == 7 and s["status"] == "ok"
    assert {x["label"] for x in s["speakers"]} == {"Speaker 1", "Speaker 2"}
    assert 0.3 < s["mean_confidence"] < 1
    json.dumps(s)  # all of it must travel as JSON


# ------------------------------------------------------------------- progress

class FakeBackend:
    def __init__(self, batch, expose=True):
        if expose:
            self.batch_size = batch
        self.batch = batch
        self.calls = []

    def transcribe(self, chunks, language=None, prompt=None):
        self.calls.append(list(chunks))
        # result depends on batch partner, like a real batched model can
        out = []
        for i in range(0, len(chunks), self.batch):
            group = chunks[i:i + self.batch]
            out += [f"{c}|{'+'.join(group)}" for c in group]
        return out


@pytest.mark.parametrize("n", [0, 1, 3, 7, 8, 9, 33])
@pytest.mark.parametrize("batch,expose", [(2, True), (1, True), (8, True), (8, False), (3, True)])
def test_progress_groups_never_change_batch_partners(n, batch, expose):
    chunks = [f"c{i}" for i in range(n)]
    tr = Transcriber.__new__(Transcriber)
    tr.cfg = Config(model="parakeet-onnx", batch_size=8 if expose else batch)

    tr.backend = FakeBackend(batch, expose)
    whole = tr._asr_in_groups(chunks, None)
    assert len(tr.backend.calls) == 1  # no reporter: one call, exactly as before

    tr.backend = FakeBackend(batch, expose)
    seen = []
    grouped = tr._asr_in_groups(chunks, lambda done, total: seen.append((done, total)))
    assert grouped == whole
    assert all(len(c) % batch == 0 for c in tr.backend.calls[:-1])
    if n:
        assert seen[-1] == (n, n) and [d for d, _ in seen] == sorted(d for d, _ in seen)
    if n >= 8 and batch <= 2:
        assert len(seen) >= 2  # progress actually moves during recognition
