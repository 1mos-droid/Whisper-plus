"""Live replay: recording integrity, phrase cutting and timing, without real models."""
import json
import wave

import numpy as np
import pytest

from whisperplus.live import FRAME, LiveConfig, LiveReplay, Recorder, Segmenter, _pct, pcm_int16, sha256_pcm
from whisperplus.types import ChunkResult

SR = 16_000


class FakeVAD:
    """Replays scripted Silero-style events: {frame_number: {"start"/"end": sample}}."""

    def __init__(self, events):
        self.events, self.k = events, 0

    def reset_states(self):
        self.k = 0

    def __call__(self, frame):
        self.k += 1
        return self.events.get(self.k)


class FakeBackend:
    def __init__(self):
        self.seen = []

    def transcribe(self, chunks, **_):
        self.seen.append([(c.start, c.end, len(c.audio)) for c in chunks])
        return [ChunkResult(text=f"phrase{len(self.seen)}") for _ in chunks]


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.astype("<i2").tobytes())


def test_recorder_matches_source_exactly(tmp_path):
    pcm = (np.random.default_rng(0).standard_normal(SR) * 3000).astype(np.int16)
    rec = Recorder(tmp_path / "out.wav")
    rec.start()
    for i in range(0, len(pcm), FRAME):
        rec.q.put(pcm[i:i + FRAME])
    rec.q.put(None)
    rec.join()
    assert rec.error is None and rec.samples == len(pcm)
    assert rec.sha.hexdigest() == sha256_pcm(pcm) == sha256_pcm(pcm_int16(tmp_path / "out.wav"))
    assert not (tmp_path / "out.wav.part").exists()


def test_checksum_catches_a_duplicated_frame_that_hides_a_dropped_one():
    pcm = np.arange(4 * FRAME, dtype=np.int16)
    frames = [pcm[i:i + FRAME] for i in range(0, len(pcm), FRAME)]
    swapped = np.concatenate([frames[0], frames[1], frames[1], frames[3]])  # frame 2 lost
    assert len(swapped) == len(pcm)
    assert sha256_pcm(swapped) != sha256_pcm(pcm)


def test_pause_phrase_reports_real_speech_end():
    cfg = LiveConfig(speech_pad_ms=200)
    seg = Segmenter(cfg, vad=FakeVAD({1: {"start": 0}, 40: {"end": 20 * FRAME}}))
    out = []
    for _ in range(40):
        out += seg.push(np.zeros(FRAME, dtype=np.float32))
    assert out == [(0, 20 * FRAME, 20 * FRAME - 3200, "pause")]  # pad (200 ms) removed


def test_forced_cut_lands_on_quietest_recent_frame_and_keeps_listening():
    cfg = LiveConfig(max_span_s=3.0)
    seg = Segmenter(cfg, vad=FakeVAD({1: {"start": 0}}))
    loud, quiet_at = np.full(FRAME, 0.5, dtype=np.float32), 80  # frame 80 (~2.6 s) is silent
    out = []
    for k in range(200):
        out += seg.push(np.zeros(FRAME, dtype=np.float32) if k == quiet_at else loud)
        if out:
            break
    start, end, speech_end, reason = out[0]
    assert reason == "forced" and start == 0
    assert end == (quiet_at + 1) * FRAME == speech_end
    assert seg.start == end  # the next phrase continues from the cut
    assert seg.flush() == [(end, seg.n, seg.n, "eof")]


def test_flush_ignores_a_phrase_shorter_than_one_frame():
    seg = Segmenter(LiveConfig(), vad=FakeVAD({}))
    seg.start, seg.n = 100, 200
    assert seg.flush() == []


def test_percentile_is_nearest_rank():
    assert _pct([], 95) is None
    assert _pct(list(range(1, 21)), 95) == 19
    assert _pct([3.0], 95) == 3.0


def test_config_rejects_bad_values():
    assert LiveConfig(max_span_s=1).validate()
    assert LiveConfig(speed=0).validate()
    assert LiveConfig(min_silence_ms=10).validate()
    assert not LiveConfig().validate()


def test_replay_end_to_end_logs_timing_and_proves_the_recording(tmp_path):
    pcm = (np.random.default_rng(1).standard_normal(3 * SR) * 2000).astype(np.int16)
    src = tmp_path / "in.wav"
    write_wav(src, pcm)
    n_frames = -(-len(pcm) // FRAME)
    events = {1: {"start": 0}, 30: {"end": 20 * FRAME}, 40: {"start": 38 * FRAME}}
    backend = FakeBackend()
    live = LiveReplay(LiveConfig(speed=50), log=lambda *_: None, backend=backend,
                      vad_factory=lambda: FakeVAD(events))
    s = live.run(src, tmp_path / "out", "clip")

    assert s["recording"]["identical"]
    assert s["recording"]["recorded_samples"] == len(pcm)
    assert s["phrases"] == 2 and s["forced_cuts"] == 0 and not s["errors"]
    rows = [json.loads(line) for line in (tmp_path / "out" / "clip.live.jsonl").read_text().splitlines()]
    assert [r["reason"] for r in rows] == ["pause", "eof"]
    assert rows[1]["audio_end"] == pytest.approx(len(pcm) / SR, abs=1e-3)
    for r in rows:  # every stage of the delay is logged, and they add up
        assert r["decode_end"] >= r["decode_start"] >= r["detected_at"]
        assert r["queue_wait"] == pytest.approx(r["decode_start"] - r["detected_at"], abs=2e-3)
        assert r["latency"] == pytest.approx(r["decode_end"] - r["speech_end_at"], abs=2e-3)
    assert (tmp_path / "out" / "clip.live.txt").read_text().split() == ["phrase2", "phrase3"]
    assert len(backend.seen) == 3  # warm-up + two phrases, one at a time
    assert n_frames > 40


def test_replay_survives_a_failing_decode(tmp_path):
    pcm = np.zeros(SR, dtype=np.int16)
    src = tmp_path / "in.wav"
    write_wav(src, pcm)

    class Flaky(FakeBackend):
        def transcribe(self, chunks, **_):
            if self.seen:
                raise RuntimeError("model fell over")
            return super().transcribe(chunks)

    live = LiveReplay(LiveConfig(speed=50), log=lambda *_: None, backend=Flaky(),
                      vad_factory=lambda: FakeVAD({1: {"start": 0}}))
    s = live.run(src, tmp_path, "clip")
    assert s["errors"] and s["recording"]["identical"]  # recognition failed, recording didn't


def test_pause_end_behind_a_forced_cut_is_dropped_not_sent_backwards():
    # Reproduces the reported case: forced cut at 10.016 s, then the VAD's
    # pending pause ends at 9.960 s, behind the cut.
    cut_frame = 312                    # (312 + 1) * 512 = 160256 samples = 10.016 s
    stale_end = int(9.960 * SR)        # 159360 samples, before the cut
    seg = Segmenter(LiveConfig(max_span_s=10.0), vad=FakeVAD({1: {"start": 0}, 330: {"end": stale_end}}))
    loud = np.full(FRAME, 0.5, dtype=np.float32)
    out = []
    for k in range(340):
        out += seg.push(np.zeros(FRAME, dtype=np.float32) if k == cut_frame else loud)
    assert [(r, e) for _, e, _, r in out] == [("forced", (cut_frame + 1) * FRAME)]
    assert all(end > start for start, end, _, _ in out)
    assert seg.stale_ends == 1 and seg.start is None
    assert seg.flush() == []           # nothing left open, nothing empty sent to the decoder


def test_pause_end_just_after_a_forced_cut_is_still_kept():
    seg = Segmenter(LiveConfig(max_span_s=3.0), vad=FakeVAD({1: {"start": 0}}))
    loud = np.full(FRAME, 0.5, dtype=np.float32)
    out = []
    while not out:
        out += seg.push(loud)
    cut = out[0][1]
    seg.vad.events[seg.vad.k + 5] = {"end": cut + 4 * FRAME}  # speech carried on past the cut
    for _ in range(6):
        out += seg.push(loud)
    assert out[1][:2] == (cut, cut + 4 * FRAME) and out[1][3] == "pause"
    assert seg.stale_ends == 0
