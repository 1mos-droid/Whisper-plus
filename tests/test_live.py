"""Live meeting transcription (whisperplus.live), with a fake model: no downloads.

The fake "VAD" says a frame is speech when it is loud, and the fake decoder
turns each loud stretch into one word per 0.5 s, so every test can check
exactly which audio became final text and when.
"""
import json
from pathlib import Path

import numpy as np

from whisperplus.live import FRAME, FRAME_S, SAMPLE_RATE, Decoder, Meeting, Segmenter, SegmenterConfig, attribute
from whisperplus.types import Segment, Word


def loud_prob(frame: np.ndarray) -> float:
    return 0.9 if float(np.sqrt((frame ** 2).mean())) > 0.05 else 0.05


class FakeDecoder(Decoder):
    def __init__(self):
        self.finals: list[tuple[float, float]] = []
        self.partials = 0

    def final(self, audio, start):
        self.finals.append((round(start, 3), round(start + len(audio) / SAMPLE_RATE, 3)))
        words = []
        # one word per 0.5 s of loud audio
        n = max(1, int(len(audio) / SAMPLE_RATE / 0.5))
        for i in range(n):
            s = start + i * 0.5
            words.append(Word(start=s, end=s + 0.4, text=f"w{len(self.finals)}_{i}" + ("." if i == n - 1 else "")))
        return words, []

    def partial(self, audio):
        self.partials += 1
        return f"partial {len(audio) / SAMPLE_RATE:.1f}s"


def tone(seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def quiet(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32)


def pcm(*parts: np.ndarray, channels: int = 1) -> bytes:
    x = np.concatenate(parts)
    if channels > 1 and x.ndim == 1:
        x = np.repeat(x[:, None], channels, axis=1)
    return (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()


def make_meeting(tmp: Path, channels=1, labels=None) -> Path:
    d = tmp / "m1"
    (d / "live").mkdir(parents=True)
    (d / "live" / "config.json").write_text(json.dumps({"channels": channels, "channel_labels": labels or []}))
    (d / "audio.pcm").write_bytes(b"")
    return d


def append(d: Path, data: bytes) -> None:
    with open(d / "audio.pcm", "ab") as f:
        f.write(data)


def segments(d: Path) -> list[dict]:
    p = d / "live" / "segments.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def drain(m: Meeting, clock: Clock | None = None, step_s: float = 0.5) -> None:
    # 16 frames (0.51 s of audio) per step, about as fast as it really arrives
    for _ in range(100_000):
        worked = m.step(budget_frames=16)
        if clock:
            clock.t += step_s
        if not worked and m.available_frames() <= m.frames_read:
            break


# ------------------------------------------------------------ segmenter

def feed(seg: Segmenter, probs):
    out = []
    for p in probs:
        out += seg.feed(p)
    return out


def frames(seconds: float) -> int:
    return round(seconds / FRAME_S)


def test_segmenter_closes_after_a_pause_with_padding():
    seg = Segmenter()
    spans = feed(seg, [0.0] * frames(1) + [0.9] * frames(2) + [0.0] * frames(1))
    assert len(spans) == 1
    a, b = spans[0]
    assert abs(a * FRAME_S - (1.0 - 0.25)) < 0.05          # pre-pad
    assert abs(b * FRAME_S - (3.0 + 0.2)) < 0.05           # post-pad
    assert seg.open is None


def test_segmenter_bridges_short_pauses_and_drops_blips():
    seg = Segmenter()
    probs = [0.9] * frames(1) + [0.0] * frames(0.3) + [0.9] * frames(1) + [0.0] * frames(1)
    assert len(feed(seg, probs)) == 1                      # 0.3 s gap does not split
    seg = Segmenter()
    assert feed(seg, [0.0] * 10 + [0.9] * 3 + [0.0] * frames(1)) == []   # 96 ms click


def test_segmenter_cuts_long_speech_at_the_quietest_point():
    seg = Segmenter(SegmenterConfig(max_utterance=6.0, split_window=3.0))
    probs = [0.9] * frames(4.5) + [0.4] + [0.9] * frames(3)
    spans = feed(seg, probs)
    assert len(spans) == 1
    cut = spans[0][1]
    assert abs(cut - frames(4.5)) <= 1                     # the dip, not the hard limit
    assert seg.open is not None and seg.span_start() == cut  # no overlap, nothing lost
    rest = seg.flush()
    assert rest and rest[0][0] == cut


def test_segmenter_never_overlaps_spans():
    rng = np.random.default_rng(0)
    seg = Segmenter(SegmenterConfig(max_utterance=3.0, split_window=1.5))
    probs = (rng.random(4000) > 0.3).astype(float) * 0.9
    spans = feed(seg, probs) + seg.flush()
    for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
        assert b0 <= a1
    assert all(b > a for a, b in spans)


# ------------------------------------------------------------ attribution

def test_attribute_gives_words_to_the_louder_channel():
    t0 = 10.0
    energy = np.zeros((frames(2), 2), np.float32)
    energy[: frames(1), 0] = 0.3      # first second: mic
    energy[frames(1):, 1] = 0.3       # second second: call
    energy[frames(1):, 0] = 0.05      # echo of the call in the mic
    words = [Word(10.1, 10.5, "hello"), Word(11.2, 11.6, "there"), Word(11.6, 11.65, "x")]
    attribute(words, energy, t0, ["You", "Call"])
    assert [w.speaker for w in words] == ["You", "Call", "Call"]


# ------------------------------------------------------------ meeting

def test_meeting_writes_final_text_as_speech_ends(tmp_path):
    d = make_meeting(tmp_path)
    dec = FakeDecoder()
    m = Meeting(d, dec, loud_prob)
    append(d, pcm(quiet(0.5), tone(2.0), quiet(1.0)))
    drain(m)
    segs = segments(d)
    assert len(segs) == 1 and segs[0]["text"].startswith("w1_0")
    assert segs[0]["start"] >= 0.2 and segs[0]["end"] <= 3.0
    assert abs(dec.finals[0][0] - 0.25) < 0.05  # 0.5 s minus the pre-pad
    # nothing more until more audio arrives
    append(d, pcm(tone(1.0), quiet(1.0)))
    drain(m)
    assert len(segments(d)) == 2
    assert segments(d)[1]["id"] == 1


def test_meeting_shows_partials_while_someone_is_talking(tmp_path):
    d = make_meeting(tmp_path)
    clock = Clock()
    dec = FakeDecoder()
    m = Meeting(d, dec, loud_prob, clock=clock)
    append(d, pcm(tone(3.0)))  # still talking: no pause yet
    drain(m, clock)
    assert dec.partials >= 2
    p = json.loads((d / "live" / "partial.json").read_text())
    assert p["text"].startswith("partial") and p["start"] < 0.1
    assert segments(d) == []
    append(d, pcm(quiet(1.0)))
    drain(m, clock)
    assert len(segments(d)) == 1
    assert json.loads((d / "live" / "partial.json").read_text()).get("text") is None


def test_stop_flushes_the_last_sentence_and_marks_done(tmp_path):
    d = make_meeting(tmp_path)
    m = Meeting(d, FakeDecoder(), loud_prob)
    append(d, pcm(tone(1.5)))      # ends mid-sentence
    drain(m)
    assert segments(d) == []
    (d / "live" / "stop").write_text("")
    m.step()
    assert len(segments(d)) == 1
    assert (d / "live" / "done").exists() and m.done


def test_a_stall_closes_the_open_sentence(tmp_path):
    d = make_meeting(tmp_path)
    clock = Clock()
    m = Meeting(d, FakeDecoder(), loud_prob, clock=clock)
    append(d, pcm(tone(1.5)))
    drain(m, clock)
    assert segments(d) == []
    clock.t += 3.0                  # paused, or the network dropped
    m.step()
    assert len(segments(d)) == 1


def test_restart_resumes_without_losing_or_repeating(tmp_path):
    d = make_meeting(tmp_path)
    audio = pcm(tone(1.0), quiet(1.0), tone(1.0), quiet(1.0), tone(1.0), quiet(1.0))
    m = Meeting(d, FakeDecoder(), loud_prob)
    append(d, audio[: len(audio) // 2])
    drain(m)
    first = segments(d)
    assert len(first) >= 1
    # a crash after a line was appended but before state.json was written
    with open(d / "live" / "segments.jsonl", "a") as f:
        f.write(json.dumps({"id": 99, "text": "ghost"}) + "\n")
    append(d, audio[len(audio) // 2:])
    m2 = Meeting(d, FakeDecoder(), loud_prob)  # a fresh process
    drain(m2)
    segs = segments(d)
    assert [s["id"] for s in segs] == list(range(len(segs)))
    assert len(segs) == 3
    assert not any(s["text"] == "ghost" for s in segs)


def test_two_channels_label_who_spoke(tmp_path):
    d = make_meeting(tmp_path, channels=2, labels=["You", "Call"])
    mic = np.concatenate([tone(1.0), quiet(1.0), quiet(1.0), quiet(1.0)])
    call = np.concatenate([quiet(1.0), quiet(1.0), tone(1.0), quiet(1.0)])
    x = np.stack([mic, call], axis=1)
    append(d, (x * 32767).astype("<i2").tobytes())
    m = Meeting(d, FakeDecoder(), loud_prob)
    drain(m)
    segs = segments(d)
    assert [s["speaker"] for s in segs] == ["You", "Call"]


def test_partial_frames_never_read_half_a_write(tmp_path):
    d = make_meeting(tmp_path)
    m = Meeting(d, FakeDecoder(), loud_prob)
    data = pcm(tone(1.0))
    append(d, data[: FRAME * 2 * 3 + 7])   # three frames and a few stray bytes
    m.step()
    assert m.frames_read == 3
    append(d, data[FRAME * 2 * 3 + 7:])
    drain(m)
    assert m.frames_read == len(data) // (FRAME * 2)
