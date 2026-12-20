"""Live transcription for meetings: text appears while people are talking.

    python -m whisperplus.live --meetings <data>/meetings

The web app's Go server keeps this process running while any meeting is live.
It never talks to the browser. Everything goes through files, so a crash or
restart on either side loses nothing:

    meetings/<id>/audio.pcm            raw 16 kHz int16 audio, appended by Go as
                                       the browser sends it (1 or 2 channels,
                                       interleaved). This is the original
                                       recording and is never changed.
    meetings/<id>/live/config.json     written by Go when the meeting starts
    meetings/<id>/live/stop            Go creates it when the meeting ends
    meetings/<id>/live/segments.jsonl  FINAL text, one JSON line per sentence  (we append)
    meetings/<id>/live/partial.json    the sentence still being spoken          (we replace)
    meetings/<id>/live/state.json      how far we got, so a restart resumes    (we replace)
    meetings/<id>/live/status.json     heartbeat: heard so far, delay, errors  (we replace)
    meetings/<id>/live/done            all audio transcribed after "stop"

How "live" works with an offline model
--------------------------------------
Parakeet is not a streaming model: it reads a whole clip and returns text.
We make it feel live with two passes over the sentence being spoken:

  1. Voice activity detection runs on every 32 ms frame as audio arrives.
     When someone starts talking, an "utterance" opens.
  2. While it is open, we re-read it about twice a second and show the result
     as a grey *partial* line. Each pass sees more audio, so it sharpens.
  3. When the speaker pauses (0.6 s of quiet), the utterance closes and is
     read one last time, with vocabulary boosting, into FINAL text.

Re-reading costs more as an utterance grows, so partials are spaced out by
how long the last one took, and very long utterances are cut at their
quietest point. If the machine falls behind, partials pause until it catches
up; final text is never skipped.

Who is talking (calls)
----------------------
In an online call the browser sends two channels: your microphone and the
call's audio. Each word goes to whichever channel was louder while it was
said, so the live transcript can say "You" or "Call". The full pass after the
meeting adds proper speaker labels.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

SAMPLE_RATE = 16_000
FRAME = 512                     # Silero VAD's window at 16 kHz: 32 ms
FRAME_S = FRAME / SAMPLE_RATE


# ============================================================== segmenting

@dataclass
class SegmenterConfig:
    """When an utterance opens and closes. Times in seconds."""
    start_threshold: float = 0.5     # speech probability that opens an utterance
    end_threshold: float = 0.35      # below this counts as quiet (hysteresis)
    min_silence: float = 0.6         # quiet this long closes the utterance
    pre_pad: float = 0.25            # audio kept before the first speech frame
    post_pad: float = 0.2            # and after the last one
    min_speech: float = 0.25         # shorter blips (a cough, a click) are dropped
    max_utterance: float = 15.0      # longer ones are cut at their quietest point
    split_window: float = 4.0        # ... somewhere in this last stretch
    stall_close: float = 2.0         # no new audio for this long closes it (pause, network)


@dataclass
class Utterance:
    """Speech that has started and not yet been finalised."""
    first: int                       # frame index of the first speech frame
    last_speech: int                 # frame index of the latest speech frame
    probs: list = field(default_factory=list)  # one per frame since `first`
    speech_frames: int = 0


class Segmenter:
    """Turns a stream of per-frame speech probabilities into utterances.

    Pure logic: no audio, no model. feed() takes one probability per frame
    and returns the (start_frame, end_frame) spans that just closed, end
    exclusive, padding included. The caller cuts that audio and decodes it.
    """

    def __init__(self, cfg: SegmenterConfig | None = None, start_frame: int = 0):
        self.cfg = cfg or SegmenterConfig()
        self.frame = start_frame          # index of the next frame to be fed
        self.open: Optional[Utterance] = None
        self.floor = start_frame          # nothing before this may be reused (already final)
        c = self.cfg
        self._silence_frames = max(1, round(c.min_silence / FRAME_S))
        self._pre = round(c.pre_pad / FRAME_S)
        self._post = round(c.post_pad / FRAME_S)
        self._min_speech = max(1, round(c.min_speech / FRAME_S))
        self._max = max(2, round(c.max_utterance / FRAME_S))
        self._window = max(2, round(c.split_window / FRAME_S))

    def span_start(self) -> Optional[int]:
        """First frame (padding included) of the open utterance, if any."""
        if self.open is None:
            return None
        return max(self.floor, self.open.first - self._pre)

    def feed(self, prob: float) -> list[tuple[int, int]]:
        i = self.frame
        self.frame += 1
        c = self.cfg
        out: list[tuple[int, int]] = []
        u = self.open
        if u is None:
            if prob >= c.start_threshold:
                self.open = Utterance(first=i, last_speech=i, probs=[prob], speech_frames=1)
            return out
        u.probs.append(prob)
        if prob >= c.end_threshold:
            u.last_speech = i
            u.speech_frames += 1
        # closed by a pause
        if i - u.last_speech >= self._silence_frames:
            span = self._close(u.last_speech + 1 + self._post)
            if span:
                out.append(span)
            return out
        # too long: cut at the quietest frame of the last stretch, keep going
        if i + 1 - u.first >= self._max:
            lo = max(len(u.probs) - self._window, 1)
            hi = len(u.probs) - max(1, round(0.5 / FRAME_S))
            if hi <= lo:
                hi = len(u.probs) - 1
            k = lo + int(np.argmin(u.probs[lo:hi])) if hi > lo else len(u.probs) - 1
            cut = u.first + k
            span = (self.span_start(), cut)
            rest = u.probs[k:]
            self.floor = cut
            self.open = Utterance(first=cut, last_speech=max(cut, u.last_speech), probs=rest,
                                  speech_frames=sum(1 for p in rest if p >= c.end_threshold))
            out.append(span)
        return out

    def flush(self) -> list[tuple[int, int]]:
        """End of stream (or a long stall): close whatever is open."""
        if self.open is None:
            return []
        span = self._close(min(self.open.last_speech + 1 + self._post, self.frame))
        return [span] if span else []

    def _close(self, end: int) -> Optional[tuple[int, int]]:
        u = self.open
        self.open = None
        end = min(end, self.frame)
        start = max(self.floor, u.first - self._pre)
        self.floor = end
        if u.speech_frames < self._min_speech or end <= start:
            return None
        return (start, end)


# ============================================================== attribution

def attribute(words, energy: np.ndarray, t0: float, labels: list[str]) -> None:
    """Give each word to the channel that was loudest while it was said.

    energy: per-frame RMS, shape (frames, channels), starting at time t0.
    Words are changed in place (w.speaker). With one channel nothing is set.
    """
    if energy.ndim != 2 or energy.shape[1] < 2 or not len(energy):
        return
    for w in words:
        a = int((w.start - t0) / FRAME_S)
        b = max(int(np.ceil((w.end - t0) / FRAME_S)), a + 1)
        a, b = max(0, min(a, len(energy) - 1)), max(1, min(b, len(energy)))
        if b <= a:
            a = b - 1
        loud = energy[a:b].mean(axis=0)
        w.speaker = labels[int(np.argmax(loud))] if loud.max() > 1e-4 else None
    # a word too quiet to place keeps its neighbour's speaker
    last = None
    for w in words:
        if w.speaker is None:
            w.speaker = last
        last = w.speaker
    nxt = None
    for w in reversed(words):
        if w.speaker is None:
            w.speaker = nxt
        nxt = w.speaker


# ============================================================== one meeting

def _atomic_write(path: Path, data: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class Decoder:
    """What a meeting needs from a speech model. Tests pass a fake one."""

    def final(self, audio: np.ndarray, start: float):  # -> (words, segments)
        raise NotImplementedError

    def partial(self, audio: np.ndarray) -> str:
        raise NotImplementedError


class ModelDecoder(Decoder):
    """The pipeline's own ASR backend, used one utterance at a time."""

    def __init__(self, backend, language: Optional[str], vocab: list[str]):
        self.backend, self.language, self.vocab = backend, language, vocab
        self.prompt = ", ".join(vocab) if vocab else None

    def final(self, audio, start):
        from .segment import stitch
        from .types import Chunk

        chunk = Chunk(start=start, end=start + len(audio) / SAMPLE_RATE, audio=audio)
        res = self.backend.transcribe([chunk], language=self.language, prompt=self.prompt)
        words, coarse = stitch([chunk], res)
        return words, coarse

    def partial(self, audio):
        from .types import Chunk

        chunk = Chunk(start=0.0, end=len(audio) / SAMPLE_RATE, audio=audio)
        b = self.backend
        # Partials are thrown away a moment later, so skip the second,
        # vocabulary-boosted decode that final text gets (it doubles the cost).
        if getattr(b, "rec_hot", None) is not None and hasattr(b, "_decode"):
            res = b._decode(b.rec, [chunk])
        else:
            res = b.transcribe([chunk], language=self.language, prompt=self.prompt)
        return (res[0].text if res else "").strip()


class Meeting:
    """Follows one meeting's audio file and writes its live transcript."""

    def __init__(self, folder: Path, decoder: Decoder, prob_fn: Callable[[np.ndarray], float],
                 cfg: SegmenterConfig | None = None, vocab: Optional[list[str]] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.dir = Path(folder)
        self.live = self.dir / "live"
        conf = _read_json(self.live / "config.json", {}) or {}
        self.channels = max(1, int(conf.get("channels", 1)))
        self.labels = list(conf.get("channel_labels") or [])[: self.channels]
        while len(self.labels) < self.channels:
            self.labels.append(f"Channel {len(self.labels) + 1}")
        self.decoder, self.prob_fn, self.clock = decoder, prob_fn, clock
        self.vocab = vocab or []
        state = _read_json(self.live / "state.json", {}) or {}
        # Resume from the end of the last final sentence: anything after it
        # is read again, so a crash can't lose words or repeat them.
        self.committed = int(state.get("committed_frames", 0))
        self.next_id = int(state.get("next_id", 0))
        if self.committed and not (self.live / "segments.jsonl").exists():
            self.committed = self.next_id = 0
        self.seg = Segmenter(cfg, start_frame=self.committed)
        self.frames_read = self.committed       # frames pulled from the file
        self.base = self.committed              # frame index of buf[0]
        self.buf = np.zeros((0,), dtype=np.float32)     # mixed mono audio from `base`
        self.energy = np.zeros((0, self.channels), dtype=np.float32)
        self.leftover = b""
        self.last_audio_at = clock()
        self.partial_text = ""
        self.partial_cost = 0.0
        self.partial_frames = 0                 # utterance length at the last partial
        self.last_partial_at = float("-inf")
        self.final_cost = 0.0
        self.done = (self.live / "done").exists()
        self._trim_segments_after_restart()

    # ---------------------------------------------------------------- files
    @property
    def bytes_per_frame(self) -> int:
        return FRAME * 2 * self.channels

    def available_frames(self) -> int:
        try:
            return (self.dir / "audio.pcm").stat().st_size // self.bytes_per_frame
        except OSError:
            return 0

    def _trim_segments_after_restart(self) -> None:
        """Drop lines written after the last saved state (a crash between the
        append and the state write), so re-reading can't duplicate them."""
        p = self.live / "segments.jsonl"
        if not p.exists():
            return
        keep, changed = [], False
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                changed = True
                continue
            if int(d.get("id", -1)) >= self.next_id:
                changed = True
                continue
            keep.append(line)
        if changed:
            _atomic_write(p, "".join(l + "\n" for l in keep))

    def _read(self, max_frames: int) -> tuple[np.ndarray, np.ndarray]:
        """New audio since the last read: (mono float32, per-frame energy)."""
        bpf = self.bytes_per_frame
        want = min(self.available_frames() - self.frames_read, max_frames)
        if want <= 0:
            return np.zeros((0,), np.float32), np.zeros((0, self.channels), np.float32)
        with open(self.dir / "audio.pcm", "rb") as f:
            f.seek(self.frames_read * bpf)
            raw = f.read(want * bpf)
        n = len(raw) // bpf
        raw = raw[: n * bpf]
        self.frames_read += n
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        x = x.reshape(-1, self.channels)
        mono = x.mean(axis=1) if self.channels > 1 else x[:, 0]
        frames = x.reshape(n, FRAME, self.channels)
        energy = np.sqrt((frames ** 2).mean(axis=1)).astype(np.float32)
        return mono.astype(np.float32), energy

    def _audio(self, a: int, b: int) -> np.ndarray:
        return self.buf[(a - self.base) * FRAME:(b - self.base) * FRAME]

    def _drop_before(self, frame: int) -> None:
        """Forget audio before `frame` (keeping pre-roll), so memory stays small."""
        keep_from = max(self.base, frame - round(0.5 / FRAME_S))
        k = keep_from - self.base
        if k > 0:
            self.buf = self.buf[k * FRAME:]
            self.energy = self.energy[k:]
            self.base = keep_from

    # ------------------------------------------------------------- outputs
    def _emit_final(self, span: tuple[int, int]) -> None:
        from .vocab import fix_case
        from .segment import build_segments

        a, b = span
        audio = self._audio(a, b)
        t0 = a * FRAME_S
        s = time.perf_counter()
        words, coarse = self.decoder.final(audio, t0)
        self.final_cost = time.perf_counter() - s
        if self.channels > 1:
            attribute(words, self.energy[a - self.base:b - self.base], t0, self.labels)
            dominant = self.labels[int(np.argmax(self.energy[a - self.base:b - self.base].mean(axis=0)))] \
                if b > a else None
            for c in coarse:
                c.speaker = dominant
        segments = build_segments(words, coarse)
        fix_case(segments, words, self.vocab)
        lines = []
        for sg in segments:
            if not sg.text.strip():
                continue
            lines.append(json.dumps({
                "id": self.next_id, "start": round(sg.start, 3), "end": round(sg.end, 3),
                "text": sg.text, "speaker": sg.speaker, "approx": sg.approx,
                "words": [{"s": round(w.start, 3), "e": round(w.end, 3), "t": w.text,
                           **({"c": round(w.confidence, 3)} if w.confidence is not None else {})}
                          for w in sg.words],
            }, ensure_ascii=False))
            self.next_id += 1
        if lines:
            with open(self.live / "segments.jsonl", "a", encoding="utf-8") as f:
                f.write("".join(l + "\n" for l in lines))
                f.flush()
                os.fsync(f.fileno())
        self.committed = b
        _atomic_write(self.live / "state.json",
                      json.dumps({"committed_frames": self.committed, "next_id": self.next_id}))

    def _write_partial(self, text: str, start: Optional[float]) -> None:
        if text == self.partial_text:
            return
        self.partial_text = text
        payload = {"text": text, "start": round(start, 3)} if text and start is not None else {}
        payload["at"] = round(time.time(), 3)
        _atomic_write(self.live / "partial.json", json.dumps(payload, ensure_ascii=False))

    def status(self) -> dict:
        avail = self.available_frames()
        return {"heard_s": round(self.frames_read * FRAME_S, 2),
                "transcribed_s": round(self.committed * FRAME_S, 2),
                "available_s": round(avail * FRAME_S, 2),
                "behind_s": round(max(avail - self.frames_read, 0) * FRAME_S, 2),
                "final_cost_s": round(self.final_cost, 3), "partial_cost_s": round(self.partial_cost, 3),
                "segments": self.next_id, "done": self.done}

    # ---------------------------------------------------------------- work
    def step(self, budget_frames: int = 64) -> bool:
        """Process up to `budget_frames` of new audio. Returns True if it did work."""
        if self.done:
            return False
        mono, energy = self._read(budget_frames)
        now = self.clock()
        worked = len(energy) > 0
        if worked:
            self.last_audio_at = now
            self.buf = np.concatenate([self.buf, mono])
            self.energy = np.concatenate([self.energy, energy])
            for k in range(len(energy)):
                i = self.seg.frame
                frame = self._audio(i, i + 1)
                for span in self.seg.feed(float(self.prob_fn(frame))):
                    self._emit_final(span)
                    self._write_partial("", None)
                    self.partial_frames = 0
            start = self.seg.span_start()
            self._drop_before(self.seg.frame if start is None else start)
        stopping = (self.live / "stop").exists()
        behind = self.available_frames() - self.frames_read
        stalled = now - self.last_audio_at > self.seg.cfg.stall_close
        if behind <= 0 and (stopping or stalled) and self.seg.open is not None:
            for span in self.seg.flush():
                self._emit_final(span)
            self._write_partial("", None)
            self.partial_frames = 0
            worked = True
        if behind <= 0 and stopping:
            self.committed = max(self.committed, self.frames_read)
            _atomic_write(self.live / "state.json",
                          json.dumps({"committed_frames": self.committed, "next_id": self.next_id}))
            self._write_partial("", None)
            (self.live / "done").write_text(str(time.time()), encoding="utf-8")
            self.done = True
            return True
        # A partial for the open utterance, only when caught up: final text
        # always comes first, and an overloaded machine skips partials.
        if self.seg.open is not None and behind * FRAME_S < 1.0:
            start = self.seg.span_start()
            length = self.seg.frame - start
            grown = (length - self.partial_frames) * FRAME_S
            gap = max(0.45, 2.5 * self.partial_cost)
            if grown >= 0.45 and now - self.last_partial_at >= gap and length * FRAME_S >= 0.5:
                s = time.perf_counter()
                text = self.decoder.partial(self._audio(start, self.seg.frame))
                self.partial_cost = time.perf_counter() - s
                self.last_partial_at = self.clock()
                self.partial_frames = length
                self._write_partial(text, start * FRAME_S)
                worked = True
        return worked


# ============================================================== the server

def _silero_prob_fn():
    """A fresh Silero model per meeting (its state follows one stream)."""
    import torch

    from .vad import load_model

    model = load_model()
    model.reset_states()

    def prob(frame: np.ndarray) -> float:
        with torch.no_grad():
            return float(model(torch.from_numpy(np.ascontiguousarray(frame)), SAMPLE_RATE).item())
    return prob


class Server:
    """Finds live meetings under `root` and keeps their transcripts moving."""

    def __init__(self, root: Path, emit, decoder_factory=None, prob_factory=None,
                 idle_exit: float = 600.0):
        self.root = Path(root)
        self.emit = emit
        self.meetings: dict[str, Meeting] = {}
        self.backends: dict[tuple, object] = {}
        self.decoder_factory = decoder_factory or self._model_decoder
        self.prob_factory = prob_factory or _silero_prob_fn
        self.idle_exit = idle_exit
        self.last_busy = time.monotonic()
        self.last_status = 0.0
        self.failed: dict[str, str] = {}

    def _model_decoder(self, conf: dict) -> tuple[Decoder, list[str]]:
        from .asr import load_backend
        from .vocab import load

        vocab = load(conf.get("vocab_file")) if conf.get("vocab_file") else []
        model = conf.get("model") or "parakeet-onnx"
        boost = float(conf.get("vocab_boost", 3.0))
        key = (model, tuple(vocab) if boost > 0 else (), boost)
        if key not in self.backends:
            extra = {"vocab": vocab, "vocab_boost": boost} if vocab and boost > 0 else {}
            self.backends[key] = load_backend(model, **extra)
        return ModelDecoder(self.backends[key], conf.get("language") or None, vocab), vocab

    def scan(self) -> None:
        if not self.root.is_dir():
            return
        for d in self.root.iterdir():
            mid = d.name
            if mid in self.meetings or mid in self.failed:
                continue
            live = d / "live"
            if not (live / "config.json").is_file() or (live / "done").exists():
                continue
            conf = _read_json(live / "config.json", {}) or {}
            _atomic_write(live / "status.json", json.dumps({"state": "loading", "at": time.time()}))
            try:
                decoder, vocab = self.decoder_factory(conf)
                self.meetings[mid] = Meeting(d, decoder, self.prob_factory(), vocab=vocab)
                self.emit("attached", meeting=mid)
            except Exception as e:  # tell the app, keep serving the others
                traceback.print_exc(file=sys.stderr)
                msg = str(e) or e.__class__.__name__
                self.failed[mid] = msg
                _atomic_write(live / "status.json",
                              json.dumps({"state": "error", "error": msg, "at": time.time()}))
                self.emit("error", meeting=mid, message=msg)

    def tick(self) -> bool:
        worked = False
        for mid, m in list(self.meetings.items()):
            try:
                if m.step():
                    worked = True
            except Exception as e:
                traceback.print_exc(file=sys.stderr)
                msg = str(e) or e.__class__.__name__
                try:  # the folder may be gone (the meeting was deleted)
                    _atomic_write(m.live / "status.json",
                                  json.dumps({"state": "error", "error": msg, "at": time.time()}))
                except OSError:
                    pass
                self.emit("error", meeting=mid, message=msg)
                self.failed[mid] = msg
                del self.meetings[mid]
                continue
            if m.done:
                _atomic_write(m.live / "status.json",
                              json.dumps({"state": "done", **m.status(), "at": time.time()}))
                self.emit("finished", meeting=mid)
                del self.meetings[mid]
        now = time.monotonic()
        if now - self.last_status >= 0.5:
            self.last_status = now
            for m in self.meetings.values():
                try:
                    _atomic_write(m.live / "status.json",
                                  json.dumps({"state": "live", **m.status(), "at": time.time()}))
                except OSError:
                    pass
        if worked or self.meetings:
            self.last_busy = now
        return worked

    def run(self, stop: threading.Event) -> None:
        last_scan = 0.0
        while not stop.is_set():
            now = time.monotonic()
            if now - last_scan >= 0.5:
                self.scan()
                last_scan = now
            if not self.tick():
                time.sleep(0.03)
            if not self.meetings and time.monotonic() - self.last_busy > self.idle_exit:
                self.emit("idle")
                return


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m whisperplus.live")
    ap.add_argument("--meetings", required=True, help="folder that holds one folder per meeting")
    ap.add_argument("--idle-exit", type=float, default=600.0)
    args = ap.parse_args(argv)

    # Same stdout discipline as the job worker: events only, prints to stderr.
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    lock = threading.Lock()

    def emit(event, **data):
        with lock:
            proto.write(json.dumps({"event": event, **data}, ensure_ascii=False) + "\n")
            proto.flush()

    stop = threading.Event()

    def watch_stdin():
        # Go holds our stdin open. When it closes, the app has gone: stop.
        for _ in sys.stdin:
            pass
        stop.set()

    threading.Thread(target=watch_stdin, daemon=True).start()
    server = Server(Path(args.meetings), emit, idle_exit=args.idle_exit)
    emit("ready", pid=os.getpid())
    server.run(stop)


if __name__ == "__main__":
    main()
