"""Stage 8 - write the transcript to .txt, .srt, .vtt and .json.

Subtitles have their own rules: short cues, at most two lines of ~42
characters, times that only move forward. Long segments are split into cues
using word timestamps; where there are none (approx segments) the text is
split evenly over the segment's time span, and those times are approximate.

Every file is written to a temporary name first and then renamed into place,
so a crash can never leave a half-written transcript behind.
"""
from __future__ import annotations

import dataclasses
import json
import os
import tempfile
import textwrap
from pathlib import Path

from .segment import join_words
from .types import Segment, Transcript

LINE_CHARS = 42


def ts(seconds: float, sep: str = ",") -> str:
    """12.5 -> '00:00:12,500' (SRT uses a comma, VTT a dot)."""
    ms = int(round(max(seconds, 0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _split_text_evenly(seg: Segment, max_cue_s: float, max_chars: int) -> list[Segment]:
    """No word timings: cut the text into pieces and share out the time span
    in proportion to each piece's length. The times are an estimate."""
    pieces = textwrap.wrap(seg.text, width=max_chars, break_long_words=False) or [seg.text]
    span = max(seg.end - seg.start, 0.0)
    total = sum(len(p) for p in pieces) or 1
    out, t = [], seg.start
    for p in pieces:
        d = span * len(p) / total
        out.append(Segment(t, t + d, p, seg.speaker, [], approx=True))
        t += d
    return out


def cues(segments: list[Segment], max_cue_s: float = 6.0, max_chars: int = 2 * LINE_CHARS) -> list[Segment]:
    out: list[Segment] = []
    for seg in segments:
        words_match = seg.words and join_words(seg.words) == seg.text
        if not words_match:
            if len(seg.text) > max_chars or seg.end - seg.start > max_cue_s:
                out.extend(_split_text_evenly(seg, max_cue_s, max_chars))
            else:
                out.append(seg)
            continue
        cur = []
        for w in seg.words:
            if cur and (w.end - cur[0].start > max_cue_s
                        or len(join_words(cur + [w])) > max_chars):
                out.append(Segment(cur[0].start, cur[-1].end, join_words(cur), seg.speaker, cur))
                cur = []
            cur.append(w)
        if cur:
            out.append(Segment(cur[0].start, cur[-1].end, join_words(cur), seg.speaker, cur))
    return _monotonic(out)


def _monotonic(cs: list[Segment], min_dur: float = 0.2) -> list[Segment]:
    """Players misbehave on cues that overlap or run backwards: sort them,
    give each a minimum length, and never start before the previous ends."""
    # copies: never change the transcript's own segments while making captions
    cs = sorted((dataclasses.replace(c) for c in cs), key=lambda c: c.start)
    prev_end = 0.0
    for c in cs:
        c.start = max(c.start, prev_end)
        c.end = max(c.end, c.start + min_dur)
        prev_end = c.end
    return cs


def _wrap(text: str) -> str:
    """At most two lines; a third line's words are folded into the second."""
    lines = textwrap.wrap(text, width=LINE_CHARS, break_long_words=False) or [""]
    if len(lines) > 2:
        lines = [lines[0], " ".join(lines[1:])]
    return "\n".join(lines)


def _label(seg: Segment) -> str:
    return f"{seg.speaker}: " if seg.speaker else ""


def _vtt_escape(text: str) -> str:
    # WebVTT treats & < > as markup.
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# What the .txt says when there are no words, so an empty file can't be
# mistaken for either case. The scorer strips both labels.
STATUS_LABELS = {"no_speech": "[no speech detected]",
                 "no_text_returned": "[no text returned by the model]"}


def _skip_line(g: dict, timestamps: bool) -> str:
    stamp = f"[{ts(g['start'], '.')[:8]}] " if timestamps else ""
    return f"{stamp}[not transcribed: {g['seconds']:.1f} s that may contain speech]"


def to_txt(t: Transcript, timestamps: bool = True) -> str:
    """Readable transcript. Stretches the model never heard but that may hold
    speech appear in place as [not transcribed: ...] so they can't go unseen."""
    items = [(s.start, "seg", s) for s in t.segments] + [(g["start"], "skip", g) for g in t.skipped]
    items.sort(key=lambda x: x[0])
    label = STATUS_LABELS.get(t.status)
    if label and not t.segments and not t.skipped:
        return label + "\n"
    lines, last_speaker = [], object()
    if label and not t.segments:
        lines.append(label)
    for _, kind, x in items:
        if kind == "skip":
            lines.append(_skip_line(x, timestamps))
            continue
        if x.speaker != last_speaker and x.speaker:
            lines.append("")
        stamp = f"[{ts(x.start, '.')[:8]}] " if timestamps else ""
        lines.append(f"{stamp}{_label(x)}{x.text}")
        last_speaker = x.speaker
    return "\n".join(lines).strip() + "\n"


def to_srt(t: Transcript) -> str:
    blocks = []
    for i, c in enumerate(cues(t.segments), 1):
        blocks.append(f"{i}\n{ts(c.start)} --> {ts(c.end)}\n{_wrap(_label(c) + c.text)}\n")
    return "\n".join(blocks)


def to_vtt(t: Transcript) -> str:
    blocks = ["WEBVTT\n"]
    for c in cues(t.segments):
        voice = f"<v {_vtt_escape(c.speaker)}>" if c.speaker else ""
        blocks.append(f"{ts(c.start, '.')} --> {ts(c.end, '.')}\n{voice}{_wrap(_vtt_escape(c.text))}\n")
    return "\n".join(blocks)


def to_json(t: Transcript) -> str:
    d = t.to_dict()
    d["text"] = t.text
    d["raw_text"] = t.raw_text
    return json.dumps(d, indent=2, ensure_ascii=False)


WRITERS = {"txt": to_txt, "srt": to_srt, "vtt": to_vtt, "json": to_json}


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(tmp, path)  # atomic on the same filesystem
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_all(t: Transcript, out_dir: str | Path, formats: list[str],
              name: str | None = None) -> list[Path]:
    """Write every format. `name` is the output stem; the CLI picks a unique
    one per input so talk.wav and talk.mp3 can't overwrite each other."""
    for fmt in formats:
        if fmt not in WRITERS:
            raise ValueError(f"Unknown format '{fmt}'. Choose from {', '.join(WRITERS)}")
    out_dir = Path(out_dir)
    stem = name or Path(t.source).stem
    paths = []
    for fmt in formats:
        p = out_dir / f"{stem}.{fmt}"
        atomic_write(p, WRITERS[fmt](t))
        paths.append(p)
    return paths
