"""Stage 8 - write the transcript to .txt, .srt, .vtt and .json.

Subtitles have their own rules (short cues that fit on two lines), so long
segments are split into cues of at most `max_cue_s` seconds / `max_chars`
characters, using word timestamps when we have them.
"""
from __future__ import annotations

import json
from pathlib import Path

from .segment import join_words
from .types import Segment, Transcript


def ts(seconds: float, sep: str = ",") -> str:
    """12.5 -> '00:00:12,500' (SRT uses a comma, VTT a dot)."""
    ms = int(round(max(seconds, 0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def cues(segments: list[Segment], max_cue_s: float = 6.0, max_chars: int = 84) -> list[Segment]:
    out: list[Segment] = []
    for seg in segments:
        # LLM cleanup may have changed the text, so only split by words when
        # the words still match the text; otherwise keep the segment whole.
        if not seg.words or join_words(seg.words) != seg.text:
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
    return out


def _label(seg: Segment) -> str:
    return f"{seg.speaker}: " if seg.speaker else ""


def to_txt(t: Transcript, timestamps: bool = True) -> str:
    lines, last_speaker = [], object()
    for seg in t.segments:
        if seg.speaker != last_speaker and seg.speaker:
            lines.append("")
        stamp = f"[{ts(seg.start, '.')[:8]}] " if timestamps else ""
        lines.append(f"{stamp}{_label(seg)}{seg.text}")
        last_speaker = seg.speaker
    return "\n".join(lines).strip() + "\n"


def to_srt(t: Transcript) -> str:
    blocks = []
    for i, c in enumerate(cues(t.segments), 1):
        blocks.append(f"{i}\n{ts(c.start)} --> {ts(c.end)}\n{_label(c)}{c.text}\n")
    return "\n".join(blocks)


def to_vtt(t: Transcript) -> str:
    blocks = ["WEBVTT\n"]
    for c in cues(t.segments):
        voice = f"<v {c.speaker}>" if c.speaker else ""
        blocks.append(f"{ts(c.start, '.')} --> {ts(c.end, '.')}\n{voice}{c.text}\n")
    return "\n".join(blocks)


WRITERS = {
    "txt": to_txt,
    "srt": to_srt,
    "vtt": to_vtt,
    "json": lambda t: json.dumps(t.to_dict(), indent=2, ensure_ascii=False),
}


def write_all(t: Transcript, out_dir: str | Path, formats: list[str]) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(t.source).stem
    paths = []
    for fmt in formats:
        if fmt not in WRITERS:
            raise ValueError(f"Unknown format '{fmt}'. Choose from {', '.join(WRITERS)}")
        p = out_dir / f"{stem}.{fmt}"
        p.write_text(WRITERS[fmt](t), encoding="utf-8")
        paths.append(p)
    return paths
