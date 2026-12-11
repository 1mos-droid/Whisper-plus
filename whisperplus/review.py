"""Review: correct a transcript by ear, and log how long it took.

Everything here is local. A review session keeps three things beside the
transcript, in <name>.review.json:

  corrections  every change: the original words, the edited text, when it was
               saved, and how much active review time had passed by then
  timing       active review time for the whole clip: listening, reading and
               editing, including the time before the first edit; plus
               listening time on its own and time-to-first-edit
  glossary     terms YOU chose to add to the course glossary (never automatic)
  speakers     names you gave the diarizer's labels ("SPEAKER_00" -> "Ama");
               applied to the export, never to the original transcript

The original transcript JSON is never modified. export() writes the corrected
version to <name>.reviewed.json/.txt/.srt/.vtt, with every correction listed.

Corrections target a run of words (by index in the transcript's word list),
a whole segment the model gave no word timings for, or a skipped stretch
(audio left out of the model's input that may hold speech): typing words
for a gap adds what the model never heard.
Corrected words get times spread over the span they replace (approx=True) and
no confidence score: they are your words, not the model's.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .types import Segment, Transcript, Word

MAX_ACTIVITY_REPORT_S = 30.0  # the page reports every few seconds; larger is bogus


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_json(path: Path, data: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_transcript(path: str | Path) -> Transcript:
    """Rebuild a Transcript from whisperplus JSON output."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    wf = {f.name for f in fields(Word)}
    sf = {f.name for f in fields(Segment)}

    def word(x):
        return Word(**{k: v for k, v in x.items() if k in wf})

    words = [word(w) for w in d.get("words", [])]
    # Segments in the JSON hold COPIES of their words. Point them back at the
    # transcript's own word objects (matched in order by start time and text)
    # so a word has one identity and one index everywhere.
    j = 0
    segments = []
    for s in d.get("segments", []):
        s = dict(s)
        linked = []
        for x in s.get("words", []):
            k = j
            while k < len(words) and not (words[k].start == x["start"] and words[k].text == x["text"]):
                k += 1
            if k < len(words):
                linked.append(words[k])
                j = k + 1
        s["words"] = linked
        segments.append(Segment(**{k: v for k, v in s.items() if k in sf}))
    return Transcript(source=d.get("source", str(path)), model=d.get("model", ""),
                      duration=d.get("duration", 0.0), segments=segments, words=words,
                      timings=d.get("timings", {}), status=d.get("status", "ok"),
                      warnings=d.get("warnings", []), skipped=d.get("skipped", []),
                      empty_chunks=d.get("empty_chunks", []))


class ReviewSession:
    def __init__(self, transcript_path: str | Path, audio_path: Optional[str | Path] = None,
                 glossary_path: Optional[str | Path] = None):
        self.transcript_path = Path(transcript_path)
        if self.transcript_path.suffix != ".json":
            raise ValueError("review needs the .json transcript (it has the word timings)")
        self.transcript = load_transcript(self.transcript_path)
        self.audio_path = Path(audio_path) if audio_path else None
        self.glossary_path = Path(glossary_path) if glossary_path else None
        stem = self.transcript_path.name[:-len(".json")]
        self.log_path = self.transcript_path.with_name(f"{stem}.review.json")
        self.stem = stem
        self._lock = threading.Lock()
        self.log = self._load_log()

    # ---------------------------------------------------------------- log
    def _load_log(self) -> dict:
        if self.log_path.exists():
            log = json.loads(self.log_path.read_text(encoding="utf-8"))
            log.setdefault("corrections", [])
            log.setdefault("glossary_added", [])
            log.setdefault("speaker_names", {})
            t = log.setdefault("timing", {})
            for k in ("active_seconds", "listening_seconds"):
                t.setdefault(k, 0.0)
            t.setdefault("first_edit_active_seconds", None)
            t["sittings"] = t.get("sittings", 0) + 1
            return log
        return {
            "transcript": str(self.transcript_path),
            "audio": str(self.audio_path) if self.audio_path else None,
            "created": _now(), "updated": _now(),
            "corrections": [],
            "glossary_added": [],
            "speaker_names": {},
            "timing": {"active_seconds": 0.0, "listening_seconds": 0.0,
                       "first_edit_active_seconds": None, "sittings": 1},
        }

    def save(self) -> None:
        self.log["updated"] = _now()
        _atomic_json(self.log_path, self.log)

    # ---------------------------------------------------------- activity
    def record_activity(self, active_s: float, listening_s: float = 0.0) -> dict:
        """Add review time reported by the page.

        active_s counts any time the page is visible AND you are using it:
        listening, reading, scrolling or typing (the page stops counting after
        a minute with no input and no audio playing). listening_s is the part
        of it with audio playing. Out-of-range reports are clamped.
        """
        a = min(max(float(active_s), 0.0), MAX_ACTIVITY_REPORT_S)
        lsn = min(max(float(listening_s), 0.0), a)
        with self._lock:
            t = self.log["timing"]
            t["active_seconds"] = round(t["active_seconds"] + a, 2)
            t["listening_seconds"] = round(t["listening_seconds"] + lsn, 2)
            self.save()
            return dict(t)

    # ------------------------------------------------------- corrections
    def _original_text(self, target: dict) -> str:
        from .segment import join_words
        if target["kind"] == "words":
            return join_words(self.transcript.words[target["start"]:target["end"] + 1])
        if target["kind"] == "gap":
            return ""  # the model heard nothing here
        return self.transcript.segments[target["index"]].text

    def _validate(self, target: dict) -> dict:
        kind = target.get("kind")
        if kind == "words":
            s, e = int(target["start"]), int(target["end"])
            if not (0 <= s <= e < len(self.transcript.words)):
                raise ValueError(f"word range {s}-{e} is outside the transcript")
            return {"kind": "words", "start": s, "end": e}
        if kind == "segment":
            i = int(target["index"])
            if not (0 <= i < len(self.transcript.segments)):
                raise ValueError(f"segment {i} is outside the transcript")
            if self.transcript.segments[i].words:
                raise ValueError("this segment has word timings: correct its words instead")
            return {"kind": "segment", "index": i}
        if kind == "gap":
            i = int(target["index"])
            if not (0 <= i < len(self.transcript.skipped)):
                raise ValueError(f"skipped stretch {i} doesn't exist")
            return {"kind": "gap", "index": i}
        raise ValueError("target kind must be 'words', 'segment' or 'gap'")

    @staticmethod
    def _overlaps(a: dict, b: dict) -> bool:
        if a["kind"] != b["kind"]:
            return False
        if a["kind"] in ("segment", "gap"):
            return a["index"] == b["index"]
        return not (a["end"] < b["start"] or b["end"] < a["start"])

    def correct(self, target: dict, edited: str, add_to_glossary: bool = False) -> dict:
        """Save a correction. It replaces any earlier correction it overlaps.
        add_to_glossary must be asked for explicitly, and needs a glossary file."""
        target = self._validate(target)
        edited = " ".join(str(edited).split())
        original = self._original_text(target)
        if add_to_glossary and not edited:
            raise ValueError("can't add an empty correction to the glossary")
        if add_to_glossary and self.glossary_path is None:
            raise ValueError("no glossary file: start the review with --glossary FILE")
        with self._lock:
            kept = [c for c in self.log["corrections"] if not self._overlaps(c["target"], target)]
            replaced = len(self.log["corrections"]) - len(kept)
            t = self.log["timing"]
            if t["first_edit_active_seconds"] is None:
                t["first_edit_active_seconds"] = t["active_seconds"]
            entry = {
                "id": max((c["id"] for c in self.log["corrections"]), default=0) + 1,
                "target": target, "original": original, "edited": edited,
                "saved_at": _now(), "active_seconds_at_save": t["active_seconds"],
                "added_to_glossary": False,
            }
            kept.append(entry)
            kept.sort(key=lambda c: self._when(c["target"]))
            self.log["corrections"] = kept
            if add_to_glossary:
                entry["added_to_glossary"] = self._add_to_glossary(edited)
            self.save()
            return {"correction": entry, "replaced": replaced}

    def _when(self, target: dict) -> float:
        if target["kind"] == "words":
            return self.transcript.words[target["start"]].start
        if target["kind"] == "gap":
            return self.transcript.skipped[target["index"]]["start"]
        return self.transcript.segments[target["index"]].start

    def rename_speaker(self, label: str, name: str) -> dict:
        """Give a diarizer label a person's name; an empty name removes it."""
        label, name = str(label), " ".join(str(name).split())
        known = {w.speaker for w in self.transcript.words} | {s.speaker for s in self.transcript.segments}
        if not label or label not in known:
            raise ValueError(f"no speaker labelled '{label}' in this transcript")
        if len(name) > 80:
            raise ValueError("speaker name is too long (80 characters at most)")
        with self._lock:
            names = self.log.setdefault("speaker_names", {})
            if name and name != label:
                names[label] = name
            else:
                names.pop(label, None)
            self.save()
            return dict(names)

    def _speaker(self, label):
        """The display name for a label (the label itself when unnamed)."""
        if label is None:
            return None
        return self.log.get("speaker_names", {}).get(label, label)

    def revert(self, correction_id: int) -> bool:
        with self._lock:
            before = len(self.log["corrections"])
            self.log["corrections"] = [c for c in self.log["corrections"] if c["id"] != correction_id]
            changed = len(self.log["corrections"]) != before
            if changed:
                self.save()
            return changed

    def _add_to_glossary(self, term: str) -> bool:
        """Append a term to the glossary file unless it is already there."""
        from .vocab import load
        existing = {t.lower() for t in load(self.glossary_path)} if self.glossary_path.exists() else set()
        if term.lower() in existing:
            return False
        self.glossary_path.parent.mkdir(parents=True, exist_ok=True)
        text = self.glossary_path.read_text(encoding="utf-8") if self.glossary_path.exists() else ""
        sep = "" if (not text or text.endswith("\n")) else "\n"
        with self.glossary_path.open("a", encoding="utf-8") as f:
            f.write(f"{sep}{term}\n")
        self.log["glossary_added"].append({"term": term, "at": _now()})
        return True

    # ------------------------------------------------------ result
    def reviewed(self) -> Transcript:
        """The transcript with every correction applied (original untouched)."""
        from .segment import build_segments

        t = self.transcript
        by_start = {c["target"]["start"]: c for c in self.log["corrections"]
                    if c["target"]["kind"] == "words"}
        words: list[Word] = []
        i = 0
        while i < len(t.words):
            c = by_start.get(i)
            if c is None:
                w = t.words[i]
                words.append(Word(w.start, w.end, w.text, self._speaker(w.speaker), w.approx,
                                  w.confidence, w.confidence_source))
                i += 1
                continue
            span = t.words[c["target"]["start"]:c["target"]["end"] + 1]
            tokens = c["edited"].split()
            lo, hi = span[0].start, span[-1].end
            step = (hi - lo) / max(len(tokens), 1)
            for n, tok in enumerate(tokens):  # a deletion (empty edit) adds nothing
                words.append(Word(round(lo + n * step, 3), round(lo + (n + 1) * step, 3), tok,
                                  speaker=self._speaker(span[0].speaker), approx=True))
            i = c["target"]["end"] + 1
        seg_fix = {c["target"]["index"]: c["edited"] for c in self.log["corrections"]
                   if c["target"]["kind"] == "segment"}
        gap_fix = {c["target"]["index"]: c["edited"] for c in self.log["corrections"]
                   if c["target"]["kind"] == "gap" and c["edited"]}
        coarse = []
        for idx, s in enumerate(t.segments):
            if not s.words:
                text = seg_fix.get(idx, s.text)
                if text:
                    coarse.append(Segment(s.start, s.end, text, self._speaker(s.speaker), [], approx=True,
                                          raw_text=s.text if idx in seg_fix else s.raw_text))
        for i, text in gap_fix.items():  # words the model never heard, typed in
            g = t.skipped[i]
            coarse.append(Segment(g["start"], g["end"], text, None, [], approx=True, raw_text=""))
        segments = build_segments(words, coarse) if words or coarse else []
        listened = {c["target"]["index"] for c in self.log["corrections"] if c["target"]["kind"] == "gap"}
        # The status describes the words: once review has added words to a
        # recording that had none (no_speech / no_text_returned), it's "ok".
        status = "ok" if t.status in ("no_speech", "no_text_returned") and segments else t.status
        return Transcript(source=t.source, model=t.model, duration=t.duration,
                          segments=segments, words=words, timings=t.timings,
                          status=status, warnings=t.warnings,
                          skipped=[g for i, g in enumerate(t.skipped) if i not in listened],
                          empty_chunks=t.empty_chunks)

    def gap_summary(self) -> dict:
        """Skipped stretches by how review resolved them.

        A stretch counts as "speech confirmed" when the reviewer typed words
        for it, "no speech" when they chose Nothing said here, and "not yet
        reviewed" otherwise. The duration adds up the WHOLE length of the
        stretches with confirmed speech: a 6 s stretch may hold only 2 s of
        speech, so this is not the amount of speech missed.
        """
        decided = {c["target"]["index"]: bool(c["edited"]) for c in self.log["corrections"]
                   if c["target"]["kind"] == "gap"}
        gaps = self.transcript.skipped
        speech = [i for i, has in decided.items() if has and i < len(gaps)]
        return {
            "skipped_stretches": len(gaps),
            "speech_confirmed": len(speech),
            "no_speech": sum(1 for i, has in decided.items() if not has and i < len(gaps)),
            "not_yet_reviewed": sum(1 for i in range(len(gaps)) if i not in decided),
            "total_gap_time_containing_confirmed_speech_s": round(sum(gaps[i]["seconds"] for i in speech), 2),
        }

    def export(self, formats=("json", "txt", "srt", "vtt")) -> list[Path]:
        """Write <name>.reviewed.* beside the transcript."""
        from .outputs import WRITERS, atomic_write

        r = self.reviewed()
        out = []
        for fmt in formats:
            p = self.transcript_path.with_name(f"{self.stem}.reviewed.{fmt}")
            if fmt == "json":
                d = json.loads(WRITERS["json"](r))
                d["review"] = {"corrections": self.log["corrections"],
                               "timing": self.log["timing"],
                               "skipped_audio": self.gap_summary(),
                               "original_transcript": str(self.transcript_path)}
                atomic_write(p, json.dumps(d, indent=2, ensure_ascii=False))
            else:
                atomic_write(p, WRITERS[fmt](r))
            out.append(p)
        return out

    def state(self) -> dict:
        """What the review page needs."""
        t = self.transcript
        segs = []
        word_pos = {id(w): i for i, w in enumerate(t.words)}
        for idx, s in enumerate(t.segments):
            segs.append({"index": idx, "start": s.start, "end": s.end, "speaker": s.speaker,
                         "text": s.text, "approx": s.approx,
                         "word_indices": [word_pos[id(w)] for w in s.words if id(w) in word_pos]})
        return {
            "name": self.stem, "source": t.source, "status": t.status,
            "duration": t.duration, "has_audio": self.audio_path is not None,
            "glossary": str(self.glossary_path) if self.glossary_path else None,
            "words": [{"start": w.start, "end": w.end, "text": w.text, "speaker": w.speaker,
                       "approx": w.approx} for w in t.words],
            "segments": segs,
            "skipped": t.skipped,
            "gap_summary": self.gap_summary(),
            "corrections": self.log["corrections"],
            "timing": self.log["timing"],
            "speaker_names": self.log.get("speaker_names", {}),
        }
