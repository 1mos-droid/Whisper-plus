"""Evaluation - word error rate (WER) against your own hand-made references.

    WER = (substitutions + deletions + insertions) / words in the reference

Both texts are normalised first (lowercase, no punctuation, numbers written
the same way) so a model is not punished for writing "10" instead of "ten"
or for adding a comma. Insertions are worth watching separately: a high
insertion count usually means hallucinated text.

Benchmark layout:
    refs/lecture.txt      <- what was really said (you type this)
    hyps/lecture.txt      <- what the model wrote (txt output, any name match)
"""
from __future__ import annotations

import csv
import difflib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
         "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
         "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _num_to_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + _num_to_words(rest))
    return str(n)  # leave big numbers (years, phone numbers) as digits


SKIP_RE = re.compile(r"\[not transcribed: [^\]]*\]")
TIMESTAMP_RE = re.compile(r"\[\d{2}:\d{2}:\d{2}\]\s*")
SPEAKER_RE = re.compile(r"^\s*speaker \d+:\s*", re.IGNORECASE | re.MULTILINE)


def normalise(text: str) -> str:
    for label in OUR_LABELS:                    # our own labels, not speech
        text = text.replace(label, " ")
    text = SKIP_RE.sub(" ", text)               # [not transcribed: ...] markers
    text = TIMESTAMP_RE.sub("", text)   # strip our own [00:01:23] stamps
    text = SPEAKER_RE.sub("", text)     # and "Speaker 1:" labels
    text = text.lower().replace("’", "'").replace("−", "-")  # unicode minus
    text = re.sub(r"(\d),(\d)", r"\1\2", text)          # 1,000 -> 1000
    # Symbols that change a number's meaning become words BEFORE punctuation is
    # stripped, so "-5" can't score as "5", "20%" as "20", or "1.5" as "15":
    text = re.sub(r"(?<![\w.])-(?=\d)", " minus ", text)  # -5 -> minus 5 (not 3-4)
    text = re.sub(r"(\d)\s*%", r"\1 percent", text)        # 20% -> 20 percent
    text = re.sub(r"(\d+)\.(\d+)",                         # 1.25 -> 1 point 2 5
                  lambda m: f"{m.group(1)} point {' '.join(m.group(2))}", text)
    text = re.sub(r"\b\d{1,3}\b", lambda m: _num_to_words(int(m.group())), text)
    text = re.sub(r"[^\w\s']", " ", text)               # drop punctuation
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def score(reference: str, hypothesis: str) -> dict:
    """WER for one clip.

    A reference with no words (a silence-only clip) has no defined WER: we
    report wer=None and count every hypothesis word as false speech instead.
    """
    import jiwer

    ref, hyp = normalise(reference), normalise(hypothesis)
    n_ref, n_hyp = len(ref.split()), len(hyp.split())
    if n_ref == 0:
        return {"wer": None, "substitutions": 0, "deletions": 0, "insertions": n_hyp,
                "ref_words": 0, "false_speech": n_hyp, "status": "ok"}
    if n_hyp == 0:
        return {"wer": 100.0, "substitutions": 0, "deletions": n_ref, "insertions": 0,
                "ref_words": n_ref, "false_speech": 0, "status": "ok"}
    out = jiwer.process_words(ref, hyp)
    return {
        "wer": round(out.wer * 100, 2),
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "ref_words": n_ref,
        "false_speech": 0,
        "status": "ok",
    }


class SpellingList:
    """Opt-in spelling equivalences for a SECOND, spelling-adjusted score.

    File format: one word per line with its spellings, separated by spaces
    ("recognise recognize"); blank lines and # comments ignored. Matching is
    whole-word only, after the usual normalisation, applied identically to the
    reference and the transcript. Nothing else is rewritten: "were" and "are"
    stay different. `fingerprint` identifies the exact list, so results made
    with a changed list can't pass for the frozen one.
    """

    def __init__(self, path: str | Path):
        import hashlib

        self.path = Path(path)
        raw = self.path.read_text(encoding="utf-8")
        self.canon: dict[str, str] = {}
        line_of: dict[str, int] = {}
        for n, line in enumerate(raw.splitlines(), 1):
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            words = line.lower().split()
            if len(words) < 2:
                raise ValueError(f"{self.path.name} line {n}: give at least two spellings")
            for w in words:
                if not re.fullmatch(r"[\w']+", w):
                    raise ValueError(f"{self.path.name} line {n}: '{w}' is not a single word")
                if w in line_of and line_of[w] != n:
                    # any word on two lines would chain them ("color colour" +
                    # "color hue" would make hue = colour)
                    raise ValueError(f"{self.path.name} line {n}: '{w}' is already in another line "
                                     f"(line {line_of[w]})")
                line_of[w] = n
                self.canon[w] = words[0]
        self.fingerprint = hashlib.sha256(raw.encode()).hexdigest()[:12]

    def apply(self, normalised: str) -> str:
        return " ".join(self.canon.get(w, w) for w in normalised.split())


def spelling_errors(reference: str, hypothesis: str, spelling: "SpellingList") -> int:
    """Word errors (sub + del + ins) after mapping equivalent spellings."""
    import jiwer

    ref = spelling.apply(normalise(reference))
    hyp = spelling.apply(normalise(hypothesis))
    if not ref.split():
        return 0
    if not hyp.split():
        return len(ref.split())
    out = jiwer.process_words(ref, hyp)
    return out.substitutions + out.deletions + out.insertions


def _count_phrase(text: str, phrase: str) -> int:
    """Whole-phrase occurrences in normalised text ('legon legon' counts 2)."""
    return len(re.findall(r"(?<!\S)" + re.escape(phrase) + r"(?!\S)", text))


def _occurrences(words: list[str], phrase: list[str]) -> list[int]:
    """Start positions of a phrase in a word list ('legon legon' -> [0, 1])."""
    n = len(phrase)
    return [i for i in range(len(words) - n + 1) if words[i:i + n] == phrase]


def term_counts(reference: str, hypothesis: str, terms: list[str]) -> dict:
    """Glossary scores for one clip, decided by POSITION, not by counting.

    The transcript is aligned to the reference word by word (as for WER).
    A glossary term in the transcript counts as right only if it lines up
    with the same term at the same place in the reference. So "Kokrobitey"
    dropped where it was said and inserted elsewhere scores one miss AND one
    wrong insertion, instead of cancelling out.

    hits/total: spoken glossary terms that came out right / spoken in total
    false:      glossary terms in the transcript that don't line up with the
                same term in the reference (including terms never said)

    Terms match as whole phrases after the same normalisation as WER. Use a
    glossary frozen BEFORE reading the reference transcripts.
    """
    ref, hyp = normalise(reference).split(), normalise(hypothesis).split()
    # hyp position -> ref position, only where the words are identical
    to_ref = {}
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                to_ref[j1 + k] = i1 + k
    hits = total = false = 0
    for term in dict.fromkeys(t for t in terms if t.strip()):
        phrase = normalise(term).split()
        if not phrase:
            continue
        ref_starts = set(_occurrences(ref, phrase))
        total += len(ref_starts)
        for j in _occurrences(hyp, phrase):
            mapped = [to_ref.get(j + k) for k in range(len(phrase))]
            aligned = (mapped[0] in ref_starts and
                       all(m is not None and m == mapped[0] + k for k, m in enumerate(mapped)))
            if aligned:
                hits += 1
            else:
                false += 1
    return {"term_hits": hits, "term_total": total, "term_false": false}


def term_hits(reference: str, hypothesis: str, terms: list[str]) -> tuple[int, int]:
    c = term_counts(reference, hypothesis, terms)
    return c["term_hits"], c["term_total"]


class PairingError(ValueError):
    """A reference can't be matched to exactly one transcript."""


NO_SPEECH_LABEL = "[no speech detected]"
NO_TEXT_LABEL = "[no text returned by the model]"
OUR_LABELS = (NO_SPEECH_LABEL, NO_TEXT_LABEL)


def load_hypothesis_text(path: Path) -> str:
    """The transcript text to score.

    JSON (preferred) holds the exact transcript; a "no_speech" result scores
    as empty text. A .txt file has timestamps, speaker labels and the
    no-speech label stripped, so the tool's own markup is never counted as
    hallucinated words.
    """
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        # Score the words actually in the file. A status never hides them:
        # a reviewed transcript may keep an old status but contain words.
        if "text" in data:
            return data["text"]
        return " ".join(seg.get("text", "") for seg in data.get("segments", []))
    text = path.read_text(encoding="utf-8")
    text = SKIP_RE.sub(" ", text)
    return "" if text.strip() in OUR_LABELS else text


def _candidates(clip_id: str, hyps_dir: Path) -> dict[str, Path]:
    """Every transcript that could belong to clip_id, keyed by output name.

    'lecture' matches lecture.json/.txt and lecture_<audio ext>.json/.txt
    (made when two inputs shared the name), never lecture_long.json.
    """
    from .cli import AUDIO_EXT
    names = [clip_id] + [f"{clip_id}_{e.lstrip('.')}" for e in sorted(AUDIO_EXT)]
    found = {}
    for name in names:
        for ext in (".json", ".txt"):  # JSON preferred over TXT for the same name
            f = hyps_dir / f"{name}{ext}"
            if f.exists() and name not in found:
                found[name] = f
    return found


def pairs_from_dirs(refs_dir: str | Path, hyps_dir: str | Path) -> list[tuple[str, Path, Optional[Path]]]:
    """(clip_id, reference, transcript or None) for every reference.

    Raises PairingError if a reference could match more than one transcript
    (e.g. lecture_wav and lecture_mp3): the scorer refuses to guess.
    """
    refs_dir, hyps_dir = Path(refs_dir), Path(hyps_dir)
    pairs, ambiguous = [], []
    for ref in sorted(refs_dir.glob("*.txt")):
        found = _candidates(ref.stem, hyps_dir) if hyps_dir.is_dir() else {}
        if len(found) > 1:
            ambiguous.append(f"{ref.name} -> {', '.join(sorted(found))}")
            continue
        pairs.append((ref.stem, ref, next(iter(found.values()), None)))
    if ambiguous:
        raise PairingError("more than one transcript could match these references; "
                           "use a manifest (clip_id,reference,transcript):\n  "
                           + "\n  ".join(ambiguous))
    return pairs


def read_manifest(path: str | Path) -> list[dict]:
    """CSV with a header row: clip_id, audio, reference (and optionally
    transcript). Relative paths are relative to the manifest file."""
    path = Path(path)
    base = path.parent
    rows, seen = [], set()
    with path.open(newline="", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f), 2):
            cid = (row.get("clip_id") or "").strip()
            if not cid:
                raise PairingError(f"{path.name} line {i}: empty clip_id")
            if cid in seen:
                raise PairingError(f"{path.name} line {i}: clip_id '{cid}' appears twice")
            seen.add(cid)
            out = {"clip_id": cid}
            for col in ("audio", "reference", "transcript"):
                v = (row.get(col) or "").strip()
                out[col] = (base / v) if v else None
            if out["reference"] is None:
                raise PairingError(f"{path.name} line {i}: no reference for '{cid}'")
            rows.append(out)
    if not rows:
        raise PairingError(f"{path.name} has no clips")
    return rows


def score_pairs(pairs, terms: Optional[list[str]] = None,
                spelling: Optional[SpellingList] = None) -> list[dict]:
    """Score (clip_id, reference_path, transcript_path or None) triples.

    Every reference counts. A clip with no transcript is NOT skipped: it is
    scored as if nothing was transcribed (all words deleted) and flagged
    "missing", so a model can't look better by failing on hard clips.
    """
    rows = []
    for clip_id, ref, hyp in pairs:
        ref_text = Path(ref).read_text(encoding="utf-8")
        if hyp is None or not Path(hyp).exists():
            hyp_text = ""
            r = score(ref_text, hyp_text)
            r["status"] = "missing"
            print(f"  ! no transcript for {clip_id}: counted as 100% deleted")
        else:
            hyp_text = load_hypothesis_text(hyp)
            r = score(ref_text, hyp_text)
        r.update(term_counts(ref_text, hyp_text, terms or []))
        if spelling is not None and r["ref_words"]:
            r["spelling_errors"] = spelling_errors(ref_text, hyp_text, spelling)
            r["wer_spelling"] = round(100 * r["spelling_errors"] / r["ref_words"], 2)
        rows.append({"file": clip_id, **r})
    if rows:
        total_ref = sum(r["ref_words"] for r in rows)
        errors = sum(r["substitutions"] + r["deletions"] + r["insertions"]
                     for r in rows if r["ref_words"] > 0)
        rows.append({"file": "ALL",
                     "wer": round(errors / total_ref * 100, 2) if total_ref else None,
                     "substitutions": sum(r["substitutions"] for r in rows),
                     "deletions": sum(r["deletions"] for r in rows),
                     "insertions": sum(r["insertions"] for r in rows if r["ref_words"] > 0),
                     "ref_words": total_ref,
                     "false_speech": sum(r["false_speech"] for r in rows),
                     "missing": sum(1 for r in rows if r["status"] == "missing"),
                     "term_hits": sum(r["term_hits"] for r in rows),
                     "term_total": sum(r["term_total"] for r in rows),
                     "term_false": sum(r["term_false"] for r in rows),
                     **({"spelling_errors": sum(r.get("spelling_errors", 0) for r in rows),
                         "wer_spelling": round(100 * sum(r.get("spelling_errors", 0) for r in rows)
                                               / total_ref, 2) if total_ref else None}
                        if spelling is not None else {}),
                     "status": "ok"})
    return rows


def score_dirs(refs_dir: str | Path, hyps_dir: str | Path,
               terms: Optional[list[str]] = None,
               spelling: Optional[SpellingList] = None) -> list[dict]:
    return score_pairs(pairs_from_dirs(refs_dir, hyps_dir), terms, spelling)


def term_acc(r: dict) -> Optional[float]:
    return round(100 * r["term_hits"] / r["term_total"], 1) if r.get("term_total") else None


def print_table(rows: list[dict], title: str = "") -> None:
    if title:
        print(f"\n{title}")
    show_terms = any(r.get("term_total") or r.get("term_false") for r in rows)
    show_sp = any("wer_spelling" in r for r in rows)
    sp_h = f"{'WER spelling-adj.':>19}" if show_sp else ""
    terms_h = f"{'terms right':>13}{'wrongly added':>15}" if show_terms else ""
    print(f"{'clip':<24}{'WER %':>8}{sp_h}{'sub':>6}{'del':>6}{'ins':>6}{'words':>8}{terms_h}  note")
    for r in rows:
        wer = "n/a" if r["wer"] is None else f"{r['wer']:.2f}"
        terms = ""
        if show_terms:
            right = f"{r['term_hits']}/{r['term_total']}" if r.get("term_total") else "-"
            terms = f"{right:>13}{r.get('term_false', 0):>15}"
        note = []
        if r.get("status") == "missing":
            note.append("MISSING transcript")
        if r.get("missing"):
            note.append(f"{r['missing']} missing")
        if r.get("false_speech"):
            note.append(f"{r['false_speech']} words in silence")
        sp = ""
        if show_sp:
            sp = "n/a" if r.get("wer_spelling") is None else f"{r['wer_spelling']:.2f}"
            sp = f"{sp:>19}"
        print(f"{r['file']:<24}{wer:>8}{sp}{r['substitutions']:>6}"
              f"{r['deletions']:>6}{r['insertions']:>6}{r['ref_words']:>8}{terms}  {', '.join(note)}")


LOG_HEADER = ["date", "model", "settings", "clip", "wer", "sub", "del", "ins", "ref_words",
              "false_speech", "term_hits", "term_total", "term_accuracy", "term_false",
              "wer_spelling", "spelling_list", "status", "correction_minutes"]


def append_log(rows: list[dict], log_path: str | Path, model: str, settings: str = "",
               spelling_fingerprint: str = "") -> Path:
    """Keep every run in one CSV so progress over time stays visible.

    correction_minutes is left blank: fill it in by hand after reviewing a
    transcript (how long it took to make it usable). That is the number users
    actually feel. A log written by an older version (different columns) is
    left alone and a new file is started next to it.
    """
    log_path = original = Path(log_path)
    n = 2
    while log_path.exists():  # never mix column layouts in one file
        with log_path.open(encoding="utf-8") as f:
            if f.readline().strip().split(",") == LOG_HEADER:
                break
        log_path = original.with_name(f"{original.stem}.v{n}{original.suffix}")
        n += 1
    if log_path != original:
        print(f"  note: {original.name} has older columns; writing to {log_path.name}")
    new = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_HEADER)
        stamp = datetime.now().isoformat(timespec="minutes")
        for r in rows:
            w.writerow([stamp, model, settings, r["file"], r["wer"], r["substitutions"],
                        r["deletions"], r["insertions"], r["ref_words"],
                        r.get("false_speech", 0), r.get("term_hits", 0), r.get("term_total", 0),
                        term_acc(r), r.get("term_false", 0), r.get("wer_spelling", ""),
                        spelling_fingerprint, r.get("status", "ok"), ""])
    return log_path
