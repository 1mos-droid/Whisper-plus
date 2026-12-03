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
import re
from datetime import datetime
from pathlib import Path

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


TIMESTAMP_RE = re.compile(r"\[\d{2}:\d{2}:\d{2}\]\s*")
SPEAKER_RE = re.compile(r"^\s*speaker \d+:\s*", re.IGNORECASE | re.MULTILINE)


def normalise(text: str) -> str:
    text = TIMESTAMP_RE.sub("", text)   # strip our own [00:01:23] stamps
    text = SPEAKER_RE.sub("", text)     # and "Speaker 1:" labels
    text = text.lower().replace("’", "'")
    text = re.sub(r"(\d),(\d)", r"\1\2", text)          # 1,000 -> 1000
    text = re.sub(r"\b\d{1,3}\b", lambda m: _num_to_words(int(m.group())), text)
    text = re.sub(r"[^\w\s']", " ", text)               # drop punctuation
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def score(reference: str, hypothesis: str) -> dict:
    import jiwer

    ref, hyp = normalise(reference), normalise(hypothesis)
    out = jiwer.process_words(ref, hyp)
    return {
        "wer": round(out.wer * 100, 2),
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "ref_words": len(ref.split()),
    }


def find_hypothesis(stem: str, hyps_dir: Path):
    """Exact name first (sermon.txt), then sermon.<something>.txt.

    A plain prefix match is wrong: 'convo' would also match 'convo_long.txt'.
    """
    exact = hyps_dir / f"{stem}.txt"
    if exact.exists():
        return exact
    dotted = sorted(hyps_dir.glob(f"{stem}.*.txt"))
    return dotted[0] if dotted else None


def score_dirs(refs_dir: str | Path, hyps_dir: str | Path) -> list[dict]:
    """Pair every refs/<name>.txt with the hypothesis whose name starts with <name>."""
    refs_dir, hyps_dir = Path(refs_dir), Path(hyps_dir)
    rows = []
    for ref in sorted(refs_dir.glob("*.txt")):
        hyp = find_hypothesis(ref.stem, hyps_dir)
        if hyp is None:
            print(f"  ! no hypothesis for {ref.name}")
            continue
        r = score(ref.read_text(encoding="utf-8"), hyp.read_text(encoding="utf-8"))
        rows.append({"file": ref.stem, **r})
    if rows:
        total_ref = sum(r["ref_words"] for r in rows)
        errors = sum(r["substitutions"] + r["deletions"] + r["insertions"] for r in rows)
        rows.append({"file": "ALL", "wer": round(errors / total_ref * 100, 2),
                     "substitutions": sum(r["substitutions"] for r in rows),
                     "deletions": sum(r["deletions"] for r in rows),
                     "insertions": sum(r["insertions"] for r in rows),
                     "ref_words": total_ref})
    return rows


def print_table(rows: list[dict], title: str = "") -> None:
    if title:
        print(f"\n{title}")
    print(f"{'file':<24}{'WER %':>8}{'sub':>6}{'del':>6}{'ins':>6}{'words':>8}")
    for r in rows:
        print(f"{r['file']:<24}{r['wer']:>8.2f}{r['substitutions']:>6}"
              f"{r['deletions']:>6}{r['insertions']:>6}{r['ref_words']:>8}")


def append_log(rows: list[dict], log_path: str | Path, model: str, settings: str = "") -> None:
    """Keep every run in one CSV so progress over time stays visible."""
    log_path = Path(log_path)
    new = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "model", "settings", "file", "wer", "sub", "del", "ins", "ref_words"])
        stamp = datetime.now().isoformat(timespec="minutes")
        for r in rows:
            w.writerow([stamp, model, settings, r["file"], r["wer"], r["substitutions"],
                        r["deletions"], r["insertions"], r["ref_words"]])
