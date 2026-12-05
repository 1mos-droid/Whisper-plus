"""Command line interface.

    whisperplus transcribe talk.mp3 --diarize --formats txt,srt
    whisperplus eval --refs bench/refs --hyps outputs
    whisperplus benchmark --audio bench/audio --refs bench/refs \\
        --models whisper-large-v3-onnx,parakeet-onnx
    whisperplus review outputs/lecture.json --audio lecture.mp3 --glossary course.txt
    whisperplus live-replay lecture.mp3 --reference lecture.txt --offline outputs/lecture.json
    whisperplus doctor

Batch rules: every input and setting is checked BEFORE any model loads; each
input gets a unique output name; existing outputs are never overwritten
without --overwrite; one bad file doesn't stop the rest, and the exit code is
non-zero if any file failed.
"""
from __future__ import annotations

import gc
import os
import sys
from datetime import datetime
from pathlib import Path

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".wma", ".amr",
             ".mp4", ".mkv", ".webm", ".mov"}
FORMATS = ("txt", "srt", "vtt", "json")


class UsageError(Exception):
    pass


def expand_inputs(inputs: list[str]) -> list[Path]:
    files, missing = [], []
    for i in inputs:
        p = Path(i)
        if p.is_dir():
            found = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXT)
            if not found:
                missing.append(f"{i} (folder has no audio files)")
            files += found
        elif p.is_file():
            files.append(p)
        else:
            missing.append(i)
    if missing:
        raise UsageError("not found: " + ", ".join(missing))
    if not files:
        raise UsageError("no input files")
    seen, unique = set(), []
    for f in files:  # the same file given twice is transcribed once
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(f)
    return unique


def output_names(files: list[Path]) -> dict[Path, str]:
    """A unique output stem per input.

    talk.wav and talk.mp3 -> talk_wav, talk_mp3; a/talk.wav and b/talk.wav
    -> a_talk_wav, b_talk_wav. Inputs with unique stems keep the plain stem.
    """
    by_stem: dict[str, list[Path]] = {}
    for f in files:
        by_stem.setdefault(f.stem, []).append(f)
    names = {}
    for stem, group in by_stem.items():
        if len(group) == 1:
            names[group[0]] = stem
            continue
        with_ext = {f: f"{stem}_{f.suffix.lstrip('.').lower()}" for f in group}
        if len(set(with_ext.values())) == len(group):
            names.update(with_ext)
        else:
            for f in group:
                names[f] = f"{f.parent.name}_{with_ext[f]}"
    taken: set[str] = set()
    for f in files:  # last resort: number anything still clashing
        n, base, i = names[f], names[f], 2
        while n in taken:
            n, i = f"{base}_{i}", i + 1
        names[f] = n
        taken.add(n)
    return names


def parse_formats(text: str) -> list[str]:
    formats = [f.strip().lower() for f in text.split(",") if f.strip()]
    if not formats:
        raise UsageError("--formats is empty; choose from " + ", ".join(FORMATS))
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        raise UsageError(f"unknown format(s) {', '.join(bad)}; choose from {', '.join(FORMATS)}")
    return list(dict.fromkeys(formats))


def check_overwrite(names: dict[Path, str], out: Path, formats: list[str], overwrite: bool) -> None:
    if overwrite:
        return
    existing = [out / f"{n}.{fmt}" for n in names.values() for fmt in formats
                if (out / f"{n}.{fmt}").exists()]
    if existing:
        shown = ", ".join(p.name for p in existing[:5]) + (" ..." if len(existing) > 5 else "")
        raise UsageError(f"{len(existing)} output file(s) already exist in {out} ({shown}). "
                         "Use --overwrite, or choose a new --out folder.")


def _vocab(path: str | None) -> list[str]:
    from .vocab import load
    if path and not Path(path).is_file():
        raise UsageError(f"vocab file not found: {path}")
    return load(path)


def _config(a):
    from .pipeline import Config
    return Config(model=a.model, device=a.device, language=a.language or None,
                  batch_size=a.batch_size, vad_threshold=a.vad_threshold,
                  max_chunk_s=a.max_chunk, diarize=a.diarize,
                  diarize_engine=a.diarize_engine, diarize_threshold=a.diarize_threshold,
                  hf_token=a.hf_token or os.environ.get("HF_TOKEN"),
                  num_speakers=a.num_speakers, min_speakers=a.min_speakers,
                  max_speakers=a.max_speakers, cleanup=a.cleanup,
                  cleanup_backend=a.cleanup_backend, cleanup_model=a.cleanup_model,
                  vocab=_vocab(a.vocab), vocab_boost=a.vocab_boost, keep_temp=a.keep_temp,
                  skip_check_threshold=a.skip_check_threshold)


def _preflight_config(a):
    from .asr import resolve
    try:
        resolve(a.model)
    except ValueError as e:
        raise UsageError(str(e))
    cfg = _config(a)
    problems = cfg.validate()
    if problems:
        raise UsageError("invalid settings:\n  - " + "\n  - ".join(problems))
    for note in cfg.notes():
        print(f"note: {note}")
    return cfg


def _add_pipeline_args(p):
    p.add_argument("--model", default="parakeet-onnx", help="see whisperplus/asr.py for names")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--language", default="en", help="e.g. en; empty string = auto-detect")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--vad-threshold", type=float, default=0.5)
    p.add_argument("--max-chunk", type=float, default=25.0, help="max seconds per chunk (1-30)")
    p.add_argument("--skip-check-threshold", type=float, default=None,
                   help="list left-out stretches where a lenient detector hears speech; "
                        "default: half of --vad-threshold; 0 = off")
    p.add_argument("--diarize", action="store_true", help="label who spoke when")
    p.add_argument("--diarize-engine", default="onnx", choices=["onnx", "pyannote"],
                   help="onnx: no account needed; pyannote: needs HF_TOKEN")
    p.add_argument("--diarize-threshold", type=float, default=0.5,
                   help="onnx engine: lower finds more speakers")
    p.add_argument("--hf-token", default=None, help="prefer the HF_TOKEN environment variable")
    p.add_argument("--num-speakers", type=int)
    p.add_argument("--min-speakers", type=int)
    p.add_argument("--max-speakers", type=int)
    p.add_argument("--cleanup", action="store_true",
                   help="LLM punctuation/case/vocabulary cleanup (never changes words)")
    p.add_argument("--cleanup-backend", default="transformers", choices=["transformers", "ollama"])
    p.add_argument("--cleanup-model", default=None)
    p.add_argument("--vocab", default=None, help="text file, one term per line")
    p.add_argument("--vocab-boost", type=float, default=3.0,
                   help="how hard parakeet-onnx is pushed towards vocab terms (0 = off)")
    p.add_argument("--keep-temp", action="store_true", help="keep the converted WAV files")


def _free_gpu():
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def run_batch(tr, files: list[Path], names: dict[Path, str], out: Path, formats: list[str]):
    """Transcribe each file independently. Returns (written, failed)."""
    from .outputs import write_all

    written, failed = [], []
    for i, f in enumerate(files, 1):
        print(f"\n--- [{i}/{len(files)}] {f}")
        try:
            t = tr.transcribe(f)
            paths = write_all(t, out, formats, name=names[f])
        except KeyboardInterrupt:
            raise
        except Exception as e:  # keep going with the other files
            print(f"[x] FAILED {f.name}: {e}")
            failed.append((f, str(e)))
            continue
        extra = "" if t.status == "ok" else f" [{t.status}]"
        for w in t.warnings:
            print(f"[!] {w}")
        speed = f" ({t.timings['rtfx']}x real time)" if t.timings.get("rtfx") else ""
        print(f"[8/8] wrote {', '.join(p.name for p in paths)}{extra}{speed}")
        written.append((f, t))
    return written, failed


def _summary(written, failed) -> int:
    no_text = sum(1 for _, t in written if t.status == "no_text_returned")
    extra = f" ({no_text} with no text returned)" if no_text else ""
    print(f"\n=== {len(written)} transcribed{extra}, {len(failed)} failed ===")
    for f, t in written:
        if t.status != "ok":
            print(f"  {t.status:<16} {f}")
    for f, err in failed:
        print(f"  {'FAILED':<16} {f}: {err}")
    return 1 if failed else 0


def cmd_transcribe(a) -> int:
    from .pipeline import Transcriber

    files = expand_inputs(a.inputs)
    formats = parse_formats(a.formats)
    out = Path(a.out)
    names = output_names(files)
    check_overwrite(names, out, formats, a.overwrite)
    cfg = _preflight_config(a)
    tr = Transcriber(cfg)  # models load only after everything above passed
    return _summary(*run_batch(tr, files, names, out, formats))


def _terms(a) -> list[str]:
    """Glossary for term accuracy: --terms, else the --vocab file."""
    path = getattr(a, "terms", None) or getattr(a, "vocab", None)
    return _vocab(path) if path else []


def _spelling(a):
    """The opt-in spelling list, or None."""
    from .evaluate import SpellingList
    path = getattr(a, "spelling", None)
    if not path:
        return None
    if not Path(path).is_file():
        raise UsageError(f"spelling list not found: {path}")
    try:
        sp = SpellingList(path)
    except ValueError as e:
        raise UsageError(str(e))
    print(f"spelling list {Path(path).name}: {len(sp.canon)} spellings, fingerprint {sp.fingerprint}")
    return sp


def cmd_eval(a) -> int:
    from .evaluate import (PairingError, append_log, pairs_from_dirs, print_table,
                           read_manifest, score_pairs)

    try:
        if a.manifest:
            pairs = [(r["clip_id"], r["reference"], r["transcript"]) for r in read_manifest(a.manifest)]
        else:
            if not a.refs or not a.hyps:
                raise UsageError("give --refs and --hyps, or --manifest")
            pairs = pairs_from_dirs(a.refs, a.hyps)
    except PairingError as e:
        raise UsageError(str(e))
    sp = _spelling(a)
    rows = score_pairs(pairs, _terms(a), sp)
    print_table(rows)
    if a.log and rows:
        append_log(rows, a.log, a.model_name or (Path(a.hyps).name if a.hyps else "manifest"),
                   spelling_fingerprint=sp.fingerprint if sp else "")
    return 1 if any(r.get("status") == "missing" for r in rows) else 0


def benchmark_clips(a) -> list[tuple[str, Path | None, Path]]:
    """(clip_id, audio or None, reference) for every reference, decided BEFORE
    any model runs. Clip IDs come from a manifest, or from audio file names;
    two audio files with the same name (lecture.wav, lecture.mp3) are an
    error, because it would be unclear which one the reference describes."""
    from .evaluate import PairingError, read_manifest

    if a.manifest:
        try:
            rows = read_manifest(a.manifest)
        except PairingError as e:
            raise UsageError(str(e))
        clips = []
        for r in rows:
            if r["audio"] is None or not r["audio"].is_file():
                raise UsageError(f"manifest clip '{r['clip_id']}': audio not found: {r['audio']}")
            if not r["reference"].is_file():
                raise UsageError(f"manifest clip '{r['clip_id']}': reference not found: {r['reference']}")
            clips.append((r["clip_id"], r["audio"], r["reference"]))
        return clips
    if not a.audio or not a.refs:
        raise UsageError("give --audio and --refs, or --manifest")
    files = expand_inputs([a.audio])
    by_id: dict[str, list[Path]] = {}
    for f in files:
        by_id.setdefault(f.stem, []).append(f)
    dupes = {k: v for k, v in by_id.items() if len(v) > 1}
    if dupes:
        raise UsageError("several audio files share a clip name: "
                         + "; ".join(f"{k}: {', '.join(p.name for p in v)}" for k, v in dupes.items())
                         + ". Rename them or use --manifest.")
    refs = sorted(Path(a.refs).glob("*.txt"))
    if not refs:
        raise UsageError(f"no reference .txt files in {a.refs}")
    ref_ids = {r.stem for r in refs}
    for cid in sorted(set(by_id) - ref_ids):
        print(f"note: {by_id[cid][0].name} has no reference and won't be scored")
    return [(r.stem, by_id[r.stem][0] if r.stem in by_id else None, r) for r in refs]


def cmd_benchmark(a) -> int:
    """Run every model on the benchmark audio, score each, log everything.

    Each run writes into a fresh timestamped folder, so transcripts left over
    from an earlier run can never be scored by mistake. Transcripts are scored
    from their JSON, matched to references by clip ID.
    """
    from .evaluate import append_log, print_table, score_pairs, term_acc
    from .pipeline import Transcriber

    clips = benchmark_clips(a)
    sp = _spelling(a)
    files = [audio for _, audio, _ in clips if audio is not None]
    names = {audio: cid for cid, audio, _ in clips if audio is not None}
    for cid, audio, _ in clips:
        if audio is None:
            print(f"note: reference {cid}.txt has no audio: it will count as MISSING")
    terms = _terms(a)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    if not models:
        raise UsageError("--models is empty")
    for m in models:  # check every model name before spending time on any
        a.model = m
        _preflight_config(a)
    if any(m.startswith("whisper") for m in models):
        print("note: Whisper models here run INSIDE this pipeline (our VAD and chunking), "
              "so their scores are not 'stock Whisper'")
    run_dir = Path(a.out) / datetime.now().strftime("run-%Y%m%d-%H%M%S")
    print(f"outputs: {run_dir}")
    summary, code = [], 0
    for m in models:
        a.model = m
        print(f"\n===== {m} =====")
        hyp_dir = run_dir / m.replace("/", "_").replace(":", "_")
        try:
            tr = Transcriber(_config(a))
        except Exception as e:
            print(f"[x] could not load {m}: {e}")
            code = 1
            continue
        _, failed = run_batch(tr, files, names, hyp_dir, ["txt", "json"])
        pairs = [(cid, ref, hyp_dir / f"{cid}.json" if audio is not None else None)
                 for cid, audio, ref in clips]
        rows = score_pairs(pairs, terms, sp)
        print_table(rows, f"Results for {m}")
        settings = f"diarize={a.diarize} cleanup={a.cleanup} vocab={bool(a.vocab)}"
        append_log(rows, a.log, m, settings=settings, spelling_fingerprint=sp.fingerprint if sp else "")
        if rows:
            summary.append((m, rows[-1]))
        code |= 1 if failed else 0
        del tr
        _free_gpu()
    print("\n===== summary (lower WER is better; higher term accuracy is better) =====")
    for m, r in sorted(summary, key=lambda x: (x[1]["wer"] is None, x[1]["wer"] or 0)):
        wer = "n/a" if r["wer"] is None else f"{r['wer']:.2f}%"
        ta = term_acc(r)
        ta = (f"   terms right {r['term_hits']}/{r['term_total']} ({ta}%), "
              f"wrongly added {r.get('term_false', 0)}") if ta is not None or r.get("term_false") else ""
        miss = f"  ({r['missing']} clip(s) MISSING, counted as 100% wrong)" if r.get("missing") else ""
        spw = f"   spelling-adjusted {r['wer_spelling']:.2f}%" if r.get("wer_spelling") is not None else ""
        print(f"{m:<32}{wer:>8}{spw}{ta}{miss}")
    return code


def cmd_review(a) -> int:
    """Open the review page for one transcript."""
    from .review import ReviewSession
    from .review_server import serve

    t = Path(a.transcript)
    if not t.is_file() or t.suffix != ".json":
        raise UsageError("give the .json transcript (it holds the word timings)")
    if a.audio and not Path(a.audio).is_file():
        raise UsageError(f"audio not found: {a.audio}")
    if not a.audio:
        print("note: no --audio given; you can read and correct, but not listen")
    session = ReviewSession(t, a.audio, a.glossary)
    serve(session, port=a.port, open_browser=not a.no_browser)
    return 0


def cmd_doctor(a) -> int:
    """Check the things that most often break a first run."""
    import importlib
    import platform
    import shutil
    import subprocess

    ok = True

    def line(good, label, detail=""):
        nonlocal ok
        if good is False:
            ok = False
        mark = {True: "ok", False: "XX", None: "--"}[good]
        print(f"[{mark}] {label}{': ' + detail if detail else ''}")

    line(sys.version_info >= (3, 10), "python", platform.python_version())
    ff = shutil.which("ffmpeg")
    ver = subprocess.run([ff, "-version"], capture_output=True, text=True).stdout.split("\n")[0] if ff else ""
    line(bool(ff), "ffmpeg", ver or "not found: install it (apt install ffmpeg)")
    for mod, need in [("numpy", True), ("soundfile", True), ("torch", True), ("silero_vad", True),
                      ("sherpa_onnx", True), ("jiwer", True), ("nemo", False), ("qwen_asr", False),
                      ("faster_whisper", False), ("pyannote.audio", False), ("transformers", False)]:
        try:
            m = importlib.import_module(mod)
            line(True, mod, getattr(m, "__version__", "installed"))
        except Exception:
            line(False if need else None, mod, "MISSING" if need else "not installed (optional)")
    try:
        import torch
        cuda = torch.cuda.is_available()
        line(True if cuda else None, "GPU",
             torch.cuda.get_device_name(0) if cuda else "none (the ONNX models still work)")
    except Exception:
        pass
    from .downloads import MODELS, cache_dir, is_complete
    d = cache_dir()
    free_gb = shutil.disk_usage(d).free / 1e9
    line(free_gb > 3, "disk free at model cache", f"{free_gb:.1f} GB in {d}")
    for name in MODELS:
        done = is_complete(name)
        line(True if done else None, f"model {name}",
             "downloaded" if done else "downloads on first use")
    print("\nall required checks passed" if ok else "\nsome required checks FAILED")
    return 0 if ok else 1


def cmd_live_replay(a) -> int:
    """Replay one recording at real speed through the live path and time it."""
    import json
    import tempfile

    from .audio import normalise
    from .evaluate import load_hypothesis_text, score
    from .live import LiveConfig, LiveReplay

    src = Path(a.input)
    if not src.is_file():
        raise UsageError(f"no such file: {src}")
    for label, path in (("reference", a.reference), ("offline transcript", a.offline)):
        if path and not Path(path).is_file():
            raise UsageError(f"{label} not found: {path}")
    if a.offline and not a.reference:
        raise UsageError("--offline needs --reference: both transcripts are scored against it")
    cfg = LiveConfig(model=a.model, device=a.device, vad_threshold=a.vad_threshold,
                     min_silence_ms=a.min_silence_ms, max_span_s=a.max_span, speed=a.speed,
                     vocab=_vocab(a.vocab), vocab_boost=a.vocab_boost)
    bad = cfg.validate()
    if bad:
        raise UsageError("; ".join(bad))
    out, name = Path(a.out), a.name or src.stem
    targets = [out / f"{name}.live.{ext}" for ext in ("wav", "txt", "jsonl", "summary.json")]
    if not a.overwrite and any(t.exists() for t in targets):
        raise UsageError(f"{name}.live.* already exists in {out}; pass --overwrite to replace it")

    with tempfile.TemporaryDirectory(prefix="wp_live_") as tmp:
        wav = normalise(src, tmp)  # before the clock starts: decoding the file isn't "live" work
        print(f"loading {cfg.model} (cold start, timed separately) ...")
        live = LiveReplay(cfg)
        print(f"cold start {live.cold_start['total_s']:.1f}s; replaying {src.name} at {cfg.speed:g}x")
        summary = live.run(wav, out, name)
    summary["source"] = str(src)
    summary["cold_start"] = live.cold_start
    if a.reference:
        ref = Path(a.reference).read_text(encoding="utf-8")
        live_text = Path(summary["text_path"]).read_text(encoding="utf-8")
        summary["wer_live"] = score(ref, live_text)
        if a.offline:
            summary["wer_offline"] = score(ref, load_hypothesis_text(Path(a.offline)))
            summary["offline_path"] = str(a.offline)
    path = out / f"{name}.live.summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print_live_summary(summary)
    print(f"\nwrote {path}")
    ok = summary["recording"]["identical"] and not summary["errors"]
    return 0 if ok else 1


def print_live_summary(s: dict) -> None:
    f = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    c = s["cold_start"]
    print(f"\ncold start      {c['total_s']:.2f}s  (VAD {c['vad_load_s']:.2f}, model {c['asr_load_s']:.2f}, "
          f"warm-up decode {c['warmup_decode_s']:.2f})")
    print(f"audio / wall    {s['audio_s']:.1f}s / {s['wall_s']:.1f}s   decode RTF {s['decode_rtf']:.3f}   "
          f"capture lag max {s['capture_lag_max_s']:.3f}s")
    print(f"phrases         {s['phrases']}  (forced cuts {s['forced_cuts']}, stale pause ends dropped {s['stale_pause_ends']}, "
          f"empty {s['empty_phrases']})")
    for key, label in (("latency", "speech end -> text"), ("pause_wait", "  pause detection"),
                       ("queue_wait", "  queue wait"), ("decode_s", "  decode")):
        st = s[key]
        print(f"{label:<20}median {f(st['median'])}s   p95 {f(st['p95'])}s   max {f(st['max'])}s")
    tr = s.get("queue_wait_trend")
    print(f"queue depth max {s['max_queue_depth']}" + (
        f"   queue wait median first/last third {tr['first_third_median']:.2f}/{tr['last_third_median']:.2f}s"
        if tr else ""))
    r = s["recording"]
    print(f"recording       {'IDENTICAL' if r['identical'] else 'MISMATCH'} to source "
          f"({r['recorded_samples']}/{r['source_samples']} samples, sha256 {r['recorded_sha256'][:12]}"
          f" vs {r['source_sha256'][:12]})" + (f"  error: {r['error']}" if r["error"] else ""))
    for key, label in (("wer_live", "live WER"), ("wer_offline", "offline WER")):
        if key in s:
            w = s[key]
            print(f"{label:<16}{f(w['wer'])}%  (sub {w['substitutions']}, del {w['deletions']}, "
                  f"ins {w['insertions']}, {w['ref_words']} ref words)")
    for e in s["errors"]:
        print(f"ERROR {e}")


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="whisperplus", description="Free transcription pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("transcribe", help="transcribe audio/video files or folders")
    t.add_argument("inputs", nargs="+")
    t.add_argument("--out", default="outputs")
    t.add_argument("--formats", default="txt,srt,vtt,json")
    t.add_argument("--overwrite", action="store_true", help="replace existing output files")
    _add_pipeline_args(t)
    t.set_defaults(func=cmd_transcribe)

    e = sub.add_parser("eval", help="score transcripts against references")
    e.add_argument("--refs", help="folder of reference .txt files")
    e.add_argument("--hyps", help="folder of transcripts (.json preferred, .txt accepted)")
    e.add_argument("--manifest", help="CSV: clip_id,reference,transcript")
    e.add_argument("--terms", help="glossary file for name/term accuracy (freeze it first)")
    e.add_argument("--spelling", help="opt-in spelling equivalences (e.g. recognise recognize) for a "
                                      "second, spelling-adjusted score; ordinary WER is unchanged")
    e.add_argument("--log", default="results.csv")
    e.add_argument("--model-name", default=None)
    e.set_defaults(func=cmd_eval)

    b = sub.add_parser("benchmark", help="compare several models on your benchmark")
    b.add_argument("--audio", help="folder of benchmark audio")
    b.add_argument("--refs", help="folder of reference .txt files (same names as the audio)")
    b.add_argument("--manifest", help="CSV: clip_id,audio,reference (instead of --audio/--refs)")
    b.add_argument("--terms", help="glossary for name/term accuracy (default: the --vocab file)")
    b.add_argument("--spelling", help="opt-in spelling equivalences for a second, spelling-adjusted score")
    b.add_argument("--models", default="whisper-large-v3-onnx,parakeet-onnx")
    b.add_argument("--out", default="bench_out")
    b.add_argument("--log", default="results.csv")
    _add_pipeline_args(b)
    b.set_defaults(func=cmd_benchmark)

    r = sub.add_parser("review", help="listen and correct a transcript in your browser (local only)")
    r.add_argument("transcript", help="the .json transcript")
    r.add_argument("--audio", help="the original recording, to listen while correcting")
    r.add_argument("--glossary", help="course glossary file; terms are added only when you tick the box")
    r.add_argument("--port", type=int, default=8765, help="0 = pick a free port")
    r.add_argument("--no-browser", action="store_true", help="don't open a browser window")
    r.set_defaults(func=cmd_review)

    lv = sub.add_parser("live-replay", help="replay a recording at real speed through the live path "
                                            "and log per-phrase timing (no microphone)")
    lv.add_argument("input", help="recording to replay")
    lv.add_argument("--out", default="live_out")
    lv.add_argument("--name", help="output name (default: the input's name)")
    lv.add_argument("--reference", help="reference transcript: score the live draft (strict WER)")
    lv.add_argument("--offline", help="offline transcript (.json) of the same recording, scored "
                                      "against the same reference for comparison")
    lv.add_argument("--model", default="parakeet-onnx")
    lv.add_argument("--device", default="cpu", choices=["auto", "cuda", "cpu"])
    lv.add_argument("--vad-threshold", type=float, default=0.5)
    lv.add_argument("--min-silence-ms", type=int, default=400, help="pause that ends a phrase")
    lv.add_argument("--max-span", type=float, default=10.0, help="longest phrase before a forced cut (s)")
    lv.add_argument("--speed", type=float, default=1.0, help="1 = real time (only change for testing)")
    lv.add_argument("--vocab", help="glossary as hotwords (decodes each phrase twice: slower)")
    lv.add_argument("--vocab-boost", type=float, default=3.0)
    lv.add_argument("--overwrite", action="store_true")
    lv.set_defaults(func=cmd_live_replay)

    d = sub.add_parser("doctor", help="check ffmpeg, packages, GPU, disk and models")
    d.set_defaults(func=cmd_doctor)

    a = ap.parse_args(argv)
    try:
        code = a.func(a)
    except UsageError as e:
        print(f"error: {e}", file=sys.stderr)
        code = 2
    sys.exit(code)


if __name__ == "__main__":
    main()
