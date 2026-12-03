"""Command line interface.

    whisperplus transcribe talk.mp3 --model parakeet --diarize --formats txt,srt
    whisperplus eval --refs bench/refs --hyps outputs
    whisperplus benchmark --audio bench/audio --refs bench/refs \\
        --models whisper-large-v3,parakeet,qwen3-asr
"""
from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".aac", ".mp4", ".mkv", ".webm"}


def _files(inputs: list[str]) -> list[Path]:
    out = []
    for i in inputs:
        p = Path(i)
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in AUDIO_EXT)
        else:
            out.append(p)
    return out


def _vocab(path: str | None) -> list[str]:
    if not path:
        return []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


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
                  vocab=_vocab(a.vocab))


def _add_pipeline_args(p):
    p.add_argument("--model", default="parakeet", help="see whisperplus/asr.py for names")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--language", default="en", help="e.g. en; empty string = auto-detect")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--vad-threshold", type=float, default=0.5)
    p.add_argument("--max-chunk", type=float, default=25.0, help="max seconds per chunk")
    p.add_argument("--diarize", action="store_true", help="label who spoke when")
    p.add_argument("--diarize-engine", default="onnx", choices=["onnx", "pyannote"],
                   help="onnx: no account needed; pyannote: needs HF_TOKEN")
    p.add_argument("--diarize-threshold", type=float, default=0.5,
                   help="onnx engine: lower finds more speakers")
    p.add_argument("--hf-token", default=None)
    p.add_argument("--num-speakers", type=int)
    p.add_argument("--min-speakers", type=int)
    p.add_argument("--max-speakers", type=int)
    p.add_argument("--cleanup", action="store_true", help="LLM punctuation/vocab cleanup")
    p.add_argument("--cleanup-backend", default="transformers", choices=["transformers", "ollama"])
    p.add_argument("--cleanup-model", default=None)
    p.add_argument("--vocab", default=None, help="text file, one term per line")


def cmd_transcribe(a):
    from .outputs import write_all
    from .pipeline import Transcriber

    tr = Transcriber(_config(a))
    formats = [f.strip() for f in a.formats.split(",") if f.strip()]
    for f in _files(a.inputs):
        t = tr.transcribe(f)
        paths = write_all(t, a.out, formats)
        print(f"[8/8] wrote {', '.join(p.name for p in paths)}  "
              f"({t.timings.get('rtfx')}x real time)\n")


def cmd_eval(a):
    from .evaluate import append_log, print_table, score_dirs

    rows = score_dirs(a.refs, a.hyps)
    print_table(rows)
    if a.log and rows:
        append_log(rows, a.log, a.model_name or Path(a.hyps).name)


def cmd_benchmark(a):
    """Run every model on the benchmark audio, score each, log everything."""
    from .evaluate import append_log, print_table, score_dirs
    from .outputs import write_all
    from .pipeline import Transcriber

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    summary = []
    for m in models:
        a.model = m
        print(f"\n===== {m} =====")
        tr = Transcriber(_config(a))
        hyp_dir = Path(a.out) / m.replace("/", "_").replace(":", "_")
        for f in _files([a.audio]):
            write_all(tr.transcribe(f), hyp_dir, ["txt", "json"])
        rows = score_dirs(a.refs, hyp_dir)
        print_table(rows, f"WER for {m}")
        append_log(rows, a.log, m, settings=f"diarize={a.diarize} cleanup={a.cleanup}")
        if rows:
            summary.append((m, rows[-1]["wer"]))
        del tr  # free GPU memory before loading the next model
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    print("\n===== summary (overall WER, lower is better) =====")
    for m, w in sorted(summary, key=lambda x: x[1]):
        print(f"{m:<32}{w:>7.2f}%")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="whisperplus", description="Better-than-Whisper transcription pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("transcribe", help="transcribe audio/video files or folders")
    t.add_argument("inputs", nargs="+")
    t.add_argument("--out", default="outputs")
    t.add_argument("--formats", default="txt,srt,vtt,json")
    _add_pipeline_args(t)
    t.set_defaults(func=cmd_transcribe)

    e = sub.add_parser("eval", help="score transcripts against references")
    e.add_argument("--refs", required=True)
    e.add_argument("--hyps", required=True)
    e.add_argument("--log", default="results.csv")
    e.add_argument("--model-name", default=None)
    e.set_defaults(func=cmd_eval)

    b = sub.add_parser("benchmark", help="compare several models on your benchmark")
    b.add_argument("--audio", required=True, help="folder of benchmark audio")
    b.add_argument("--refs", required=True, help="folder of reference .txt files")
    b.add_argument("--models", default="whisper-large-v3,parakeet")
    b.add_argument("--out", default="bench_out")
    b.add_argument("--log", default="results.csv")
    _add_pipeline_args(b)
    b.set_defaults(func=cmd_benchmark)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
