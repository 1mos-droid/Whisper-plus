"""Stage 4 - speech recognition backends.

Every backend has the same tiny interface:

    backend.transcribe(chunks) -> list[ChunkResult]   # one result per chunk

so the rest of the pipeline never cares which model is running. Adding a new
model = writing one more class with that method and registering its name.

Model names you can pass on the command line:
    parakeet            nvidia/parakeet-tdt-0.6b-v2   (English, fast, runs on CPU)
    parakeet-v3         nvidia/parakeet-tdt-0.6b-v3   (25 European languages)
    parakeet-onnx       same model as parakeet, ONNX int8: light install, fast on CPU
    parakeet-v3-onnx    ONNX int8 of parakeet-v3
    qwen3-asr           Qwen/Qwen3-ASR-1.7B           (needs a GPU)
    qwen3-asr-0.6b      Qwen/Qwen3-ASR-0.6B
    whisper-large-v3    the baseline to beat
    whisper-turbo       large-v3-turbo, faster Whisper
    nemo:<hf id>        any NeMo ASR model on Hugging Face
    qwen:<hf id>        any Qwen3-ASR checkpoint (e.g. a fine-tune)
    whisper:<size/id>   any faster-whisper model
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

from .audio import SAMPLE_RATE, save
from .types import Chunk, ChunkResult, Word


def _device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class NemoBackend:
    """NVIDIA NeMo models (Parakeet and friends). Gives word timestamps."""

    def __init__(self, model_id: str, device: str = "auto", batch_size: int = 8):
        import nemo.collections.asr as nemo_asr

        self.model_id = model_id
        self.batch_size = batch_size
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_id)
        self.model.eval()
        if _device(device) == "cuda":
            self.model = self.model.cuda()

    def transcribe(self, chunks: list[Chunk], **_) -> list[ChunkResult]:
        # NeMo is most reliable with file paths, so write chunks to a temp dir.
        with tempfile.TemporaryDirectory() as tmp:
            paths = [str(save(Path(tmp) / f"{i:05d}.wav", c.audio)) for i, c in enumerate(chunks)]
            hyps = self.model.transcribe(paths, batch_size=self.batch_size, timestamps=True)
        # Some decoders return (best, all) tuples; keep the best hypotheses.
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        results = []
        for h in hyps:
            words = []
            stamps = getattr(h, "timestamp", None) or {}
            for w in stamps.get("word", []):
                words.append(Word(start=float(w["start"]), end=float(w["end"]),
                                  text=str(w.get("word", "")).strip()))
            results.append(ChunkResult(text=(h.text or "").strip(), words=words))
        return results


class OnnxParakeetBackend:
    """Parakeet converted to ONNX, run with sherpa-onnx.

    Same model as `parakeet`, but int8-quantised and without NeMo/PyTorch:
    a ~100 MB pip install instead of several GB, quick on a laptop CPU.
    The model (~650 MB) downloads from GitHub on first use.
    """

    def __init__(self, model_id: str, device: str = "auto", batch_size: int = 4, **_):
        import sherpa_onnx

        from .downloads import fetch

        d = fetch(model_id)
        self.model_id = model_id
        # Each 25 s chunk in flight costs a few hundred MB of RAM. Decoding the
        # whole file at once ran out of memory on a 10-minute file (8 GB RAM);
        # tested: batch 1 = 1.9 GB, batch 4 = 3.1 GB, same speed on 2 CPUs.
        self.batch_size = max(1, min(batch_size, 2))
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
            model_type="nemo_transducer", num_threads=os.cpu_count() or 2)

    def transcribe(self, chunks: list[Chunk], **_) -> list[ChunkResult]:
        out = []
        for i in range(0, len(chunks), self.batch_size):
            streams = []
            for c in chunks[i:i + self.batch_size]:
                s = self.rec.create_stream()
                s.accept_waveform(SAMPLE_RATE, c.audio)
                streams.append(s)
            self.rec.decode_streams(streams)  # decodes the batch in parallel
            for s in streams:
                r = s.result
                durs = list(getattr(r, "durations", None) or [])
                words = tokens_to_words(list(r.tokens), list(r.timestamps), durs)
                out.append(ChunkResult(text=r.text.strip(), words=words))
        return out


def tokens_to_words(tokens: list[str], starts: list[float], durations: list[float]) -> list[Word]:
    """Glue sub-word tokens back into words.

    Parakeet's tokens look like [' G', 'ood', ' m', 'or', 'ning', ',']:
    a leading space marks the start of a new word; anything else (including
    punctuation) belongs to the word before it.
    """
    words: list[Word] = []
    for i, tok in enumerate(tokens):
        start = starts[i] if i < len(starts) else (words[-1].end if words else 0.0)
        dur = durations[i] if i < len(durations) else 0.08
        end = start + max(dur, 0.02)
        if tok.startswith(" ") or not words:
            words.append(Word(start=round(start, 3), end=round(end, 3), text=tok.strip()))
        else:
            words[-1].text += tok
            words[-1].end = round(max(words[-1].end, end), 3)
    return [w for w in words if w.text]


class QwenBackend:
    """Alibaba Qwen3-ASR via the `qwen-asr` package (transformers backend).

    Word timestamps come from the separate Qwen3-ForcedAligner model; pass
    use_aligner=False to skip it and save GPU memory (you then get one
    timestamp per chunk instead of per word).
    """

    def __init__(self, model_id: str, device: str = "auto", batch_size: int = 8,
                 use_aligner: bool = True):
        import torch
        from qwen_asr import Qwen3ASRModel

        dev = "cuda:0" if _device(device) == "cuda" else "cpu"
        dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
        kwargs = dict(dtype=dtype, device_map=dev,
                      max_inference_batch_size=batch_size, max_new_tokens=512)
        self.use_aligner = use_aligner
        if use_aligner:
            kwargs["forced_aligner"] = "Qwen/Qwen3-ForcedAligner-0.6B"
            kwargs["forced_aligner_kwargs"] = dict(dtype=dtype, device_map=dev)
        self.model_id = model_id
        self.model = Qwen3ASRModel.from_pretrained(model_id, **kwargs)

    def transcribe(self, chunks: list[Chunk], language: Optional[str] = None,
                   prompt: Optional[str] = None, **_) -> list[ChunkResult]:
        audio = [(c.audio, SAMPLE_RATE) for c in chunks]
        lang = _qwen_language(language)
        results = self.model.transcribe(
            audio=audio,
            # `context` biases recognition towards your vocabulary terms
            context=prompt or "",
            language=[lang] * len(audio) if lang else None,
            return_time_stamps=self.use_aligner,
        )
        out = []
        for r in results:
            words = []
            stamps = getattr(r, "time_stamps", None)
            stamps = getattr(stamps, "items", stamps) or []  # ForcedAlignResult.items
            for item in _flatten(stamps):
                start = getattr(item, "start_time", None)
                end = getattr(item, "end_time", None)
                if start is None or end is None:
                    continue
                words.append(Word(start=float(start), end=float(end),
                                  text=str(getattr(item, "text", "")).strip()))
            out.append(ChunkResult(text=(r.text or "").strip(), words=words))
        return out


def _flatten(items):
    """The aligner may return a flat list or a list of lists; accept both."""
    for it in items:
        if isinstance(it, (list, tuple)):
            yield from _flatten(it)
        else:
            yield it


_QWEN_LANGS = {"en": "English", "fr": "French", "de": "German", "es": "Spanish",
               "pt": "Portuguese", "it": "Italian", "zh": "Chinese", "ar": "Arabic",
               "ja": "Japanese", "ko": "Korean", "ru": "Russian", "nl": "Dutch",
               "hi": "Hindi", "id": "Indonesian", "th": "Thai", "vi": "Vietnamese",
               "tr": "Turkish"}


def _qwen_language(code: Optional[str]) -> Optional[str]:
    """Qwen wants full names like 'English'; accept 'en' too."""
    if not code:
        return None
    return _QWEN_LANGS.get(code.lower(), code.strip().capitalize())


class WhisperBackend:
    """OpenAI Whisper through faster-whisper (CTranslate2). The baseline."""

    def __init__(self, model_id: str, device: str = "auto", **_):
        from faster_whisper import WhisperModel

        dev = _device(device)
        compute = "float16" if dev == "cuda" else "int8"
        self.model_id = model_id
        self.model = WhisperModel(model_id, device=dev, compute_type=compute)

    def transcribe(self, chunks: list[Chunk], language: Optional[str] = None,
                   prompt: Optional[str] = None, **_) -> list[ChunkResult]:
        out = []
        for c in chunks:
            segments, _info = self.model.transcribe(
                c.audio, language=language, word_timestamps=True,
                vad_filter=False,            # we already ran our own VAD
                initial_prompt=prompt,       # custom vocabulary hint
                condition_on_previous_text=False,
            )
            words, texts = [], []
            for s in segments:
                texts.append(s.text.strip())
                for w in s.words or []:
                    words.append(Word(start=float(w.start), end=float(w.end), text=w.word.strip()))
            out.append(ChunkResult(text=" ".join(texts).strip(), words=words))
        return out


ALIASES = {
    "parakeet": ("nemo", "nvidia/parakeet-tdt-0.6b-v2"),
    "parakeet-v3": ("nemo", "nvidia/parakeet-tdt-0.6b-v3"),
    "parakeet-onnx": ("onnx", "parakeet-v2-int8"),
    "parakeet-v3-onnx": ("onnx", "parakeet-v3-int8"),
    "qwen3-asr": ("qwen", "Qwen/Qwen3-ASR-1.7B"),
    "qwen3-asr-0.6b": ("qwen", "Qwen/Qwen3-ASR-0.6B"),
    "whisper-large-v3": ("whisper", "large-v3"),
    "whisper-turbo": ("whisper", "large-v3-turbo"),
}

_BACKENDS = {"nemo": NemoBackend, "onnx": OnnxParakeetBackend,
             "qwen": QwenBackend, "whisper": WhisperBackend}


def resolve(name: str) -> tuple[str, str]:
    """Turn 'parakeet' or 'nemo:some/model' into (backend kind, model id)."""
    if name in ALIASES:
        return ALIASES[name]
    if ":" in name:
        kind, model_id = name.split(":", 1)
        if kind in _BACKENDS:
            return kind, model_id
    raise ValueError(f"Unknown model '{name}'. Try one of: {', '.join(ALIASES)} "
                     f"or nemo:<id>, qwen:<id>, whisper:<id>")


def load_backend(name: str, device: str = "auto", **kwargs):
    kind, model_id = resolve(name)
    try:
        return _BACKENDS[kind](model_id, device=device, **kwargs)
    except ModuleNotFoundError as e:
        extra = _EXTRAS.get(kind)
        if extra is None:
            raise
        raise ModuleNotFoundError(
            f"Model '{name}' needs extra packages ({e.name} is missing). Install them with:\n"
            f'  pip install "whisper-plus[{extra}] @ git+https://github.com/1mos-droid/Whisper-plus"'
        ) from e


_EXTRAS = {"nemo": "parakeet", "qwen": "qwen", "whisper": "whisper"}
