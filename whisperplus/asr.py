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
    whisper-large-v3-onnx  Whisper baseline on CPU, no GPU or Hugging Face needed
    qwen3-asr           Qwen/Qwen3-ASR-1.7B           (needs a GPU)
    qwen3-asr-0.6b      Qwen/Qwen3-ASR-0.6B
    whisper-large-v3    the baseline to beat
    whisper-turbo       large-v3-turbo, faster Whisper
    nemo:<hf id>        any NeMo ASR model on Hugging Face
    qwen:<hf id>        any Qwen3-ASR checkpoint (e.g. a fine-tune)
    whisper:<size/id>   any faster-whisper model
"""
from __future__ import annotations

import difflib
import math
import os
import re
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

    def __init__(self, model_id: str, device: str = "auto", batch_size: int = 8, **_):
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

    def __init__(self, model_id: str, device: str = "auto", batch_size: int = 4,
                 vocab: Optional[list[str]] = None, vocab_boost: float = 3.0, **_):
        import sherpa_onnx

        from .downloads import fetch

        d = fetch(model_id)
        self.model_id = model_id
        # Each 25 s chunk in flight costs a few hundred MB of RAM. Decoding the
        # whole file at once ran out of memory on a 10-minute file (8 GB RAM);
        # tested: batch 1 = 1.9 GB, batch 4 = 3.1 GB, same speed on 2 CPUs.
        self.batch_size = max(1, min(batch_size, 2))
        kwargs = dict(
            encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
            model_type="nemo_transducer", num_threads=os.cpu_count() or 2)
        self.rec = sherpa_onnx.OfflineRecognizer.from_transducer(**kwargs)
        self.rec_hot, self.vocab = None, vocab or []
        if vocab:
            # Hotwords: during beam search, paths that spell a vocabulary term
            # get a bonus of `vocab_boost` per token, so "Kokrobitey" can beat
            # "Kakrobiti". This needs beam search and a BPE vocab.
            # Tested: beam search sometimes DROPS unclear words, and a boosted
            # common word can be REPEATED, so we decode both ways and take only
            # the vocabulary fixes: see merge_hotword_result().
            cache = Path(tempfile.mkdtemp(prefix="wp_hot_"))
            self.rec_hot = sherpa_onnx.OfflineRecognizer.from_transducer(
                **kwargs, decoding_method="modified_beam_search", max_active_paths=8,
                hotwords_file=str(write_hotwords(vocab, cache / "hotwords.txt")),
                hotwords_score=vocab_boost, modeling_unit="bpe",
                bpe_vocab=str(write_bpe_vocab(d / "tokens.txt", cache / "bpe.vocab")))
        self.hotword_wins = 0  # how many spans were taken from the hotword decode

    def _decode(self, rec, chunks: list[Chunk]) -> list[ChunkResult]:
        out = []
        for i in range(0, len(chunks), self.batch_size):
            streams = []
            for c in chunks[i:i + self.batch_size]:
                s = rec.create_stream()
                s.accept_waveform(SAMPLE_RATE, c.audio)
                streams.append(s)
            rec.decode_streams(streams)  # decodes the batch in parallel
            for s in streams:
                r = s.result
                durs = list(getattr(r, "durations", None) or [])
                probs = list(getattr(r, "ys_log_probs", None) or [])
                words = tokens_to_words(list(r.tokens), list(r.timestamps), durs,
                                        probs, "parakeet-onnx:min_token_prob")
                out.append(ChunkResult(text=r.text.strip(), words=words))
        return out

    def transcribe(self, chunks: list[Chunk], **_) -> list[ChunkResult]:
        plain = self._decode(self.rec, chunks)
        if self.rec_hot is None:
            return plain
        hot = self._decode(self.rec_hot, chunks)
        out = []
        for p, h in zip(plain, hot):
            merged, taken = merge_hotword_result(p, h, self.vocab)
            self.hotword_wins += taken
            out.append(merged)
        return out


class OnnxWhisperBackend:
    """Whisper converted to ONNX (int8), run with sherpa-onnx on CPU.

    Mainly here so you can measure the Whisper baseline without a GPU or
    Hugging Face. large-v3 is ~1 GB to download and slow on CPU.
    Its decoder gives NO word timestamps: each chunk comes back as one
    segment marked approx. Use it for text scoring, not timing.
    """

    def __init__(self, model_id: str, device: str = "auto", **_):
        import sherpa_onnx

        from .downloads import fetch

        d = fetch(model_id)
        prefix = {"whisper-large-v3-int8": "large-v3", "whisper-turbo-int8": "turbo"}[model_id]
        self.model_id = model_id
        self.prefix, self.dir, self.lang = prefix, d, None
        self._make = lambda lang: sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(d / f"{prefix}-encoder.int8.onnx"),
            decoder=str(d / f"{prefix}-decoder.int8.onnx"),
            tokens=str(d / f"{prefix}-tokens.txt"), language=lang or "",
            num_threads=os.cpu_count() or 2, enable_token_timestamps=True)
        self.rec = None

    def transcribe(self, chunks: list[Chunk], language: Optional[str] = None, **_) -> list[ChunkResult]:
        if self.rec is None or language != self.lang:
            self.rec, self.lang = self._make(language), language
        out = []
        for c in chunks:
            s = self.rec.create_stream()
            s.accept_waveform(SAMPLE_RATE, c.audio)
            self.rec.decode_stream(s)
            r = s.result
            probs = list(getattr(r, "ys_log_probs", None) or [])
            words = tokens_to_words(list(r.tokens), list(r.timestamps or []), [],
                                    probs, "whisper-onnx:min_token_prob")
            out.append(ChunkResult(text=r.text.strip(), words=words))
        return out


def _bare(s: str) -> str:
    return re.sub(r"[^\w']", "", s.lower())


def merge_hotword_result(plain: ChunkResult, hot: ChunkResult, vocab: list[str]) -> tuple[ChunkResult, int]:
    """Take ONLY the vocabulary fixes from the hotword decode.

    Both decodes are lined up word by word (difflib). Where the hotword decode
    REPLACED some plain words and the replacement contains a vocabulary term
    the plain words lacked ("Kakrobiti" -> "Kokrobitey"), we use its words
    for that span. Everything else comes from the plain decode, because beam
    search with hotwords was seen both dropping unclear words and repeating a
    boosted word ("from Psalms from the Psalms of Psalms").
    Returns (merged result, number of spans taken from the hotword decode).
    """
    terms = {_bare(w) for t in vocab for w in hotword_form(t).split() if _bare(w)}
    if not terms or not plain.words or not hot.words:
        return plain, 0
    a = [_bare(w.text) for w in plain.words]
    b = [_bare(w.text) for w in hot.words]
    merged, taken = [], 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        gained = {t for t in b[j1:j2] if t in terms} - set(a[i1:i2])
        if op == "replace" and gained and abs((j2 - j1) - (i2 - i1)) <= 1:
            # same shape: take the span as a whole. These words come from the
            # glossary-boosted decode, so they carry no confidence score.
            merged += [Word(w.start, w.end, w.text) for w in hot.words[j1:j2]]
            taken += 1
        elif op == "replace" and gained:
            # Very different lengths: taking the span would drop or add words.
            # Swap only the plain word that looks most like each gained term.
            span = [Word(w.start, w.end, w.text, confidence=w.confidence,
                         confidence_source=w.confidence_source) for w in plain.words[i1:i2]]
            for term in gained:
                best, score = None, 0.5
                for w in span:
                    r = difflib.SequenceMatcher(None, _bare(w.text), term).ratio()
                    if r > score:
                        best, score = w, r
                if best is not None:
                    src = next(h for h in hot.words[j1:j2] if _bare(h.text) == term)
                    tail = re.sub(r"^[\w'-]+", "", best.text)  # keep its punctuation
                    best.text = re.sub(r"[^\w'-]+$", "", src.text) + tail
                    best.confidence = best.confidence_source = None  # a different word now
                    taken += 1
            merged += span
        else:
            merged += plain.words[i1:i2]
    if not taken:
        return plain, 0
    from .segment import join_words
    words = [Word(w.start, w.end, w.text, confidence=w.confidence,
                  confidence_source=w.confidence_source) for w in merged]
    return ChunkResult(text=join_words(words), words=words), taken


def write_bpe_vocab(tokens_txt: Path, out: Path) -> Path:
    """Rebuild the sentencepiece-style vocab sherpa-onnx needs to tokenise hotwords.

    The ONNX Parakeet package ships only tokens.txt. A vocab where longer
    pieces score higher makes the tokeniser prefer whole pieces, which is
    close to what the real sentencepiece model would do.
    """
    with open(tokens_txt, encoding="utf-8") as src, open(out, "w", encoding="utf-8") as dst:
        for line in src:
            piece = line.rstrip("\n").rsplit(" ", 1)[0]
            if piece and not piece.startswith("<"):
                dst.write(f"{piece}\t{-1.0 / (len(piece) + 1):.6f}\n")
    return out


def hotword_form(term: str) -> str:
    """Write a term the way the model tends to spell words: 'CHEMSA' -> 'Chemsa'.

    The model rarely emits long runs of capitals, so an all-caps hotword is
    hard for it to produce. fix_vocab_case() puts the capitals back afterwards.
    """
    return " ".join(w.capitalize() if w.isupper() and len(w) > 2 else w for w in term.split())


def write_hotwords(vocab: list[str], out: Path) -> Path:
    out.write_text("\n".join(hotword_form(t) for t in vocab if t.strip()) + "\n", encoding="utf-8")
    return out


def tokens_to_words(tokens: list[str], starts: list[float], durations: list[float],
                    log_probs: Optional[list[float]] = None,
                    source: Optional[str] = None) -> list[Word]:
    """Glue sub-word tokens back into words.

    Parakeet's tokens look like [' G', 'ood', ' m', 'or', 'ning', ',']:
    a leading space marks the start of a new word; anything else (including
    punctuation) belongs to the word before it.

    log_probs (one per token, when the decoder gives them) become the word's
    confidence: the LOWEST token probability in the word, so one doubtful
    piece ("Kak-ro-b-IT-i", p=0.35) marks the whole word as doubtful.
    """
    if len(starts) != len(tokens):
        # No (or incomplete) timestamps, e.g. sherpa-onnx Whisper, whose decoder
        # doesn't support token timestamps. Inventing times would put words
        # seconds away from where they were said, so return NO timed words:
        # the chunk then becomes one segment marked approx=True.
        return []
    have_probs = bool(log_probs) and len(log_probs) == len(tokens)
    words: list[Word] = []
    for i, tok in enumerate(tokens):
        start = starts[i]
        dur = durations[i] if i < len(durations) else 0.08
        end = start + max(dur, 0.02)
        p = math.exp(min(log_probs[i], 0.0)) if have_probs else None
        if tok.startswith(" ") or not words:
            words.append(Word(start=round(start, 3), end=round(end, 3), text=tok.strip(),
                              confidence=p, confidence_source=source if have_probs else None))
        else:
            words[-1].text += tok
            words[-1].end = round(max(words[-1].end, end), 3)
            if have_probs and words[-1].confidence is not None:
                words[-1].confidence = min(words[-1].confidence, p)
    for w in words:
        if w.confidence is not None:
            w.confidence = round(w.confidence, 4)
    return [w for w in words if w.text]


class QwenBackend:
    """Alibaba Qwen3-ASR via the `qwen-asr` package (transformers backend).

    Word timestamps come from the separate Qwen3-ForcedAligner model; pass
    use_aligner=False to skip it and save GPU memory (you then get one
    timestamp per chunk instead of per word).
    """

    def __init__(self, model_id: str, device: str = "auto", batch_size: int = 8,
                 use_aligner: bool = True, **_):
        import torch
        from qwen_asr import Qwen3ASRModel

        dev = "cuda:0" if _device(device) == "cuda" else "cpu"
        # bfloat16 only where the GPU supports it natively (A100, L4, ...).
        # Colab's free T4 doesn't, so it gets float16; CPUs get float32.
        if dev.startswith("cuda"):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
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
                    prob = getattr(w, "probability", None)
                    words.append(Word(start=float(w.start), end=float(w.end), text=w.word.strip(),
                                      confidence=None if prob is None else round(float(prob), 4),
                                      confidence_source=None if prob is None
                                      else "faster-whisper:word_probability"))
            out.append(ChunkResult(text=" ".join(texts).strip(), words=words))
        return out


ALIASES = {
    "parakeet": ("nemo", "nvidia/parakeet-tdt-0.6b-v2"),
    "parakeet-v3": ("nemo", "nvidia/parakeet-tdt-0.6b-v3"),
    "parakeet-onnx": ("onnx", "parakeet-v2-int8"),
    "parakeet-v3-onnx": ("onnx", "parakeet-v3-int8"),
    "whisper-large-v3-onnx": ("whisper-onnx", "whisper-large-v3-int8"),
    "whisper-turbo-onnx": ("whisper-onnx", "whisper-turbo-int8"),
    "qwen3-asr": ("qwen", "Qwen/Qwen3-ASR-1.7B"),
    "qwen3-asr-0.6b": ("qwen", "Qwen/Qwen3-ASR-0.6B"),
    "whisper-large-v3": ("whisper", "large-v3"),
    "whisper-turbo": ("whisper", "large-v3-turbo"),
}

_BACKENDS = {"nemo": NemoBackend, "onnx": OnnxParakeetBackend, "whisper-onnx": OnnxWhisperBackend,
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
