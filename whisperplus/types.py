"""Plain data containers shared by every pipeline stage.

Keeping these as small dataclasses (instead of passing dicts around) means
each stage has a clear contract: what it receives and what it returns.
All times are in SECONDS from the start of the original file.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Word:
    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    # approx=True: the model recognised this word but gave no timestamp for
    # it, so its time was estimated from the neighbouring words. This says
    # nothing about whether the word is right: see `confidence` for that.
    approx: bool = False
    # How sure the model was, 0..1, and where that number came from (e.g.
    # "parakeet-onnx:min_token_prob"). None when the backend gives no score,
    # and for words put in by a glossary correction (their score would
    # describe a different word).
    confidence: Optional[float] = None
    confidence_source: Optional[str] = None


@dataclass
class Chunk:
    """A piece of audio handed to the ASR model (stage 3 -> stage 4)."""
    start: float          # where this chunk begins in the original file
    end: float
    audio: "object" = field(repr=False, default=None)  # np.ndarray, 16 kHz mono


@dataclass
class ChunkResult:
    """What an ASR backend returns for ONE chunk.

    `words` use times RELATIVE to the chunk start; the pipeline shifts them.
    Some backends cannot give word times, so `words` may be empty.
    """
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class Segment:
    """A readable unit of transcript: roughly a sentence, one speaker."""
    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    words: list[Word] = field(default_factory=list)
    # approx=True: the model gave no word timings for this stretch, so start/end
    # are the chunk's bounds, not the exact moment the words were spoken.
    approx: bool = False
    # The model's original text, before vocabulary casing or LLM cleanup.
    raw_text: Optional[str] = None
    # Words the cleanup step replaced with vocabulary terms, "old -> new".
    vocab_swaps: list[str] = field(default_factory=list)


@dataclass
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@dataclass
class Transcript:
    source: str
    model: str
    duration: float
    segments: list[Segment]
    words: list[Word]
    timings: dict = field(default_factory=dict)  # seconds spent per stage
    # "ok", "no_speech" (VAD found nothing; ASR skipped), "no_text_returned"
    # (audio was sent to the model and every chunk came back empty) or
    # "partial" (the transcript is complete but an optional stage such as
    # diarization failed)
    status: str = "ok"
    warnings: list[str] = field(default_factory=list)
    # Stretches left out of the model's input in which a more lenient speech
    # detector heard possible speech: [{"start", "end", "seconds"}]. Words
    # spoken there are missing from the transcript; listen to check.
    skipped: list[dict] = field(default_factory=list)
    # Audio processed, no text returned: chunks that WERE sent to the model
    # but came back empty, [{"start", "end", "seconds"}]. Logged only; this
    # doesn't claim the chunk held speech (it may be noise the VAD let in).
    empty_chunks: list[dict] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()

    @property
    def raw_text(self) -> str:
        """The transcript exactly as the model produced it."""
        return " ".join((s.raw_text if s.raw_text is not None else s.text)
                        for s in self.segments).strip()

    def to_dict(self) -> dict:
        return asdict(self)
