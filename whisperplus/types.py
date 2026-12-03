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

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.segments).strip()

    def to_dict(self) -> dict:
        return asdict(self)
