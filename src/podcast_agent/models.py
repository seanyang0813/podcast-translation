from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TranscriptSegment:
    """Represents a single segment from a transcription backend."""

    start: float
    end: float
    text: str
    speaker: str | None = None
    language: str | None = None
    confidence: float | None = None
    extras: dict[str, float] = field(default_factory=dict)


@dataclass
class Transcript:
    """Collection of segments with global metadata."""

    segments: list[TranscriptSegment]
    language: str | None = None
    sample_rate: int | None = None
    duration: float | None = None
    source_path: Path | None = None

    def iter_text(self) -> Iterable[str]:
        for segment in self.segments:
            yield segment.text

    def to_text(self, separator: str = "\n") -> str:
        return separator.join(self.iter_text())


@dataclass
class Chunk:
    """Represents a user-defined segment of the transcript."""

    chunk_id: str
    start: float
    end: float
    text: str
    speakers: list[str] = field(default_factory=list)
    reference_audio: Path | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class ChunkManifest:
    """Collection of chunks plus the path to the original episode audio."""

    audio_path: Path
    chunks: list[Chunk]
    transcript_path: Path | None = None
    config_path: Path | None = None

    def text_length(self) -> int:
        return sum(len(chunk.text) for chunk in self.chunks)


@dataclass
class VerificationResult:
    chunk_id: str
    wer: float
    bleu: float
    cer: float | None = None
    passed: bool = False
    notes: str | None = None


@dataclass
class PipelineArtifacts:
    transcript: Transcript
    chunk_manifest: ChunkManifest
    synthesized_audio: dict[str, Path]
    verification: list[VerificationResult]

