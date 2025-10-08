from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from podcast_agent.config import ChunkingConfig
from podcast_agent.models import Chunk, ChunkManifest, Transcript


class ChunkingError(RuntimeError):
    """Raised when chunk planning fails."""


@dataclass
class ChunkingOverrides:
    """Optional overrides a user can provide to steer chunking."""

    boundaries: Sequence[tuple[float, float]] | None = None
    interactive: bool | None = None
    prompts: Sequence[str] | None = None


class ChunkPlanner:
    """Plan user configurable chunks for a transcript."""

    def __init__(
        self,
        config: ChunkingConfig,
        interactive_callback: Callable[[Transcript, ChunkingConfig], list[Chunk]] | None = None,
    ):
        self.config = config
        self.interactive_callback = interactive_callback

    def plan(
        self,
        transcript: Transcript,
        audio_path: Path,
        overrides: ChunkingOverrides | None = None,
    ) -> ChunkManifest:
        if overrides and overrides.boundaries:
            chunks = self._from_boundaries(transcript, overrides.boundaries)
        elif (
            (overrides and overrides.interactive is True)
            or (overrides is None and self.config.interactive)
        ) and self.interactive_callback:
            chunks = self.interactive_callback(transcript, self.config)
        else:
            chunks = self._auto_chunk(transcript)

        return ChunkManifest(audio_path=audio_path, chunks=chunks, transcript_path=None)

    def _from_boundaries(
        self, transcript: Transcript, boundaries: Sequence[tuple[float, float]]
    ) -> list[Chunk]:
        segments = transcript.segments
        chunks: list[Chunk] = []
        for idx, (start, end) in enumerate(boundaries, start=1):
            text_parts: list[str] = []
            speakers: list[str] = []
            for seg in segments:
                if seg.end <= start:
                    continue
                if seg.start >= end:
                    break
                text_parts.append(seg.text)
                if seg.speaker and seg.speaker not in speakers:
                    speakers.append(seg.speaker)

            if not text_parts:
                continue

            chunks.append(
                Chunk(
                    chunk_id=f"chunk_{idx:03d}",
                    start=start,
                    end=end,
                    text=" ".join(text_parts),
                    speakers=speakers,
                )
            )
        if not chunks:
            raise ChunkingError("No chunks generated from boundaries.")
        return chunks

    def _auto_chunk(self, transcript: Transcript) -> list[Chunk]:
        max_duration = self.config.max_duration
        max_chars = self.config.max_chars
        chunks: list[Chunk] = []
        buffer_text: list[str] = []
        buffer_start: float | None = None
        buffer_end: float | None = None
        buffer_chars = 0
        speakers: list[str] = []

        def flush() -> None:
            nonlocal buffer_text, buffer_start, buffer_end, buffer_chars, speakers
            if buffer_start is None or buffer_end is None or not buffer_text:
                return
            chunk_id = f"chunk_{len(chunks) + 1:03d}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    start=buffer_start,
                    end=buffer_end,
                    text=" ".join(buffer_text),
                    speakers=speakers.copy(),
                )
            )
            buffer_text = []
            buffer_start = None
            buffer_end = None
            buffer_chars = 0
            speakers = []

        for segment in transcript.segments:
            prospective_start = buffer_start if buffer_start is not None else segment.start
            prospective_end = segment.end
            prospective_duration = prospective_end - prospective_start
            prospective_chars = buffer_chars + len(segment.text)

            if buffer_text and (
                prospective_duration > max_duration or prospective_chars > max_chars
            ):
                flush()
                prospective_start = segment.start
                prospective_end = segment.end
                prospective_duration = prospective_end - prospective_start
                prospective_chars = len(segment.text)

            if buffer_start is None:
                buffer_start = prospective_start

            buffer_end = segment.end
            buffer_text.append(segment.text)
            buffer_chars += len(segment.text)
            if segment.speaker and segment.speaker not in speakers:
                speakers.append(segment.speaker)

            if len(buffer_text) == 1 and (
                (buffer_end - buffer_start) > max_duration or buffer_chars > max_chars
            ):
                flush()

        if buffer_text:
            flush()

        if not chunks:
            raise ChunkingError("Chunk planner failed to create any chunks.")
        return chunks
