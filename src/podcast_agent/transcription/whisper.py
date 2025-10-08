from __future__ import annotations

import contextlib
from collections.abc import Generator, Iterable
from dataclasses import dataclass
from pathlib import Path

from podcast_agent.config import TranscriptionConfig
from podcast_agent.models import Transcript, TranscriptSegment


class TranscriptionError(RuntimeError):
    """Raised when the transcription backend fails."""


@dataclass
class WhisperResources:
    model: object
    vad_model: object | None = None


def _load_model(model_size: str) -> WhisperResources:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - import guard
        raise TranscriptionError(
            "faster-whisper is not installed. Install it or provide an alternative backend."
        ) from exc

    device = "cuda" if _has_cuda() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    vad = None
    try:
        from faster_whisper.vad import SileroVAD

        vad = SileroVAD()
    except ImportError:
        vad = None

    return WhisperResources(model=model, vad_model=vad)


def _has_cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


class WhisperTranscriber:
    """Transcribe bilingual podcast episodes with Whisper-compatible models."""

    def __init__(self, config: TranscriptionConfig | None = None):
        self.config = config or TranscriptionConfig()
        self._resources: WhisperResources | None = None

    @property
    def resources(self) -> WhisperResources:
        if self._resources is None:
            self._resources = _load_model(self.config.model_size)
        return self._resources

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> Transcript:
        if not audio_path.exists():
            raise FileNotFoundError(audio_path)

        audio_path = audio_path.resolve()
        resources = self.resources
        model = resources.model

        options = dict(
            beam_size=self.config.beam_size,
            language=language,
            vad_filter=self.config.vad_threshold > 0.0,
            vad_parameters=dict(threshold=self.config.vad_threshold),
            initial_prompt=initial_prompt,
        )

        segments_iter, info = model.transcribe(str(audio_path), **options)
        segments = list(self._yield_segments(segments_iter))
        return Transcript(
            segments=segments,
            language=info.language if hasattr(info, "language") else language,
            duration=info.duration if hasattr(info, "duration") else None,
            sample_rate=info.sample_rate if hasattr(info, "sample_rate") else None,
            source_path=audio_path,
        )

    def _yield_segments(
        self, segments_iter: Iterable
    ) -> Generator[TranscriptSegment, None, None]:
        for segment in segments_iter:
            yield TranscriptSegment(
                start=segment.start,
                end=segment.end,
                text=segment.text.strip(),
                confidence=getattr(segment, "avg_logprob", None),
                language=getattr(segment, "language", None),
                extras={"no_speech_prob": getattr(segment, "no_speech_prob", 0.0)},
            )

    def reset(self) -> None:
        """Release models so we can free VRAM."""
        with contextlib.suppress(Exception):
            resources = self._resources
            if resources and hasattr(resources.model, "close"):
                resources.model.close()
        self._resources = None

