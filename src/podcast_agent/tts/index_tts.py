from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from pydub import AudioSegment

from podcast_agent.config import SynthesisConfig
from podcast_agent.models import Chunk, ChunkManifest

logger = logging.getLogger(__name__)


class SynthesisError(RuntimeError):
    """Raised when TTS synthesis fails."""


@dataclass
class IndexTTS2Client:
    """Light wrapper around the Index TTS 2 API or local runner."""

    checkpoint: str

    def __post_init__(self) -> None:
        try:
            from index_tts_2 import IndexTTS
        except ImportError as exc:  # pragma: no cover - import guard
            raise SynthesisError(
                "index_tts_2 package is required. Install it from the vendor source."
            ) from exc

        self._backend = IndexTTS(self.checkpoint)

    def synthesize(
        self,
        text: str,
        reference_audio: Path,
        sample_rate: int,
        voice_guidance: float,
    ) -> bytes:
        result = self._backend.generate(
            text=text,
            reference_audio=str(reference_audio),
            sample_rate=sample_rate,
            voice_guidance=voice_guidance,
        )
        return result.audio_bytes


class IndexTTS2Synthesizer:
    """Generate speech for each chunk using Index TTS 2 with voice cloning."""

    def __init__(
        self,
        config: SynthesisConfig | None = None,
        client: IndexTTS2Client | None = None,
    ):
        self.config = config or SynthesisConfig()
        self.client = client
        self._embedding_cache_dir = Path(self.config.speaker_embedding_cache).expanduser()
        self._embedding_cache_dir.mkdir(parents=True, exist_ok=True)
        self._audio_cache: dict[Path, AudioSegment] = {}

    def ensure_client(self) -> IndexTTS2Client:
        if self.client is None:
            self.client = IndexTTS2Client(self.config.index_tts_checkpoint)
        return self.client

    def synthesize_manifest(
        self,
        manifest: ChunkManifest,
        output_dir: Path,
        tmp_dir: Path,
        speaker_id: str | None = None,
    ) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        outputs: dict[str, Path] = {}
        for chunk in manifest.chunks:
            try:
                outputs[chunk.chunk_id] = self.synthesize_chunk(
                    chunk=chunk,
                    manifest=manifest,
                    output_dir=output_dir,
                    tmp_dir=tmp_dir,
                    speaker_id=speaker_id,
                    voice_guidance=self.config.voice_guidance,
                )
            except Exception as exc:
                raise SynthesisError(f"Synthesis failed for {chunk.chunk_id}: {exc}") from exc
        return outputs

    def synthesize_chunk(
        self,
        chunk: Chunk,
        manifest: ChunkManifest,
        output_dir: Path,
        tmp_dir: Path,
        speaker_id: str | None = None,
        voice_guidance: float | None = None,
    ) -> Path:
        client = self.ensure_client()
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        reference_audio = self._resolve_reference_audio(chunk, manifest, tmp_dir)
        audio_bytes = client.synthesize(
            text=chunk.text,
            reference_audio=reference_audio,
            sample_rate=self.config.sample_rate,
            voice_guidance=(
                voice_guidance if voice_guidance is not None else self.config.voice_guidance
            ),
        )
        chunk_output = output_dir / f"{chunk.chunk_id}.wav"
        chunk_output.write_bytes(audio_bytes)
        return chunk_output

    def _resolve_reference_audio(
        self,
        chunk: Chunk,
        manifest: ChunkManifest,
        tmp_dir: Path,
    ) -> Path:
        if chunk.reference_audio and chunk.reference_audio.exists():
            return chunk.reference_audio

        reference_path = tmp_dir / f"{chunk.chunk_id}_ref.wav"
        if reference_path.exists():
            return reference_path

        source_audio = self._load_audio(manifest.audio_path)
        start_ms = max(chunk.start * 1000, 0)
        end_ms = min(chunk.end * 1000, len(source_audio))
        slice_audio = source_audio[start_ms:end_ms]
        slice_audio.export(reference_path, format="wav")
        chunk.reference_audio = reference_path
        return reference_path

    def _load_audio(self, path: Path) -> AudioSegment:
        cached = self._audio_cache.get(path)
        if cached is None:
            audio = AudioSegment.from_file(path)
            self._audio_cache[path] = audio
            return audio
        return cached
