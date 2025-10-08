from __future__ import annotations

import random
from pathlib import Path

from podcast_agent.agent.pipeline import AgentRuntime
from podcast_agent.chunking import ChunkPlanner
from podcast_agent.config import (
    AgentConfig,
    ChunkingConfig,
    SynthesisConfig,
    TranscriptionConfig,
    VerificationConfig,
)
from podcast_agent.models import (
    Chunk,
    ChunkManifest,
    Transcript,
    TranscriptSegment,
    VerificationResult,
)
from podcast_agent.tts.index_tts import IndexTTS2Synthesizer
from podcast_agent.verification.metrics import VerificationEngine, VerificationInputs


class SimulatedTranscriber:
    def __init__(self, config: TranscriptionConfig | None = None):
        self.config = config or TranscriptionConfig()

    def transcribe(
        self,
        audio_path: Path,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> Transcript:
        transcript_text = self._load_text_fallback(audio_path)
        segments: list[TranscriptSegment] = []
        cursor = 0.0
        rng = random.Random(audio_path.stem)
        for idx, sentence in enumerate(transcript_text.split(". ")):
            sentence = sentence.strip()
            if not sentence:
                continue
            duration = 4.0 + rng.random() * 2
            segments.append(
                TranscriptSegment(
                    start=cursor,
                    end=cursor + duration,
                    text=sentence,
                    speaker="sim_host" if idx % 2 == 0 else "sim_guest",
                    language=language or "en",
                )
            )
            cursor += duration
        if not segments:
            segments.append(
                TranscriptSegment(
                    start=0.0,
                    end=3.0,
                    text="Simulated transcript placeholder.",
                    speaker="sim_host",
                )
            )
        return Transcript(
            segments=segments,
            language=language or "en",
            duration=segments[-1].end if segments else 0.0,
            sample_rate=16000,
            source_path=audio_path,
        )

    def _load_text_fallback(self, audio_path: Path) -> str:
        candidate = audio_path.with_suffix(".txt")
        if candidate.exists():
            return candidate.read_text()
        return (
            "Hello and welcome to this simulated episode. "
            "We are demonstrating the dry run pipeline without heavy dependencies. "
            "Enjoy the placeholder content while models warm up."
        )


class SimulatedSynthesizer(IndexTTS2Synthesizer):
    def __init__(self, config: SynthesisConfig | None = None):
        super().__init__(config=config, client=None)

    def ensure_client(self):  # type: ignore[override]
        return self

    def synthesize(
        self,
        text: str,
        reference_audio: Path,
        sample_rate: int,
        voice_guidance: float,
    ) -> bytes:
        display = (
            f"SPEECH:{text[:120]} (ref={reference_audio.name}, guidance={voice_guidance:.2f})"
        )
        return display.encode("utf-8")

    def synthesize_chunk(  # type: ignore[override]
        self,
        chunk: Chunk,
        manifest: ChunkManifest,
        output_dir: Path,
        tmp_dir: Path,
        speaker_id: str | None = None,
        voice_guidance: float | None = None,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        reference_audio = tmp_dir / f"{chunk.chunk_id}_ref.txt"
        reference_audio.write_text(
            f"REF from {manifest.audio_path.name} [{chunk.start:.2f}-{chunk.end:.2f}]"
        )
        chunk_output = output_dir / f"{chunk.chunk_id}.txt"
        guidance = voice_guidance if voice_guidance is not None else self.config.voice_guidance
        chunk_output.write_text(f"SYNTH:{chunk.text}\nGUIDANCE:{guidance:.2f}")
        chunk.reference_audio = reference_audio
        return chunk_output


class SimulatedVerificationEngine(VerificationEngine):
    def __init__(self, config: VerificationConfig):
        super().__init__(config=config, transcriber=SimulatedTranscriber())

    def verify(self, inputs: VerificationInputs) -> list[VerificationResult]:
        results: list[VerificationResult] = []
        for chunk in inputs.manifest.chunks:
            results.append(
                VerificationResult(
                    chunk_id=chunk.chunk_id,
                    wer=0.0,
                    bleu=1.0,
                    cer=0.0,
                    passed=True,
                    notes=None,
                )
            )
        return results


def build_simulated_runtime(config: AgentConfig | None = None) -> AgentRuntime:
    cfg = config or AgentConfig(
        transcription=TranscriptionConfig(),
        chunking=ChunkingConfig(interactive=False),
        synthesis=SynthesisConfig(),
        verification=VerificationConfig(auto_retry=False),
    )
    transcriber = SimulatedTranscriber(cfg.transcription)
    chunk_planner = ChunkPlanner(cfg.chunking)
    synthesizer = SimulatedSynthesizer(cfg.synthesis)
    verifier = SimulatedVerificationEngine(cfg.verification)
    return AgentRuntime(
        config=cfg,
        transcriber=transcriber,
        chunk_planner=chunk_planner,
        synthesizer=synthesizer,
        verifier=verifier,
        dry_run=True,
    )
