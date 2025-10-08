from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from jiwer import cer as compute_cer
from jiwer import wer as compute_wer
from sacrebleu import sentence_bleu

from podcast_agent.config import VerificationConfig
from podcast_agent.models import ChunkManifest, VerificationResult
from podcast_agent.transcription.whisper import WhisperTranscriber


class VerificationError(RuntimeError):
    """Raised when verification fails for a chunk."""


@dataclass
class VerificationInputs:
    manifest: ChunkManifest
    synthesized_audio: dict[str, Path]
    benchmark_overrides: dict[str, str] | None = None


class VerificationEngine:
    """Re-transcribe synthesized audio and compare to benchmarks."""

    def __init__(
        self,
        config: VerificationConfig,
        transcriber: WhisperTranscriber,
    ):
        self.config = config
        self.transcriber = transcriber

    def verify(self, inputs: VerificationInputs) -> list[VerificationResult]:
        results: list[VerificationResult] = []
        for chunk in inputs.manifest.chunks:
            expected_text = self._expected_text(
                chunk.chunk_id,
                chunk.text,
                inputs.benchmark_overrides,
            )
            audio_path = inputs.synthesized_audio.get(chunk.chunk_id)
            if not audio_path:
                raise VerificationError(f"No synthesized audio provided for {chunk.chunk_id}")
            transcript = self.transcriber.transcribe(audio_path)
            candidate_text = transcript.to_text(separator=" ")
            wer_score = compute_wer(expected_text, candidate_text)
            cer_score = compute_cer(expected_text, candidate_text)
            bleu_score = sentence_bleu(candidate_text, [expected_text]).score / 100.0

            passed = self._passes_thresholds(wer_score, cer_score, bleu_score)
            notes = None
            if not passed:
                notes = (
                    f"WER {wer_score:.3f} (≤ {self.config.wer_threshold}), "
                    f"BLEU {bleu_score:.3f} (≥ {self.config.bleu_threshold}), "
                    f"CER {cer_score:.3f} (≤ {self.config.cer_threshold})"
                )

            results.append(
                VerificationResult(
                    chunk_id=chunk.chunk_id,
                    wer=wer_score,
                    bleu=bleu_score,
                    cer=cer_score,
                    passed=passed,
                    notes=notes,
                )
            )
        return results

    def _expected_text(
        self,
        chunk_id: str,
        default_text: str,
        overrides: dict[str, str] | None,
    ) -> str:
        if overrides and chunk_id in overrides:
            return overrides[chunk_id]
        return default_text

    def _passes_thresholds(self, wer_score: float, cer_score: float, bleu_score: float) -> bool:
        if wer_score > self.config.wer_threshold:
            return False
        if bleu_score < self.config.bleu_threshold:
            return False
        if self.config.cer_threshold is not None and cer_score > self.config.cer_threshold:
            return False
        return True
