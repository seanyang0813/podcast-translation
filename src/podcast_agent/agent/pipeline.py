from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import dspy

from podcast_agent.chunking import ChunkingOverrides, ChunkPlanner
from podcast_agent.config import AgentConfig
from podcast_agent.models import (
    ChunkManifest,
    PipelineArtifacts,
    Transcript,
    VerificationResult,
)
from podcast_agent.transcription import WhisperTranscriber
from podcast_agent.tts import IndexTTS2Synthesizer
from podcast_agent.verification import VerificationEngine, VerificationInputs


def _load_benchmark_overrides(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            raise ValueError("Benchmark JSON must be mapping chunk_id -> text.")
        return {str(k): str(v) for k, v in data.items()}
    return {"*": path.read_text().strip()}


def _save_transcript(transcript: Transcript, path: Path) -> None:
    data = {
        "language": transcript.language,
        "duration": transcript.duration,
        "sample_rate": transcript.sample_rate,
        "source_path": str(transcript.source_path) if transcript.source_path else None,
        "segments": [
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
                "speaker": segment.speaker,
                "language": segment.language,
                "confidence": segment.confidence,
                "extras": segment.extras,
            }
            for segment in transcript.segments
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def _save_manifest(manifest: ChunkManifest, path: Path) -> None:
    data = {
        "audio_path": str(manifest.audio_path),
        "transcript_path": str(manifest.transcript_path) if manifest.transcript_path else None,
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "start": chunk.start,
                "end": chunk.end,
                "duration": chunk.duration,
                "speakers": chunk.speakers,
                "reference_audio": str(chunk.reference_audio) if chunk.reference_audio else None,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            for chunk in manifest.chunks
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))


def _save_verification(results: dict[str, VerificationResult], path: Path) -> None:
    headers = ["chunk_id", "wer", "cer", "bleu", "passed", "notes"]
    lines = [",".join(headers)]
    for chunk_id, result in results.items():
        notes = (result.notes or "").replace(",", ";")
        line_parts = [
            chunk_id,
            f"{result.wer:.4f}",
            f"{(result.cer or 0.0):.4f}",
            f"{result.bleu:.4f}",
            f"{int(result.passed)}",
            notes,
        ]
        lines.append(",".join(line_parts))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


@dataclass
class AgentRuntime:
    config: AgentConfig
    transcriber: WhisperTranscriber
    chunk_planner: ChunkPlanner
    synthesizer: IndexTTS2Synthesizer
    verifier: VerificationEngine
    dry_run: bool = False


class PodcastAgent(dspy.Module):
    """DSPy module that orchestrates podcast processing end-to-end."""

    def __init__(self, config: AgentConfig | None = None, runtime: AgentRuntime | None = None):
        super().__init__()
        if runtime:
            self.runtime = runtime
        else:
            cfg = config or AgentConfig()
            transcriber = WhisperTranscriber(cfg.transcription)
            chunk_planner = ChunkPlanner(cfg.chunking)
            synthesizer = IndexTTS2Synthesizer(cfg.synthesis)
            verifier = VerificationEngine(cfg.verification, WhisperTranscriber(cfg.transcription))
            self.runtime = AgentRuntime(
                config=cfg,
                transcriber=transcriber,
                chunk_planner=chunk_planner,
                synthesizer=synthesizer,
                verifier=verifier,
            )

    def forward(
        self,
        audio_path: str | Path,
        benchmark_path: str | Path | None = None,
        chunk_overrides: ChunkingOverrides | None = None,
        language: str | None = None,
    ) -> PipelineArtifacts:
        cfg = self.runtime.config
        audio_path = Path(audio_path).expanduser().resolve()

        transcript_output = cfg.output_root / "transcripts" / f"{audio_path.stem}.json"
        chunk_output = cfg.output_root / "chunks" / f"{audio_path.stem}.json"
        synth_output_dir = cfg.output_root / "synthesized" / audio_path.stem
        verification_output = cfg.output_root / "reports" / f"{audio_path.stem}.csv"
        tmp_dir = cfg.tmp_dir / audio_path.stem

        transcript = self.runtime.transcriber.transcribe(audio_path=audio_path, language=language)
        _save_transcript(transcript, transcript_output)

        manifest = self.runtime.chunk_planner.plan(
            transcript=transcript,
            audio_path=audio_path,
            overrides=chunk_overrides,
        )
        manifest.transcript_path = transcript_output
        _save_manifest(manifest, chunk_output)

        synthesized_audio = self.runtime.synthesizer.synthesize_manifest(
            manifest=manifest,
            output_dir=synth_output_dir,
            tmp_dir=tmp_dir,
        )

        benchmark_overrides: dict[str, str] | None = None
        if benchmark_path:
            benchmark_overrides = _load_benchmark_overrides(Path(benchmark_path))
            if "*" in benchmark_overrides:
                fallback_text = benchmark_overrides["*"]
                benchmark_overrides = {
                    chunk.chunk_id: fallback_text for chunk in manifest.chunks
                }

        verification_results = self.runtime.verifier.verify(
            VerificationInputs(
                manifest=manifest,
                synthesized_audio=synthesized_audio,
                benchmark_overrides=benchmark_overrides,
            )
        )

        verification_map = {result.chunk_id: result for result in verification_results}
        if self.runtime.config.verification.auto_retry:
            verification_map = self._retry_failed_chunks(
                manifest=manifest,
                synthesized_audio=synthesized_audio,
                verification_map=verification_map,
                benchmark_overrides=benchmark_overrides,
                synth_output_dir=synth_output_dir,
                tmp_dir=tmp_dir,
            )
            verification_results = list(verification_map.values())

        _save_verification(verification_map, verification_output)

        if self.runtime.dry_run:
            self._save_dry_run_report(
                manifest=manifest,
                synthesized_audio=synthesized_audio,
                report_path=cfg.output_root / "reports" / "dry_run" / f"{audio_path.stem}.json",
            )

        return PipelineArtifacts(
            transcript=transcript,
            chunk_manifest=manifest,
            synthesized_audio=synthesized_audio,
            verification=verification_results,
        )

    def _save_dry_run_report(
        self,
        manifest: ChunkManifest,
        synthesized_audio: dict[str, Path],
        report_path: Path,
    ) -> None:
        report_entries = []
        for chunk in manifest.chunks:
            synth_path = synthesized_audio.get(chunk.chunk_id)
            preview = None
            if synth_path and synth_path.exists():
                try:
                    preview = synth_path.read_text()[:240]
                except UnicodeDecodeError:
                    preview = None
            report_entries.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "speakers": chunk.speakers,
                    "synthesized_path": str(synth_path) if synth_path else None,
                    "preview": preview,
                }
            )
        payload = {
            "audio_path": str(manifest.audio_path),
            "chunks": report_entries,
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

    def _retry_failed_chunks(
        self,
        manifest: ChunkManifest,
        synthesized_audio: dict[str, Path],
        verification_map: dict[str, VerificationResult],
        benchmark_overrides: dict[str, str] | None,
        synth_output_dir: Path,
        tmp_dir: Path,
    ) -> dict[str, VerificationResult]:
        retry_cfg = self.runtime.config.verification
        base_voice_guidance = self.runtime.synthesizer.config.voice_guidance
        attempt = 0
        updated_map = verification_map
        while attempt < retry_cfg.retry_limit:
            failed_chunk_ids = [
                chunk_id for chunk_id, result in updated_map.items() if not result.passed
            ]
            if not failed_chunk_ids:
                break
            attempt += 1
            adjusted_voice_guidance = min(1.0, base_voice_guidance + 0.05 * attempt)
            for chunk in manifest.chunks:
                if chunk.chunk_id not in failed_chunk_ids:
                    continue
                new_audio = self.runtime.synthesizer.synthesize_chunk(
                    chunk=chunk,
                    manifest=manifest,
                    output_dir=synth_output_dir,
                    tmp_dir=tmp_dir,
                    voice_guidance=adjusted_voice_guidance,
                )
                synthesized_audio[chunk.chunk_id] = new_audio

            new_results = self.runtime.verifier.verify(
                VerificationInputs(
                    manifest=manifest,
                    synthesized_audio=synthesized_audio,
                    benchmark_overrides=benchmark_overrides,
                )
            )
            updated_map = {result.chunk_id: result for result in new_results}
            if all(result.passed for result in updated_map.values()):
                break
        return updated_map
