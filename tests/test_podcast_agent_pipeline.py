import json
import wave
from pathlib import Path

import pytest
from typer.testing import CliRunner

from podcast_agent.agent.pipeline import AgentRuntime, PodcastAgent
from podcast_agent.cli.main import app
from podcast_agent.config import (
    AgentConfig,
    ChunkingConfig,
    SynthesisConfig,
    TranscriptionConfig,
    VerificationConfig,
)
from podcast_agent.devtools import build_simulated_runtime
from podcast_agent.models import (
    Chunk,
    ChunkManifest,
    PipelineArtifacts,
    Transcript,
    TranscriptSegment,
    VerificationResult,
)


def write_silence_wav(path: Path, duration_seconds: float = 1.0, sample_rate: int = 16000) -> None:
    frame_count = int(duration_seconds * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        silence_frame = (0).to_bytes(2, byteorder="little", signed=True)
        wf.writeframes(silence_frame * frame_count)


class FakeTranscriber:
    def transcribe(self, audio_path: Path, language=None, initial_prompt=None) -> Transcript:
        segment = TranscriptSegment(
            start=0.0,
            end=1.0,
            text="hello world",
            speaker="host",
        )
        return Transcript(
            segments=[segment],
            language="en",
            duration=1.0,
            sample_rate=16000,
            source_path=audio_path,
        )


class FakeChunkPlanner:
    def __init__(self):
        self.called = False

    def plan(self, transcript: Transcript, audio_path: Path, overrides=None) -> ChunkManifest:
        self.called = True
        chunk = Chunk(
            chunk_id="chunk_001",
            start=0.0,
            end=1.0,
            text="hello world",
            speakers=["host"],
        )
        return ChunkManifest(audio_path=audio_path, chunks=[chunk])


class FakeSynthesizer:
    def __init__(self):
        self.calls: list[ChunkManifest] = []
        self.config = SynthesisConfig()

    def synthesize_manifest(
        self,
        manifest: ChunkManifest,
        output_dir: Path,
        tmp_dir: Path,
        speaker_id=None,
    ) -> dict[str, Path]:
        self.calls.append(manifest)
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        audio_path = output_dir / "chunk_001.wav"
        write_silence_wav(audio_path, duration_seconds=0.5)
        return {"chunk_001": audio_path}

    def synthesize_chunk(
        self,
        chunk: Chunk,
        manifest: ChunkManifest,
        output_dir: Path,
        tmp_dir: Path,
        voice_guidance: float | None = None,
        speaker_id: str | None = None,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        audio_path = output_dir / f"{chunk.chunk_id}.wav"
        write_silence_wav(audio_path, duration_seconds=0.5)
        return audio_path


class AdaptiveSynthesizer:
    def __init__(self, base_voice_guidance: float = 0.85):
        self.config = SynthesisConfig(voice_guidance=base_voice_guidance)
        self.voice_guidance_history: list[float] = []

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
            outputs[chunk.chunk_id] = self.synthesize_chunk(
                chunk=chunk,
                manifest=manifest,
                output_dir=output_dir,
                tmp_dir=tmp_dir,
                voice_guidance=self.config.voice_guidance,
            )
        return outputs

    def synthesize_chunk(
        self,
        chunk: Chunk,
        manifest: ChunkManifest,
        output_dir: Path,
        tmp_dir: Path,
        voice_guidance: float | None = None,
        speaker_id: str | None = None,
    ) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        guidance = voice_guidance if voice_guidance is not None else self.config.voice_guidance
        self.voice_guidance_history.append(guidance)
        content = "pass" if guidance >= 0.95 else "fail"
        out_path = output_dir / f"{chunk.chunk_id}.txt"
        out_path.write_text(content)
        return out_path


class AdaptiveVerificationEngine:
    def __init__(self):
        self.calls = 0

    def verify(self, inputs) -> list[VerificationResult]:
        self.calls += 1
        results: list[VerificationResult] = []
        for chunk in inputs.manifest.chunks:
            text = inputs.synthesized_audio[chunk.chunk_id].read_text()
            passed = text == "pass"
            notes = None if passed else "Mismatch"
            results.append(
                VerificationResult(
                    chunk_id=chunk.chunk_id,
                    wer=0.0 if passed else 1.0,
                    bleu=1.0 if passed else 0.0,
                    cer=0.0 if passed else 1.0,
                    passed=passed,
                    notes=notes,
                )
            )
        return results


class FakeVerificationEngine:
    def __init__(self):
        self.inputs = None

    def verify(self, inputs) -> list[VerificationResult]:
        self.inputs = inputs
        return [
            VerificationResult(
                chunk_id="chunk_001",
                wer=0.0,
                bleu=1.0,
                cer=0.0,
                passed=True,
                notes=None,
            )
        ]


def test_podcast_agent_pipeline_end_to_end(tmp_path):
    audio_path = tmp_path / "episode.wav"
    write_silence_wav(audio_path)

    config = AgentConfig(
        transcription=TranscriptionConfig(),
        chunking=ChunkingConfig(interactive=False),
        synthesis=SynthesisConfig(),
        verification=VerificationConfig(),
        output_root=tmp_path / "artifacts",
        tmp_dir=tmp_path / "tmp",
    )

    runtime = AgentRuntime(
        config=config,
        transcriber=FakeTranscriber(),
        chunk_planner=FakeChunkPlanner(),
        synthesizer=FakeSynthesizer(),
        verifier=FakeVerificationEngine(),
    )

    agent = PodcastAgent(runtime=runtime)

    artifacts: PipelineArtifacts = agent.forward(audio_path=audio_path)

    transcript_path = config.output_root / "transcripts" / f"{audio_path.stem}.json"
    manifest_path = config.output_root / "chunks" / f"{audio_path.stem}.json"
    verification_path = config.output_root / "reports" / f"{audio_path.stem}.csv"
    assert transcript_path.exists()
    assert manifest_path.exists()
    assert verification_path.exists()

    transcript_payload = json.loads(transcript_path.read_text())
    assert transcript_payload["segments"][0]["text"] == "hello world"

    manifest_payload = json.loads(manifest_path.read_text())
    assert manifest_payload["chunks"][0]["chunk_id"] == "chunk_001"

    csv_lines = verification_path.read_text().splitlines()
    assert csv_lines[0].startswith("chunk_id")
    assert "chunk_001" in csv_lines[1]

    assert artifacts.verification[0].passed


def test_podcast_agent_auto_retry(tmp_path):
    audio_path = tmp_path / "episode.wav"
    audio_path.write_text("placeholder-audio")

    config = AgentConfig(
        transcription=TranscriptionConfig(),
        chunking=ChunkingConfig(interactive=False),
        synthesis=SynthesisConfig(voice_guidance=0.85),
        verification=VerificationConfig(auto_retry=True, retry_limit=2),
        output_root=tmp_path / "artifacts",
        tmp_dir=tmp_path / "tmp",
    )

    runtime = AgentRuntime(
        config=config,
        transcriber=FakeTranscriber(),
        chunk_planner=FakeChunkPlanner(),
        synthesizer=AdaptiveSynthesizer(base_voice_guidance=0.85),
        verifier=AdaptiveVerificationEngine(),
    )

    agent = PodcastAgent(runtime=runtime)
    artifacts = agent.forward(audio_path=audio_path)

    synth_history = runtime.synthesizer.voice_guidance_history
    assert synth_history[0] == pytest.approx(0.85)
    assert synth_history[-1] >= 0.90
    assert all(result.passed for result in artifacts.verification)


def test_simulated_runtime(tmp_path):
    audio_path = tmp_path / "episode.wav"
    audio_path.write_text("placeholder audio")
    audio_path.with_suffix(".txt").write_text("Hello world. Another simulated snippet.")

    config = AgentConfig(
        transcription=TranscriptionConfig(),
        chunking=ChunkingConfig(interactive=False),
        synthesis=SynthesisConfig(),
        verification=VerificationConfig(auto_retry=False),
        output_root=tmp_path / "artifacts",
        tmp_dir=tmp_path / "tmp",
    )

    runtime = build_simulated_runtime(config)
    agent = PodcastAgent(runtime=runtime)
    artifacts = agent.forward(audio_path=audio_path)

    assert artifacts.transcript.segments
    assert all(path.suffix == ".txt" for path in artifacts.synthesized_audio.values())
    assert all(result.passed for result in artifacts.verification)

    report_path = config.output_root / "reports" / "dry_run" / f"{audio_path.stem}.json"
    assert report_path.exists()
    report_payload = json.loads(report_path.read_text())
    assert report_payload["audio_path"].endswith("episode.wav")
    assert report_payload["chunks"][0]["preview"].startswith("SYNTH:")


def test_cli_dry_run(tmp_path, monkeypatch):
    audio_path = tmp_path / "episode.wav"
    audio_path.write_text("placeholder audio")
    audio_path.with_suffix(".txt").write_text("Hello world. CLI dry run sample.")

    config = AgentConfig(output_root=tmp_path / "artifacts", tmp_dir=tmp_path / "tmp")
    config_path = tmp_path / "config.yaml"
    config.dump(config_path)

    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            str(audio_path),
            "--config",
            str(config_path),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0

    transcript_path = config.output_root / "transcripts" / f"{audio_path.stem}.json"
    synth_dir = config.output_root / "synthesized" / audio_path.stem
    dry_run_report = config.output_root / "reports" / "dry_run" / f"{audio_path.stem}.json"
    assert transcript_path.exists()
    assert synth_dir.exists()
    assert dry_run_report.exists()
    payload = json.loads(dry_run_report.read_text())
    assert payload["chunks"]
