from pathlib import Path

import pytest

from podcast_agent.config import VerificationConfig
from podcast_agent.models import Chunk, ChunkManifest, Transcript, TranscriptSegment
from podcast_agent.verification.metrics import (
    VerificationEngine,
    VerificationInputs,
)


class FakeTranscriber:
    def __init__(self, transcripts: dict[str, str]):
        self.transcripts = transcripts

    def transcribe(self, audio_path: Path) -> Transcript:
        text = self.transcripts.get(audio_path.name, "")
        segment = TranscriptSegment(start=0.0, end=1.0, text=text)
        return Transcript(segments=[segment], language="en")


def make_manifest(tmp_path: Path) -> ChunkManifest:
    audio_path = tmp_path / "episode.wav"
    audio_path.write_bytes(b"fake-audio")
    chunk = Chunk(
        chunk_id="chunk_001",
        start=0.0,
        end=1.0,
        text="hello world",
    )
    return ChunkManifest(audio_path=audio_path, chunks=[chunk])


def test_verification_pass(tmp_path):
    manifest = make_manifest(tmp_path)
    synth_path = tmp_path / "chunk_001.wav"
    synth_path.write_bytes(b"fake")

    transcriber = FakeTranscriber({"chunk_001.wav": "hello world"})
    engine = VerificationEngine(VerificationConfig(), transcriber)
    inputs = VerificationInputs(manifest=manifest, synthesized_audio={"chunk_001": synth_path})

    results = engine.verify(inputs)
    assert results[0].passed
    assert pytest.approx(results[0].wer) == 0.0


def test_verification_fail(tmp_path):
    manifest = make_manifest(tmp_path)
    synth_path = tmp_path / "chunk_001.wav"
    synth_path.write_bytes(b"fake")

    transcriber = FakeTranscriber({"chunk_001.wav": "mismatch text"})
    engine = VerificationEngine(
        VerificationConfig(wer_threshold=0.1, bleu_threshold=0.8),
        transcriber,
    )
    inputs = VerificationInputs(manifest=manifest, synthesized_audio={"chunk_001": synth_path})

    results = engine.verify(inputs)
    assert not results[0].passed
    assert results[0].notes is not None
