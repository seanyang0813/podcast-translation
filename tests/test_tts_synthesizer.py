import io
import wave
from pathlib import Path

import pytest

from podcast_agent.models import Chunk, ChunkManifest
from podcast_agent.tts.index_tts import IndexTTS2Synthesizer


def write_silence_wav(path: Path, duration_seconds: float = 2.0, sample_rate: int = 22050) -> None:
    frame_count = int(duration_seconds * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        silence_frame = (0).to_bytes(2, byteorder="little", signed=True)
        wf.writeframes(silence_frame * frame_count)


def wav_bytes(duration_seconds: float = 0.5, sample_rate: int = 22050) -> bytes:
    buffer = io.BytesIO()
    frame_count = int(duration_seconds * sample_rate)
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        silence_frame = (0).to_bytes(2, byteorder="little", signed=True)
        wf.writeframes(silence_frame * frame_count)
    return buffer.getvalue()


class DummyClient:
    def __init__(self):
        self.calls = []

    def synthesize(self, text, reference_audio, sample_rate, voice_guidance):
        self.calls.append(
            {
                "text": text,
                "reference_audio": Path(reference_audio),
                "sample_rate": sample_rate,
                "voice_guidance": voice_guidance,
            }
        )
        return wav_bytes(sample_rate=sample_rate)


def test_reference_audio_extraction(tmp_path):
    audio_path = tmp_path / "episode.wav"
    write_silence_wav(audio_path, duration_seconds=4.0)

    chunks = [
        Chunk(chunk_id="chunk_001", start=0.0, end=1.5, text="Hello there!"),
        Chunk(chunk_id="chunk_002", start=1.5, end=3.5, text="欢迎再次收听播客。"),
    ]
    manifest = ChunkManifest(audio_path=audio_path, chunks=chunks)

    client = DummyClient()
    synthesizer = IndexTTS2Synthesizer(client=client)

    outputs = synthesizer.synthesize_manifest(
        manifest=manifest,
        output_dir=tmp_path / "out",
        tmp_dir=tmp_path / "tmp",
    )

    assert set(outputs.keys()) == {"chunk_001", "chunk_002"}
    for chunk in chunks:
        assert chunk.reference_audio is not None
        assert chunk.reference_audio.exists()

    # Client should have been invoked for each chunk with matching references
    assert len(client.calls) == 2
    assert client.calls[0]["reference_audio"].name == "chunk_001_ref.wav"

    # Synthesized files are written
    for path in outputs.values():
        assert path.exists()
        with wave.open(str(path)) as wf:
            assert wf.getnchannels() == 1


def test_reference_cache_reuse(tmp_path):
    audio_path = tmp_path / "episode.wav"
    write_silence_wav(audio_path, duration_seconds=2.0)
    chunk = Chunk(chunk_id="chunk_001", start=0.0, end=1.0, text="Test")
    manifest = ChunkManifest(audio_path=audio_path, chunks=[chunk])

    client = DummyClient()
    synthesizer = IndexTTS2Synthesizer(client=client)

    tmp_dir = tmp_path / "tmp"
    out_dir = tmp_path / "out"
    synthesizer.synthesize_manifest(manifest=manifest, output_dir=out_dir, tmp_dir=tmp_dir)

    reference_path = chunk.reference_audio
    assert reference_path and reference_path.exists()
    initial_mtime = reference_path.stat().st_mtime

    # Second call should reuse existing reference slice without rewriting
    synthesizer.synthesize_manifest(manifest=manifest, output_dir=out_dir, tmp_dir=tmp_dir)
    assert reference_path.stat().st_mtime == pytest.approx(initial_mtime, abs=0.001)
