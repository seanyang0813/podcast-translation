from podcast_agent.chunking import ChunkingOverrides, ChunkPlanner
from podcast_agent.config import ChunkingConfig
from podcast_agent.models import Transcript, TranscriptSegment


def make_transcript() -> Transcript:
    segments = [
        TranscriptSegment(
            start=0.0,
            end=12.0,
            text="Welcome to the show.",
            speaker="host",
        ),
        TranscriptSegment(
            start=12.0,
            end=24.0,
            text="今天我们要讨论语言模型。",
            speaker="host",
        ),
        TranscriptSegment(
            start=24.0,
            end=42.0,
            text="Our guest joins with insights.",
            speaker="guest",
        ),
        TranscriptSegment(
            start=42.0,
            end=60.0,
            text="谢谢你的邀请。",
            speaker="guest",
        ),
    ]
    return Transcript(segments=segments, language="mixed")


def test_auto_chunk_respects_duration_and_length(tmp_path):
    config = ChunkingConfig(max_duration=20.0, max_chars=60, interactive=False)
    planner = ChunkPlanner(config=config)
    transcript = make_transcript()

    manifest = planner.plan(transcript=transcript, audio_path=tmp_path / "episode.wav")

    assert len(manifest.chunks) >= 2
    for chunk in manifest.chunks:
        assert chunk.duration <= config.max_duration + 1e-6
        assert len(chunk.text) <= config.max_chars + 5
        assert chunk.speakers  # keep speaker attribution


def test_boundaries_override(tmp_path):
    config = ChunkingConfig(max_duration=120.0, max_chars=1_000, interactive=False)
    planner = ChunkPlanner(config=config)
    transcript = make_transcript()

    boundaries = [(0.0, 24.0), (24.0, 60.0)]
    # Direct boundary extraction should match supplied segments count
    overrides = ChunkingOverrides(boundaries=boundaries, interactive=False, prompts=None)
    manual_manifest = planner.plan(
        transcript=transcript,
        audio_path=tmp_path / "episode.wav",
        overrides=overrides,
    )
    assert len(manual_manifest.chunks) == len(boundaries)
    assert manual_manifest.chunks[0].text.startswith("Welcome")
