"""
Podcast transcription agent package.

Provides dspy-powered orchestration around transcription, chunk planning,
Index TTS 2 synthesis, and verification.
"""

from .agent.pipeline import PodcastAgent
from .config import AgentConfig
from .models import (
    Chunk,
    ChunkManifest,
    PipelineArtifacts,
    Transcript,
    TranscriptSegment,
    VerificationResult,
)

__all__ = [
    "AgentConfig",
    "PodcastAgent",
    "Transcript",
    "TranscriptSegment",
    "Chunk",
    "ChunkManifest",
    "VerificationResult",
    "PipelineArtifacts",
]
