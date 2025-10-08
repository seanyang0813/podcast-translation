from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ChunkingConfig:
    max_duration: float = 120.0
    max_chars: int = 1500
    strategy: str = "semantic"
    interactive: bool = True


@dataclass
class TranscriptionConfig:
    model_size: str = "medium"
    language_detection: bool = True
    beam_size: int = 5
    vad_threshold: float = 0.0
    diarization: bool = False


@dataclass
class SynthesisConfig:
    index_tts_checkpoint: str = "index_tts_2"
    speaker_embedding_cache: str = "./cache/embeddings"
    sample_rate: int = 22050
    voice_guidance: float = 0.8
    reference_strategy: str = "chunk_audio"


@dataclass
class VerificationConfig:
    wer_threshold: float = 0.25
    bleu_threshold: float = 0.50
    cer_threshold: float = 0.20
    auto_retry: bool = True
    retry_limit: int = 1


@dataclass
class AgentConfig:
    transcription: TranscriptionConfig = field(default_factory=TranscriptionConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    synthesis: SynthesisConfig = field(default_factory=SynthesisConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    output_root: Path = Path("./artifacts")
    tmp_dir: Path = Path("./tmp")

    @classmethod
    def load(cls, path: Path) -> AgentConfig:
        data = yaml.safe_load(path.read_text())
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentConfig:
        def hydrate(dataclass_cls, payload: dict[str, Any] | None):
            if payload is None:
                return dataclass_cls()
            return dataclass_cls(**payload)

        return cls(
            transcription=hydrate(TranscriptionConfig, data.get("transcription")),
            chunking=hydrate(ChunkingConfig, data.get("chunking")),
            synthesis=hydrate(SynthesisConfig, data.get("synthesis")),
            verification=hydrate(VerificationConfig, data.get("verification")),
            output_root=Path(data.get("output_root", "./artifacts")).expanduser(),
            tmp_dir=Path(data.get("tmp_dir", "./tmp")).expanduser(),
        )

    def dump(self, path: Path) -> None:
        data = {
            "transcription": vars(self.transcription),
            "chunking": vars(self.chunking),
            "synthesis": vars(self.synthesis),
            "verification": vars(self.verification),
            "output_root": str(self.output_root),
            "tmp_dir": str(self.tmp_dir),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data, sort_keys=False))

    def to_json(self) -> str:
        return json.dumps(
            {
                "transcription": vars(self.transcription),
                "chunking": vars(self.chunking),
                "synthesis": vars(self.synthesis),
                "verification": vars(self.verification),
                "output_root": str(self.output_root),
                "tmp_dir": str(self.tmp_dir),
            },
            indent=2,
        )

