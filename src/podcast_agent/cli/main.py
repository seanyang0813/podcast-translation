from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from podcast_agent.agent import PodcastAgent
from podcast_agent.chunking import ChunkingOverrides
from podcast_agent.config import AgentConfig
from podcast_agent.devtools import build_simulated_runtime

app = typer.Typer(help="Multilingual podcast transcription and synthesis agent.")


def _load_config(config_path: Path | None) -> AgentConfig:
    if config_path is None:
        return AgentConfig()
    return AgentConfig.load(config_path)


def _load_chunk_overrides(path: Path | None) -> ChunkingOverrides | None:
    if path is None:
        return None
    data = json.loads(path.read_text())
    return ChunkingOverrides(
        boundaries=data.get("boundaries"),
        interactive=data.get("interactive"),
        prompts=data.get("prompts"),
    )


AudioPathArg = Annotated[Path, typer.Argument(..., help="Path to the podcast audio file.")]
BenchmarkOption = Annotated[
    Path | None,
    typer.Option(
        "--benchmark",
        "-b",
        help="Optional benchmark transcript (txt or chunk-level JSON).",
    ),
]
ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Agent configuration file (YAML)."),
]
ChunkOverrideOption = Annotated[
    Path | None,
    typer.Option(
        "--chunk-overrides",
        "-o",
        help="JSON file describing chunking overrides (boundaries, prompts, interactive flag).",
    ),
]
LanguageOption = Annotated[
    str | None,
    typer.Option("--language", "-l", help="Override automatic language detection."),
]
DryRunOption = Annotated[
    bool,
    typer.Option(
        "--dry-run/--no-dry-run",
        help="Use lightweight simulated components (no heavy models).",
    ),
]


@app.command()
def run(
    audio: AudioPathArg,
    benchmark: BenchmarkOption = None,
    config_path: ConfigOption = None,
    chunk_overrides_path: ChunkOverrideOption = None,
    language: LanguageOption = None,
    dry_run: DryRunOption = False,
) -> None:
    """
    Run the end-to-end DSPy agent on the given podcast audio.
    """
    agent_config = _load_config(config_path)
    overrides = _load_chunk_overrides(chunk_overrides_path)
    if dry_run:
        runtime = build_simulated_runtime(agent_config)
        agent = PodcastAgent(runtime=runtime)
    else:
        agent = PodcastAgent(config=agent_config)
    artifacts = agent.forward(
        audio_path=audio,
        benchmark_path=benchmark,
        chunk_overrides=overrides,
        language=language,
    )
    typer.echo(f"Transcript: {agent_config.output_root / 'transcripts' / f'{audio.stem}.json'}")
    typer.echo(f"Chunks: {agent_config.output_root / 'chunks' / f'{audio.stem}.json'}")
    typer.echo(f"Synthesized audio: {agent_config.output_root / 'synthesized' / audio.stem}")
    typer.echo(f"Verification report: {agent_config.output_root / 'reports' / f'{audio.stem}.csv'}")
    if dry_run:
        typer.echo(
            "Dry-run summary: "
            f"{agent_config.output_root / 'reports' / 'dry_run' / f'{audio.stem}.json'}"
        )
    if not all(result.passed for result in artifacts.verification):
        typer.secho(
            "Some chunks failed verification. Review the report for details.",
            fg=typer.colors.YELLOW,
        )
    else:
        typer.secho("All chunks passed verification thresholds.", fg=typer.colors.GREEN)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
