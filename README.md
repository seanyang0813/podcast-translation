# Podcast Transcription & Voice Cloning Agent

This project orchestrates a multilingual podcast processing pipeline that:
- transcribes longform episodes with Chinese↔English support,
- lets users define semantic or time-based chunks,
- clones the speaker's voice and rebuilds each chunk with the **Index TTS 2** model,
- re-transcribes generated audio and verifies quality by comparing against a benchmark transcript.

`dspy` modules stitch the stages together, giving us a declarative way to express the agent's control flow and to handle error propagation or retries.

## Pipeline Overview

1. **Transcription**  
   `WhisperTranscriber` wraps `faster-whisper` (or any Whisper-compatible backend) to produce bilingual transcripts and speaker segments. The class exposes hooks for diarization metadata so chunkers can identify speaker turns.

2. **User-Guided Chunking**  
   `ChunkPlanner` applies user rules (timestamps, token budgets, semantic boundaries) to split transcripts. It supports:
   - interactive prompts (CLI/Notebook),
   - config files with per-podcast presets,
   - automatic fallbacks when a user skips manual chunking.

3. **TTS & Voice Cloning**  
   `IndexTTS2Synthesizer` feeds chunk text and reference audio slices to the Index TTS 2 voice cloning model. It caches embeddings per speaker and generates audio snippets while exposing metadata (duration, confidence).

4. **Verification**  
   `Verifier` re-transcribes each TTS chunk and compares the result to the benchmark (original transcription or user-provided script) with BLEU/WER/character coverage metrics. It emits structured reports so the agent can flag low-quality segments.
   When verification fails, the agent automatically resynthesizes the chunk with a stronger voice-guidance setting (up to the configured retry limit).

`PodcastAgent` (implemented with `dspy.Module`) composes those primitives: it maintains shared state, handles retries, and produces the final artifact bundle (transcripts, chunk configs, generated audio, verification logs).

## Key Components

| Module | Responsibility |
| --- | --- |
| `transcription/whisper.py` | Whisper/Faster-Whisper integration with bilingual settings |
| `chunking/planner.py` | Apply user rules, build chunk manifests, render prompts |
| `tts/index_tts.py` | Call the Index TTS 2 API / local runner, manage embeddings |
| `verification/metrics.py` | Compute WER/BLEU/SER, structure comparison output |
| `agent/podcast_agent.py` | Orchestrate the workflow via `dspy` |
| `cli/main.py` | Command-line entry point for end-to-end runs |

## Configuration

- `config/base.yaml` defines audio model paths, Whisper settings, verification thresholds, and chunking defaults.
- Users can supply overrides via CLI flags or per-episode config files.
- `examples/chunk_overrides.json` demonstrates manual boundaries.
- `examples/benchmark_template.json` shows how to plug in per-chunk benchmark transcripts.

## Dependencies

- `dspy`: agent orchestration.
- `faster-whisper` (or `openai-whisper` on CPU-only machines).
- `pydub` for audio slicing (install `torchaudio` separately if you prefer Torch-native ops).
- `index-tts-2` (Python wrapper for Index TTS 2).
- Evaluation utilities: `jiwer`, `sacrebleu`, `numpy`, `pandas`.

These live in `pyproject.toml` for reproducible environments.

## Quickstart

```bash
uv venv
source .venv/bin/activate
uv pip install -e .
uv run podcast_agent.cli.main run \
  /path/to/podcast.wav \
  --config config/base.yaml \
  --benchmark data/reference.txt
```

For quick smoke tests without downloading model weights, append `--dry-run` to use simulated components.

Optional chunk overrides can be supplied via JSON:

```jsonc
{
  "boundaries": [
    [0, 120],
    [120, 260]
  ],
  "interactive": false
}
```

and passed to the CLI using `--chunk-overrides examples/chunk_overrides.json`.

## Testing

- Install developer dependencies: `uv pip install -e .[dev]`
- Run the suite: `uv run pytest`
- Lint the codebase: `uv run ruff check src tests`
- The tests stub heavy components (Whisper, Index TTS 2) while exercising chunking, synthesis, and verification behaviour end-to-end.

## Workflow Artefacts

The pipeline produces:
- `transcripts/*.json` bilingual transcripts with timestamps.
- `chunks/*.json` chunk manifests referencing audio slices.
- `synthesized/*.wav` generated speech per chunk.
- `reports/verification.csv` verification scores with pass/fail flags.

Dry-run mode stores chunk synthesis as `.txt` notes and writes `reports/dry_run/*.json` summaries capturing each chunk's preview so you can inspect outputs without generating audio.

## Next Steps

1. Implement the Python packages under `src/`.
2. Wire the modules together with `dspy`.
3. Add CLI / notebook examples and verification dashboards.
