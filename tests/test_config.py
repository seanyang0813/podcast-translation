from podcast_agent.config import AgentConfig, TranscriptionConfig


def test_agent_config_roundtrip(tmp_path):
    config = AgentConfig()
    config.transcription.model_size = "small"
    config.chunking.max_chars = 800

    path = tmp_path / "agent.yaml"
    config.dump(path)

    loaded = AgentConfig.load(path)
    assert loaded.transcription.model_size == "small"
    assert loaded.chunking.max_chars == 800
    assert loaded.output_root.resolve() == config.output_root.resolve()


def test_agent_config_from_dict():
    data = {
        "transcription": {"model_size": "tiny", "beam_size": 3},
        "chunking": {"max_duration": 60, "interactive": False},
        "output_root": "./data/out",
        "tmp_dir": "./data/tmp",
    }
    config = AgentConfig.from_dict(data)
    assert isinstance(config.transcription, TranscriptionConfig)
    assert config.transcription.model_size == "tiny"
    assert config.chunking.max_duration == 60
    assert config.output_root.as_posix().endswith("data/out")
