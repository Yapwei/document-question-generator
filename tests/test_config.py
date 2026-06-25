"""Tests for configuration module."""

import tempfile
from pathlib import Path

import yaml

from src.config import Config, GenerationConfig, LLMConfig, OutputConfig, QualityConfig


def test_default_config():
    config = Config()
    assert config.generation.questions_per_chunk == 3
    assert config.quality.enable_dedup is True
    assert config.output.format == "json"
    assert config.llm.model == "gpt-4"


def test_config_from_yaml():
    yaml_content = """
generation:
  questions_per_chunk: 5
quality:
  enable_dedup: false
  similarity_threshold: 0.9
output:
  format: jsonl
llm:
  model: gpt-3.5-turbo
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        f.flush()
        config = Config.from_yaml(f.name)
    
    assert config.generation.questions_per_chunk == 5
    assert config.quality.enable_dedup is False
    assert config.quality.similarity_threshold == 0.9
    assert config.output.format == "jsonl"
    assert config.llm.model == "gpt-3.5-turbo"


def test_quality_config_defaults():
    config = QualityConfig()
    assert config.similarity_threshold == 0.85
    assert config.min_answer_length == 5
    assert config.max_answer_length == 500
    assert config.difficulty_distribution == {"easy": 0.4, "medium": 0.4, "hard": 0.2}


def test_output_config_formats():
    config = OutputConfig()
    assert config.format in ["json", "jsonl", "deepeval"]