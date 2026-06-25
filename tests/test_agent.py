"""Tests for main agent module."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from src.agent import QuestionGeneratorAgent
from src.config import Config
from src.models import QuestionCase, GenerationStats


def test_agent_initialization():
    agent = QuestionGeneratorAgent()
    assert agent is not None


def test_agent_with_config():
    config = Config()
    agent = QuestionGeneratorAgent(config=config)
    assert agent.config == config


def test_agent_generate_from_file():
    agent = QuestionGeneratorAgent()
    
    mock_questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="Test context",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with patch.object(agent.generator, "generate_questions", return_value=mock_questions):
        with patch.object(agent.validator, "validate_batch") as mock_validate:
            mock_validate.return_value = (mock_questions, {"invalid_count": 0})
            with patch.object(agent.deduplicator, "deduplicate", return_value=mock_questions):
                result, stats = agent.generate_from_file("tests/fixtures/sample.md")
    
    assert len(result) > 0
    assert isinstance(stats, GenerationStats)


def test_agent_save_results():
    agent = QuestionGeneratorAgent()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="Test context",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.json"
        agent.save_results(questions, str(output_path))
        
        assert output_path.exists()


def test_agent_config_from_yaml():
    yaml_content = """
generation:
  questions_per_chunk: 5
output:
  format: jsonl
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        f.flush()
        agent = QuestionGeneratorAgent(config_path=f.name)
    
    assert agent.config.generation.questions_per_chunk == 5
    assert agent.config.output.format == "jsonl"