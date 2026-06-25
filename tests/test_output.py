"""Tests for output formatter module."""

import json
import tempfile
from pathlib import Path

from src.models import QuestionCase
from src.output.formatter import OutputFormatter
from src.config import OutputConfig


def test_formatter_initialization():
    formatter = OutputFormatter()
    assert formatter is not None


def test_format_to_json():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    result = formatter.format_json(questions, source="test.md")
    
    assert "source" in result
    assert "questions" in result
    assert len(result["questions"]) == 1
    assert result["questions"][0]["question"] == "What is RAG?"


def test_format_to_jsonl():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    result = formatter.format_jsonl(questions)
    
    lines = result.strip().split("\n")
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["question"] == "What is RAG?"


def test_format_to_deepeval():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    result = formatter.format_deepeval(questions)
    
    assert len(result) == 1
    assert result[0].input == "What is RAG?"
    assert result[0].expected_output == "RAG is Retrieval-Augmented Generation."


def test_save_to_file():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.json"
        formatter.save(questions, str(output_path), format="json", source="test.md")
        
        assert output_path.exists()
        
        with open(output_path, encoding="utf-8") as f:
            data = json.load(f)
        
        assert data["source"] == "test.md"
        assert len(data["questions"]) == 1


def test_save_jsonl_format():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.jsonl"
        formatter.save(questions, str(output_path), format="jsonl")
        
        assert output_path.exists()
        
        with open(output_path, encoding="utf-8") as f:
            lines = f.readlines()
        
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["question"] == "What is RAG?"