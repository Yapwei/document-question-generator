"""Integration tests for the question generation pipeline."""

import tempfile
from pathlib import Path
from unittest.mock import patch

from src.agent import QuestionGeneratorAgent
from src.models import QuestionCase


def test_end_to_end_pipeline():
    """Test complete pipeline from file to output."""
    agent = QuestionGeneratorAgent()
    
    mock_questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is a technique...",
            source_doc="tests/fixtures/sample.md",
            difficulty="easy",
            question_type="what"
        ),
        QuestionCase(
            question="How does RAG work?",
            answer="RAG combines retrieval with generation.",
            context="RAG works by...",
            source_doc="tests/fixtures/sample.md",
            difficulty="medium",
            question_type="how"
        ),
    ]
    
    with patch.object(agent.generator, "generate_questions", return_value=mock_questions):
        questions, stats = agent.generate_from_file("tests/fixtures/sample.md")
    
    assert len(questions) > 0
    assert stats.total_documents == 1
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.json"
        agent.save_results(questions, str(output_path), format="json")
        assert output_path.exists()


def test_batch_processing():
    """Test processing multiple files."""
    agent = QuestionGeneratorAgent()
    
    mock_questions = [
        QuestionCase(
            question="Question 1?",
            answer="Answer 1",
            context="Context 1",
            source_doc="tests/fixtures/sample.md",
            difficulty="easy",
            question_type="what"
        ),
        QuestionCase(
            question="Question 2?",
            answer="Answer 2",
            context="Context 2",
            source_doc="tests/fixtures/multi_paragraph.md",
            difficulty="medium",
            question_type="how"
        ),
    ]
    
    with patch.object(agent.generator, "generate_questions", return_value=mock_questions):
        questions, stats = agent.generate_from_directory("tests/fixtures/")
    
    assert stats.total_documents > 0
    assert stats.total_questions > 0


def test_different_output_formats():
    """Test different output format generation."""
    agent = QuestionGeneratorAgent()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is a technique...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "output.json"
        agent.save_results(questions, str(json_path), format="json")
        assert json_path.exists()
        
        jsonl_path = Path(tmpdir) / "output.jsonl"
        agent.save_results(questions, str(jsonl_path), format="jsonl")
        assert jsonl_path.exists()
        
        deepeval_path = Path(tmpdir) / "output_deepeval.json"
        agent.save_results(questions, str(deepeval_path), format="deepeval")
        assert deepeval_path.exists()