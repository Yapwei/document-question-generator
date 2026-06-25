"""Tests for question generator module."""

from unittest.mock import MagicMock, patch

from src.generator.question_gen import QuestionGenerator
from src.models import QuestionCase
from src.parser.document_parser import DocumentChunk
from src.config import Config, LLMConfig


def test_generator_initialization():
    generator = QuestionGenerator()
    assert generator is not None


def test_generate_questions_from_chunk():
    generator = QuestionGenerator()
    
    chunk = DocumentChunk(
        content="RAG is a technique that combines retrieval with generation.",
        source_doc="test.md",
        chunk_id=0
    )
    
    mock_response = '''[
        {"question": "What is RAG?", "answer": "A technique combining retrieval with generation", "question_type": "what"},
        {"question": "How does RAG work?", "answer": "It combines retrieval with generation", "question_type": "how"}
    ]'''
    
    with patch.object(generator, "_call_llm", return_value=mock_response):
        questions = generator.generate_questions(chunk, num_questions=2)
    
    assert len(questions) == 2
    assert all(isinstance(q, QuestionCase) for q in questions)
    assert questions[0].question_type in ["what", "who", "when", "where", "how", "why"]


def test_generate_questions_empty_response():
    generator = QuestionGenerator()
    
    chunk = DocumentChunk(
        content="Some content.",
        source_doc="test.md",
        chunk_id=0
    )
    
    with patch.object(generator, "_call_llm", return_value="[]"):
        questions = generator.generate_questions(chunk, num_questions=2)
    
    assert len(questions) == 0


def test_generate_questions_malformed_response():
    generator = QuestionGenerator()
    
    chunk = DocumentChunk(
        content="Some content.",
        source_doc="test.md",
        chunk_id=0
    )
    
    with patch.object(generator, "_call_llm", return_value="invalid json"):
        questions = generator.generate_questions(chunk, num_questions=2)
    
    assert len(questions) == 0