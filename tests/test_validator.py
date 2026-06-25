"""Tests for validator module."""

from src.models import QuestionCase
from src.quality.validator import QuestionValidator
from src.config import QualityConfig


def test_validator_initialization():
    validator = QuestionValidator()
    assert validator is not None


def test_validate_empty_answer():
    validator = QuestionValidator()
    
    question = QuestionCase(
        question="What is RAG?",
        answer="",
        context="RAG is...",
        source_doc="test.md",
        difficulty="easy",
        question_type="what"
    )
    
    is_valid, reason = validator.validate(question)
    assert is_valid is False
    assert "empty" in reason.lower()


def test_validate_short_answer():
    validator = QuestionValidator()
    
    question = QuestionCase(
        question="What is RAG?",
        answer="Yes",
        context="RAG is...",
        source_doc="test.md",
        difficulty="easy",
        question_type="what"
    )
    
    is_valid, reason = validator.validate(question)
    assert is_valid is False


def test_validate_valid_question():
    validator = QuestionValidator()
    
    question = QuestionCase(
        question="What is RAG?",
        answer="RAG is Retrieval-Augmented Generation, a technique that combines retrieval with generation.",
        context="RAG (Retrieval-Augmented Generation) is a technique that combines retrieval with generation.",
        source_doc="test.md",
        difficulty="easy",
        question_type="what"
    )
    
    is_valid, reason = validator.validate(question)
    assert is_valid is True


def test_validate_answer_in_context():
    validator = QuestionValidator()
    
    question = QuestionCase(
        question="What is RAG?",
        answer="Retrieval-Augmented Generation",
        context="RAG stands for Retrieval-Augmented Generation.",
        source_doc="test.md",
        difficulty="easy",
        question_type="what"
    )
    
    is_valid, reason = validator.validate(question)
    assert is_valid is True


def test_validate_long_answer():
    config = QualityConfig(max_answer_length=50)
    validator = QuestionValidator(config)
    
    question = QuestionCase(
        question="What is RAG?",
        answer="A" * 100,
        context="RAG is...",
        source_doc="test.md",
        difficulty="easy",
        question_type="what"
    )
    
    is_valid, reason = validator.validate(question)
    assert is_valid is False


def test_batch_validation():
    validator = QuestionValidator()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
        QuestionCase(
            question="How does RAG work?",
            answer="",
            context="RAG works by...",
            source_doc="test.md",
            difficulty="medium",
            question_type="how"
        ),
    ]
    
    valid_questions, stats = validator.validate_batch(questions)
    assert len(valid_questions) == 1
    assert stats["invalid_count"] == 1