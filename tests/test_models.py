"""Tests for core data models."""

from src.models import QuestionCase, GenerationStats


def test_question_case_creation():
    case = QuestionCase(
        question="What is RAG?",
        answer="RAG is Retrieval-Augmented Generation",
        context="RAG (Retrieval-Augmented Generation) is a technique...",
        source_doc="doc.md",
        difficulty="easy",
        question_type="what",
        metadata={"chunk_id": 1}
    )
    assert case.question == "What is RAG?"
    assert case.answer == "RAG is Retrieval-Augmented Generation"
    assert case.difficulty == "easy"
    assert case.question_type == "what"


def test_generation_stats_creation():
    stats = GenerationStats(
        total_documents=5,
        total_chunks=20,
        total_questions=50,
        skipped_documents=1,
        failed_chunks=2,
        duplicates_removed=5,
        processing_time=10.5
    )
    assert stats.total_documents == 5
    assert stats.total_questions == 50
    assert stats.duplicates_removed == 5