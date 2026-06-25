"""Tests for deduplication module."""

from src.models import QuestionCase
from src.quality.deduplicator import QuestionDeduplicator


def test_deduplicator_initialization():
    dedup = QuestionDeduplicator()
    assert dedup is not None


def test_exact_duplicate_removal():
    dedup = QuestionDeduplicator(similarity_threshold=0.85)
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    result = dedup.deduplicate(questions)
    assert len(result) == 1


def test_similar_question_removal():
    dedup = QuestionDeduplicator(similarity_threshold=0.85)
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="Answer 1",
            context="Context 1",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
        QuestionCase(
            question="What is RAG technique?",
            answer="Answer 2",
            context="Context 2",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    result = dedup.deduplicate(questions)
    assert len(result) == 1


def test_different_questions_kept():
    dedup = QuestionDeduplicator(similarity_threshold=0.85)
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="Answer 1",
            context="Context 1",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
        QuestionCase(
            question="How does RAG work?",
            answer="Answer 2",
            context="Context 2",
            source_doc="test.md",
            difficulty="medium",
            question_type="how"
        ),
    ]
    
    result = dedup.deduplicate(questions)
    assert len(result) == 2


def test_deduplication_stats():
    dedup = QuestionDeduplicator(similarity_threshold=0.85)
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="Answer",
            context="Context",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
        QuestionCase(
            question="What is RAG?",
            answer="Answer",
            context="Context",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    result, stats = dedup.deduplicate_with_stats(questions)
    assert len(result) == 1
    assert stats["duplicates_removed"] == 1