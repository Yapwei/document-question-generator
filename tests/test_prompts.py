"""Tests for prompt templates."""

from src.generator.prompts import PromptTemplates


def test_question_generation_prompt():
    prompt = PromptTemplates.question_generation_prompt(
        chunk="This is a test chunk.",
        num_questions=3
    )
    
    assert "This is a test chunk." in prompt
    assert "3" in prompt
    assert "JSON" in prompt


def test_question_generation_includes_types():
    prompt = PromptTemplates.question_generation_prompt(
        chunk="Test content.",
        num_questions=2
    )
    
    assert "what" in prompt.lower()
    assert "who" in prompt.lower()
    assert "how" in prompt.lower()


def test_difficulty_assessment_prompt():
    prompt = PromptTemplates.difficulty_assessment_prompt(
        question="What is RAG?",
        answer="RAG is Retrieval-Augmented Generation.",
        context="RAG (Retrieval-Augmented Generation) is a technique..."
    )
    
    assert "What is RAG?" in prompt
    assert "easy" in prompt.lower()
    assert "medium" in prompt.lower()
    assert "hard" in prompt.lower()