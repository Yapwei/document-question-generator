"""Question deduplication using text similarity."""

import logging
from typing import Any

from rapidfuzz import fuzz

from src.models import QuestionCase

logger = logging.getLogger(__name__)


class QuestionDeduplicator:
    """Remove duplicate and near-duplicate questions."""

    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold

    def deduplicate(self, questions: list[QuestionCase]) -> list[QuestionCase]:
        """Remove duplicate questions based on similarity."""
        if not questions:
            return []
        
        unique: list[QuestionCase] = []
        
        for question in questions:
            is_duplicate = False
            for existing in unique:
                similarity = self._calculate_similarity(
                    question.question, existing.question
                )
                if similarity >= self.similarity_threshold:
                    is_duplicate = True
                    logger.debug(
                        f"Duplicate found: '{question.question[:50]}...' "
                        f"(similarity: {similarity:.2f})"
                    )
                    break
            
            if not is_duplicate:
                unique.append(question)
        
        return unique

    def deduplicate_with_stats(
        self, questions: list[QuestionCase]
    ) -> tuple[list[QuestionCase], dict[str, Any]]:
        """Deduplicate and return statistics."""
        original_count = len(questions)
        unique = self.deduplicate(questions)
        duplicates_removed = original_count - len(unique)
        
        stats = {
            "original_count": original_count,
            "unique_count": len(unique),
            "duplicates_removed": duplicates_removed,
        }
        
        return unique, stats

    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts."""
        return fuzz.ratio(text1, text2) / 100.0