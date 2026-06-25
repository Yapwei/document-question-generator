"""Question validation for quality control."""

import logging
from typing import Any

from src.config import QualityConfig
from src.models import QuestionCase

logger = logging.getLogger(__name__)


class QuestionValidator:
    """Validate questions for quality requirements."""

    def __init__(self, config: QualityConfig | None = None):
        self.config = config or QualityConfig()

    def validate(self, question: QuestionCase) -> tuple[bool, str]:
        """Validate a single question.
        
        Returns:
            Tuple of (is_valid, reason)
        """
        if not question.answer or not question.answer.strip():
            return False, "Empty answer"
        
        if len(question.answer) < self.config.min_answer_length:
            return False, f"Answer too short (min {self.config.min_answer_length} chars)"
        
        if len(question.answer) > self.config.max_answer_length:
            return False, f"Answer too long (max {self.config.max_answer_length} chars)"
        
        if not question.question or not question.question.strip():
            return False, "Empty question"
        
        if not question.context or not question.context.strip():
            return False, "Empty context"
        
        return True, "Valid"

    def validate_batch(
        self, questions: list[QuestionCase]
    ) -> tuple[list[QuestionCase], dict[str, Any]]:
        """Validate a batch of questions.
        
        Returns:
            Tuple of (valid_questions, stats)
        """
        valid: list[QuestionCase] = []
        invalid_count = 0
        reasons: dict[str, int] = {}
        
        for question in questions:
            is_valid, reason = self.validate(question)
            if is_valid:
                valid.append(question)
            else:
                invalid_count += 1
                reasons[reason] = reasons.get(reason, 0) + 1
                logger.debug(f"Invalid question: {reason}")
        
        stats = {
            "total_count": len(questions),
            "valid_count": len(valid),
            "invalid_count": invalid_count,
            "invalid_reasons": reasons,
        }
        
        return valid, stats

    def check_answer_in_context(self, question: QuestionCase) -> bool:
        """Check if answer content appears in context."""
        answer_lower = question.answer.lower()
        context_lower = question.context.lower()
        
        words = answer_lower.split()
        if not words:
            return False
        
        matching_words = sum(1 for word in words if word in context_lower)
        match_ratio = matching_words / len(words)
        
        return match_ratio >= 0.5