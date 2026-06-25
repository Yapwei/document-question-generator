"""Quality control module."""

from src.quality.deduplicator import QuestionDeduplicator
from src.quality.validator import QuestionValidator

__all__ = ["QuestionDeduplicator", "QuestionValidator"]