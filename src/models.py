"""Core data models for question generation."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class QuestionCase:
    """A single question with its answer and metadata."""
    question: str
    answer: str
    context: str
    source_doc: str
    difficulty: str
    question_type: str
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = ""
    source_chunk_id: int = 0

    def __post_init__(self):
        if not self.id:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            self.id = f"q_{timestamp}_{hash(self.question) % 10000:04d}"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "context": self.context,
            "source_doc": self.source_doc,
            "difficulty": self.difficulty,
            "question_type": self.question_type,
            "source_chunk_id": self.source_chunk_id,
            "metadata": self.metadata,
        }


@dataclass
class GenerationStats:
    """Statistics about the generation process."""
    total_documents: int = 0
    total_chunks: int = 0
    total_questions: int = 0
    skipped_documents: int = 0
    failed_chunks: int = 0
    duplicates_removed: int = 0
    processing_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "total_documents": self.total_documents,
            "total_chunks": self.total_chunks,
            "total_questions": self.total_questions,
            "skipped_documents": self.skipped_documents,
            "failed_chunks": self.failed_chunks,
            "duplicates_removed": self.duplicates_removed,
            "processing_time": self.processing_time,
        }