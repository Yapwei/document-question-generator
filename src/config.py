"""Configuration management for question generation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class GenerationConfig:
    """Configuration for question generation."""
    questions_per_chunk: int = 3
    question_types: dict[str, float] = field(default_factory=lambda: {
        "what": 0.4,
        "who": 0.15,
        "when": 0.15,
        "where": 0.1,
        "how": 0.2,
    })


@dataclass
class QualityConfig:
    """Configuration for quality control."""
    enable_dedup: bool = True
    similarity_threshold: float = 0.85
    min_answer_length: int = 5
    max_answer_length: int = 500
    difficulty_distribution: dict[str, float] = field(
        default_factory=lambda: {"easy": 0.4, "medium": 0.4, "hard": 0.2}
    )


@dataclass
class OutputConfig:
    """Configuration for output formatting."""
    format: Literal["json", "jsonl", "deepeval"] = "json"
    output_dir: str = "./output"
    include_metadata: bool = True


@dataclass
class LLMConfig:
    """Configuration for LLM calls."""
    model: str = "gpt-4"
    temperature: float = 0.7
    max_tokens: int = 2000


@dataclass
class InputConfig:
    """Configuration for input processing."""
    path: str = "."
    recursive: bool = True
    file_extensions: list[str] = field(default_factory=lambda: [".md", ".txt"])


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_retries: int = 3
    retry_delay: float = 1.0
    exponential_backoff: bool = True


@dataclass
class Config:
    """Main configuration class."""
    input: InputConfig = field(default_factory=InputConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        
        return cls(
            input=InputConfig(**data.get("input", {})),
            generation=GenerationConfig(**data.get("generation", {})),
            quality=QualityConfig(**data.get("quality", {})),
            output=OutputConfig(**data.get("output", {})),
            llm=LLMConfig(**data.get("llm", {})),
            retry=RetryConfig(**data.get("retry", {})),
        )

    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        data = {
            "input": self.input.__dict__,
            "generation": self.generation.__dict__,
            "quality": self.quality.__dict__,
            "output": self.output.__dict__,
            "llm": self.llm.__dict__,
            "retry": self.retry.__dict__,
        }
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False)