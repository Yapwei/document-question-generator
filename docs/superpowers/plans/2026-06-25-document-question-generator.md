# Document Question Generator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a question generation agent that creates factual questions from Markdown/Txt documents for RAG system testing.

**Architecture:** Multi-stage pipeline with document parsing → question generation → quality filtering → output formatting. Each stage is a separate module with clear interfaces.

**Tech Stack:** Python 3.10+, OpenAI API, deepeval, rapidfuzz, pydantic

---

## File Structure

```
src/
├── __init__.py
├── agent.py              # Main orchestrator, CLI entry point
├── config.py             # Configuration dataclasses
├── models.py             # Core data models (QuestionCase, GenerationStats)
├── parser/
│   ├── __init__.py
│   └── document_parser.py # Document loading and chunking
├── generator/
│   ├── __init__.py
│   ├── question_gen.py   # LLM-based question generation
│   └── prompts.py        # Prompt templates
├── quality/
│   ├── __init__.py
│   ├── deduplicator.py   # Question deduplication
│   └── validator.py      # Quality validation
└── output/
    ├── __init__.py
    └── formatter.py      # Output formatting (JSON/JSONL/deepeval)

tests/
├── fixtures/
│   ├── sample.md
│   ├── empty.md
│   └── multi_paragraph.md
├── test_config.py
├── test_models.py
├── test_parser.py
├── test_generator.py
├── test_quality.py
├── test_output.py
└── test_agent.py

config.yaml               # Example configuration
pyproject.toml            # Project dependencies
```

---

## Task 1: Project Setup

**Files:**
- Create: `pyproject.toml`
- Create: `src/__init__.py`

- [ ] **Step 1: Create pyproject.toml with dependencies**

```toml
[project]
name = "document-question-generator"
version = "0.1.0"
description = "Generate factual questions from documents for RAG testing"
requires-python = ">=3.10"
dependencies = [
    "openai>=1.0.0",
    "deepeval>=0.21.0",
    "rapidfuzz>=3.0.0",
    "pydantic>=2.0.0",
    "chardet>=5.0.0",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0.0",
    "pytest-cov>=4.0.0",
    "pytest-asyncio>=0.21.0",
]

[project.scripts]
dqg = "src.agent:main"

[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["."]
include = ["src*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
python_files = "test_*.py"
python_functions = "test_*"
```

- [ ] **Step 2: Create src/__init__.py**

```python
"""Document Question Generator - Generate factual questions from documents for RAG testing."""

__version__ = "0.1.0"
```

- [ ] **Step 3: Install dependencies**

Run: `pip install -e ".[dev]"`
Expected: Dependencies installed successfully

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml src/__init__.py
git commit -m "chore: initialize project with dependencies"
```

---

## Task 2: Core Data Models

**Files:**
- Create: `src/models.py`
- Create: `tests/__init__.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Write failing test for QuestionCase**

Create: `tests/__init__.py` (empty file)

Create: `tests/test_models.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_models.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'src.models'"

- [ ] **Step 3: Implement QuestionCase and GenerationStats**

Create: `src/models.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_models.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/models.py tests/__init__.py tests/test_models.py
git commit -m "feat: add core data models QuestionCase and GenerationStats"
```

---

## Task 3: Configuration Module

**Files:**
- Create: `src/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: Write failing test for configuration**

Create: `tests/test_config.py`:

```python
"""Tests for configuration module."""

import tempfile
from pathlib import Path

import yaml

from src.config import Config, GenerationConfig, LLMConfig, OutputConfig, QualityConfig


def test_default_config():
    config = Config()
    assert config.generation.questions_per_chunk == 3
    assert config.quality.enable_dedup is True
    assert config.output.format == "json"
    assert config.llm.model == "gpt-4"


def test_config_from_yaml():
    yaml_content = """
generation:
  questions_per_chunk: 5
quality:
  enable_dedup: false
  similarity_threshold: 0.9
output:
  format: jsonl
llm:
  model: gpt-3.5-turbo
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        f.flush()
        config = Config.from_yaml(f.name)
    
    assert config.generation.questions_per_chunk == 5
    assert config.quality.enable_dedup is False
    assert config.quality.similarity_threshold == 0.9
    assert config.output.format == "jsonl"
    assert config.llm.model == "gpt-3.5-turbo"


def test_quality_config_defaults():
    config = QualityConfig()
    assert config.similarity_threshold == 0.85
    assert config.min_answer_length == 5
    assert config.max_answer_length == 500
    assert config.difficulty_distribution == {"easy": 0.4, "medium": 0.4, "hard": 0.2}


def test_output_config_formats():
    config = OutputConfig()
    assert config.format in ["json", "jsonl", "deepeval"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'src.config'"

- [ ] **Step 3: Implement configuration dataclasses**

Create: `src/config.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/config.py tests/test_config.py
git commit -m "feat: add configuration module with YAML support"
```

---

## Task 4: Document Parser Module

**Files:**
- Create: `src/parser/__init__.py`
- Create: `src/parser/document_parser.py`
- Create: `tests/fixtures/sample.md`
- Create: `tests/fixtures/empty.md`
- Create: `tests/fixtures/multi_paragraph.md`
- Create: `tests/test_parser.py`

- [ ] **Step 1: Create test fixtures**

Create: `tests/fixtures/sample.md`:

```markdown
# Introduction to RAG

RAG (Retrieval-Augmented Generation) is a technique that combines information retrieval with language generation.

## How RAG Works

RAG systems work by first retrieving relevant documents from a knowledge base, then using those documents to generate accurate responses.

## Benefits of RAG

The main benefits include improved accuracy, reduced hallucinations, and better domain-specific knowledge.
```

Create: `tests/fixtures/empty.md`:

```markdown
# Empty Document
```

Create: `tests/fixtures/multi_paragraph.md`:

```markdown
# Multi-Section Document

## Section 1

This is the first section with some content. It has multiple sentences that provide context for question generation.

The second paragraph of section 1 continues with more details about the topic.

## Section 2

This section covers a different topic entirely. It also has multiple paragraphs.

Each paragraph can potentially generate different types of questions based on the content provided.

## Section 3

Final section with additional content for testing the chunking mechanism.
```

- [ ] **Step 2: Write failing test for document parser**

Create: `tests/test_parser.py`:

```python
"""Tests for document parser module."""

from pathlib import Path

from src.parser.document_parser import DocumentChunk, DocumentParser


def test_parse_single_file():
    parser = DocumentParser()
    chunks = parser.parse_file("tests/fixtures/sample.md")
    
    assert len(chunks) > 0
    assert all(isinstance(chunk, DocumentChunk) for chunk in chunks)
    assert all(chunk.content for chunk in chunks)


def test_parse_empty_file():
    parser = DocumentParser()
    chunks = parser.parse_file("tests/fixtures/empty.md")
    
    assert len(chunks) == 0


def test_chunk_has_metadata():
    parser = DocumentParser()
    chunks = parser.parse_file("tests/fixtures/sample.md")
    
    for chunk in chunks:
        assert chunk.source_doc == "tests/fixtures/sample.md"
        assert chunk.chunk_id >= 0
        assert isinstance(chunk.metadata, dict)


def test_multi_paragraph_parsing():
    parser = DocumentParser()
    chunks = parser.parse_file("tests/fixtures/multi_paragraph.md")
    
    assert len(chunks) >= 3
    contents = [chunk.content for chunk in chunks]
    assert any("Section 1" in c for c in contents)
    assert any("Section 2" in c for c in contents)


def test_file_not_found():
    parser = DocumentParser()
    try:
        parser.parse_file("nonexistent.md")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass


def test_parse_directory():
    parser = DocumentParser()
    chunks = parser.parse_directory("tests/fixtures/", recursive=False)
    
    assert len(chunks) > 0
    sources = {chunk.source_doc for chunk in chunks}
    assert any("sample.md" in s for s in sources)
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_parser.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'src.parser'"

- [ ] **Step 4: Implement document parser**

Create: `src/parser/__init__.py`:

```python
"""Document parsing module."""

from src.parser.document_parser import DocumentChunk, DocumentParser

__all__ = ["DocumentChunk", "DocumentParser"]
```

Create: `src/parser/document_parser.py`:

```python
"""Document parser for loading and chunking documents."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import chardet

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    """A chunk of document content with metadata."""
    content: str
    source_doc: str
    chunk_id: int
    metadata: dict[str, Any] = field(default_factory=dict)


class DocumentParser:
    """Parser for loading and chunking Markdown and text documents."""

    def __init__(self, min_chunk_size: int = 50, max_chunk_size: int = 1000):
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    def parse_file(self, file_path: str) -> list[DocumentChunk]:
        """Parse a single file into chunks."""
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        if path.suffix not in [".md", ".txt"]:
            logger.warning(f"Unsupported file type: {path.suffix}")
            return []
        
        content = self._read_file(path)
        
        if not content.strip():
            logger.warning(f"Empty file: {file_path}")
            return []
        
        return self._chunk_content(content, str(path))

    def parse_directory(
        self, directory: str, recursive: bool = True
    ) -> list[DocumentChunk]:
        """Parse all supported files in a directory."""
        dir_path = Path(directory)
        
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        all_chunks: list[DocumentChunk] = []
        
        if recursive:
            pattern = "**/*"
        else:
            pattern = "*"
        
        for file_path in dir_path.glob(pattern):
            if file_path.is_file() and file_path.suffix in [".md", ".txt"]:
                chunks = self.parse_file(str(file_path))
                all_chunks.extend(chunks)
        
        return all_chunks

    def _read_file(self, path: Path) -> str:
        """Read file content with automatic encoding detection."""
        with open(path, "rb") as f:
            raw_data = f.read()
        
        detected = chardet.detect(raw_data)
        encoding = detected.get("encoding", "utf-8") or "utf-8"
        
        try:
            return raw_data.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            return raw_data.decode("utf-8", errors="ignore")

    def _chunk_content(self, content: str, source: str) -> list[DocumentChunk]:
        """Split content into chunks based on paragraphs and sections."""
        chunks: list[DocumentChunk] = []
        
        sections = self._split_sections(content)
        
        chunk_id = 0
        for section_title, section_content in sections:
            paragraphs = self._split_paragraphs(section_content)
            
            current_chunk = ""
            for para in paragraphs:
                if len(current_chunk) + len(para) <= self.max_chunk_size:
                    current_chunk += "\n\n" + para if current_chunk else para
                else:
                    if len(current_chunk) >= self.min_chunk_size:
                        chunks.append(DocumentChunk(
                            content=current_chunk.strip(),
                            source_doc=source,
                            chunk_id=chunk_id,
                            metadata={"section": section_title} if section_title else {},
                        ))
                        chunk_id += 1
                    current_chunk = para
            
            if len(current_chunk) >= self.min_chunk_size:
                chunks.append(DocumentChunk(
                    content=current_chunk.strip(),
                    source_doc=source,
                    chunk_id=chunk_id,
                    metadata={"section": section_title} if section_title else {},
                ))
                chunk_id += 1
        
        return chunks

    def _split_sections(self, content: str) -> list[tuple[str, str]]:
        """Split content into sections based on headers."""
        sections: list[tuple[str, str]] = []
        current_title = ""
        current_content: list[str] = []
        
        for line in content.split("\n"):
            if line.startswith("#"):
                if current_content:
                    sections.append((current_title, "\n".join(current_content)))
                current_title = line.lstrip("#").strip()
                current_content = []
            else:
                current_content.append(line)
        
        if current_content:
            sections.append((current_title, "\n".join(current_content)))
        
        return sections

    def _split_paragraphs(self, content: str) -> list[str]:
        """Split content into paragraphs."""
        paragraphs = content.split("\n\n")
        return [p.strip() for p in paragraphs if p.strip()]
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_parser.py -v`
Expected: PASS (6 tests)

- [ ] **Step 6: Commit**

```bash
git add src/parser/ tests/fixtures/ tests/test_parser.py
git commit -m "feat: add document parser module with chunking support"
```

---

## Task 5: Prompt Templates

**Files:**
- Create: `src/generator/__init__.py`
- Create: `src/generator/prompts.py`
- Create: `tests/test_prompts.py`

- [ ] **Step 1: Write failing test for prompt templates**

Create: `tests/test_prompts.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_prompts.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'src.generator'"

- [ ] **Step 3: Implement prompt templates**

Create: `src/generator/__init__.py`:

```python
"""Question generation module."""

from src.generator.prompts import PromptTemplates

__all__ = ["PromptTemplates"]
```

Create: `src/generator/prompts.py`:

```python
"""Prompt templates for LLM-based question generation."""


class PromptTemplates:
    """Collection of prompt templates for question generation."""

    @staticmethod
    def question_generation_prompt(chunk: str, num_questions: int) -> str:
        """Generate prompt for question generation."""
        return f"""Based on the following text, generate {num_questions} factual questions with answers.

Text: {chunk}

Requirements:
- Questions must be answerable directly from the text
- Include different question types (what, who, when, where, how, why)
- Provide concise answers
- Each question should focus on a different piece of information

Output in JSON format:
[
  {{
    "question": "The question text?",
    "answer": "The answer based on the text",
    "question_type": "what|who|when|where|how|why"
  }}
]

Generate exactly {num_questions} questions."""

    @staticmethod
    def difficulty_assessment_prompt(
        question: str, answer: str, context: str
    ) -> str:
        """Generate prompt for difficulty assessment."""
        return f"""Assess the difficulty of answering this question based on the context.

Question: {question}
Answer: {answer}
Context: {context}

Difficulty levels:
- easy: Answer directly appears in the text, single sentence
- medium: Requires understanding context, spans 1-2 sentences
- hard: Requires synthesizing multiple sentences or reasoning

Output only one word: easy, medium, or hard"""

    @staticmethod
    def answerability_check_prompt(question: str, answer: str, context: str) -> str:
        """Generate prompt for checking if answer is supported by context."""
        return f"""Check if the answer is properly supported by the context.

Question: {question}
Answer: {answer}
Context: {context}

Is the answer:
1. Present in the context?
2. Accurate based on the context?
3. Complete and not misleading?

Output only: true or false"""
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_prompts.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/generator/__init__.py src/generator/prompts.py tests/test_prompts.py
git commit -m "feat: add prompt templates for question generation"
```

---

## Task 6: Question Generator Module

**Files:**
- Create: `src/generator/question_gen.py`
- Update: `src/generator/__init__.py`
- Create: `tests/test_generator.py`

- [ ] **Step 1: Write failing test for question generator**

Create: `tests/test_generator.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_generator.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'src.generator.question_gen'"

- [ ] **Step 3: Implement question generator**

Create: `src/generator/question_gen.py`:

```python
"""Question generation using LLM."""

import json
import logging
from typing import Any

from openai import OpenAI

from src.config import Config, LLMConfig
from src.generator.prompts import PromptTemplates
from src.models import QuestionCase
from src.parser.document_parser import DocumentChunk

logger = logging.getLogger(__name__)


class QuestionGenerator:
    """Generate questions from document chunks using LLM."""

    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        self.client = OpenAI()
        self.templates = PromptTemplates()

    def generate_questions(
        self, chunk: DocumentChunk, num_questions: int = 3
    ) -> list[QuestionCase]:
        """Generate questions from a document chunk."""
        prompt = self.templates.question_generation_prompt(
            chunk=chunk.content, num_questions=num_questions
        )
        
        try:
            response = self._call_llm(prompt)
            questions_data = self._parse_response(response)
            
            questions = []
            for idx, q_data in enumerate(questions_data):
                question = QuestionCase(
                    question=q_data.get("question", ""),
                    answer=q_data.get("answer", ""),
                    context=chunk.content,
                    source_doc=chunk.source_doc,
                    difficulty="medium",
                    question_type=q_data.get("question_type", "what"),
                    metadata=chunk.metadata,
                    source_chunk_id=chunk.chunk_id,
                )
                questions.append(question)
            
            return questions
        
        except Exception as e:
            logger.error(f"Failed to generate questions: {e}")
            return []

    def assess_difficulty(self, question: QuestionCase) -> str:
        """Assess the difficulty of a question."""
        prompt = self.templates.difficulty_assessment_prompt(
            question=question.question,
            answer=question.answer,
            context=question.context,
        )
        
        try:
            response = self._call_llm(prompt).strip().lower()
            if response in ["easy", "medium", "hard"]:
                return response
            return "medium"
        except Exception:
            return "medium"

    def _call_llm(self, prompt: str) -> str:
        """Call LLM with prompt and return response."""
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        return response.choices[0].message.content or ""

    def _parse_response(self, response: str) -> list[dict[str, Any]]:
        """Parse LLM response to extract questions."""
        try:
            json_start = response.find("[")
            json_end = response.rfind("]") + 1
            if json_start >= 0 and json_end > json_start:
                json_str = response[json_start:json_end]
                return json.loads(json_str)
            return []
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM response: {e}")
            return []
```

Update: `src/generator/__init__.py`:

```python
"""Question generation module."""

from src.generator.prompts import PromptTemplates
from src.generator.question_gen import QuestionGenerator

__all__ = ["PromptTemplates", "QuestionGenerator"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_generator.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/generator/ tests/test_generator.py
git commit -m "feat: add question generator with LLM integration"
```

---

## Task 7: Quality Module - Deduplication

**Files:**
- Create: `src/quality/__init__.py`
- Create: `src/quality/deduplicator.py`
- Create: `tests/test_deduplicator.py`

- [ ] **Step 1: Write failing test for deduplicator**

Create: `tests/test_deduplicator.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_deduplicator.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'src.quality'"

- [ ] **Step 3: Implement deduplicator**

Create: `src/quality/__init__.py`:

```python
"""Quality control module."""

from src.quality.deduplicator import QuestionDeduplicator

__all__ = ["QuestionDeduplicator"]
```

Create: `src/quality/deduplicator.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_deduplicator.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/quality/ tests/test_deduplicator.py
git commit -m "feat: add question deduplicator with similarity-based detection"
```

---

## Task 8: Quality Module - Validator

**Files:**
- Create: `src/quality/validator.py`
- Update: `src/quality/__init__.py`
- Create: `tests/test_validator.py`

- [ ] **Step 1: Write failing test for validator**

Create: `tests/test_validator.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_validator.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'src.quality.validator'"

- [ ] **Step 3: Implement validator**

Create: `src/quality/validator.py`:

```python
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
```

Update: `src/quality/__init__.py`:

```python
"""Quality control module."""

from src.quality.deduplicator import QuestionDeduplicator
from src.quality.validator import QuestionValidator

__all__ = ["QuestionDeduplicator", "QuestionValidator"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_validator.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add src/quality/ tests/test_validator.py
git commit -m "feat: add question validator with quality checks"
```

---

## Task 9: Output Formatter Module

**Files:**
- Create: `src/output/__init__.py`
- Create: `src/output/formatter.py`
- Create: `tests/test_output.py`

- [ ] **Step 1: Write failing test for output formatter**

Create: `tests/test_output.py`:

```python
"""Tests for output formatter module."""

import json
import tempfile
from pathlib import Path

from src.models import QuestionCase
from src.output.formatter import OutputFormatter
from src.config import OutputConfig


def test_formatter_initialization():
    formatter = OutputFormatter()
    assert formatter is not None


def test_format_to_json():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    result = formatter.format_json(questions, source="test.md")
    
    assert "source" in result
    assert "questions" in result
    assert len(result["questions"]) == 1
    assert result["questions"][0]["question"] == "What is RAG?"


def test_format_to_jsonl():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    result = formatter.format_jsonl(questions)
    
    lines = result.strip().split("\n")
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["question"] == "What is RAG?"


def test_format_to_deepeval():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    result = formatter.format_deepeval(questions)
    
    assert len(result) == 1
    assert result[0].input == "What is RAG?"
    assert result[0].expected_output == "RAG is Retrieval-Augmented Generation."


def test_save_to_file():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.json"
        formatter.save(questions, str(output_path), format="json", source="test.md")
        
        assert output_path.exists()
        
        with open(output_path, encoding="utf-8") as f:
            data = json.load(f)
        
        assert data["source"] == "test.md"
        assert len(data["questions"]) == 1


def test_save_jsonl_format():
    formatter = OutputFormatter()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.jsonl"
        formatter.save(questions, str(output_path), format="jsonl")
        
        assert output_path.exists()
        
        with open(output_path, encoding="utf-8") as f:
            lines = f.readlines()
        
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["question"] == "What is RAG?"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_output.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'src.output'"

- [ ] **Step 3: Implement output formatter**

Create: `src/output/__init__.py`:

```python
"""Output formatting module."""

from src.output.formatter import OutputFormatter

__all__ = ["OutputFormatter"]
```

Create: `src/output/formatter.py`:

```python
"""Output formatter for multiple formats."""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from deepeval.test_case import LLMTestCase

from src.config import OutputConfig
from src.models import QuestionCase

logger = logging.getLogger(__name__)


class OutputFormatter:
    """Format questions in various output formats."""

    def __init__(self, config: OutputConfig | None = None):
        self.config = config or OutputConfig()

    def format_json(
        self, questions: list[QuestionCase], source: str = ""
    ) -> dict[str, Any]:
        """Format questions as JSON structure."""
        return {
            "source": source,
            "generated_at": datetime.now().isoformat(),
            "total_questions": len(questions),
            "questions": [q.to_dict() for q in questions],
        }

    def format_jsonl(self, questions: list[QuestionCase]) -> str:
        """Format questions as JSONL."""
        lines = [json.dumps(q.to_dict(), ensure_ascii=False) for q in questions]
        return "\n".join(lines)

    def format_deepeval(self, questions: list[QuestionCase]) -> list[LLMTestCase]:
        """Format questions as deepeval test cases."""
        test_cases = []
        for q in questions:
            test_case = LLMTestCase(
                input=q.question,
                actual_output="",
                expected_output=q.answer,
                retrieval_context=[q.context],
            )
            test_cases.append(test_case)
        return test_cases

    def save(
        self,
        questions: list[QuestionCase],
        output_path: str,
        format: str = "json",
        source: str = "",
    ) -> None:
        """Save questions to file in specified format."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "json":
            data = self.format_json(questions, source)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        
        elif format == "jsonl":
            data = self.format_jsonl(questions)
            with open(path, "w", encoding="utf-8") as f:
                f.write(data)
        
        elif format == "deepeval":
            data = self.format_deepeval(questions)
            json_data = {
                "source": source,
                "generated_at": datetime.now().isoformat(),
                "total_questions": len(questions),
                "test_cases": [
                    {
                        "input": tc.input,
                        "expected_output": tc.expected_output,
                        "retrieval_context": tc.retrieval_context,
                    }
                    for tc in data
                ],
            }
            with open(path, "w", encoding="utf-8") as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)
        
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Saved {len(questions)} questions to {output_path}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_output.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add src/output/ tests/test_output.py
git commit -m "feat: add output formatter with JSON/JSONL/deepeval support"
```

---

## Task 10: Main Agent Module

**Files:**
- Create: `src/agent.py`
- Create: `tests/test_agent.py`

- [ ] **Step 1: Write failing test for agent**

Create: `tests/test_agent.py`:

```python
"""Tests for main agent module."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from src.agent import QuestionGeneratorAgent
from src.config import Config
from src.models import QuestionCase, GenerationStats


def test_agent_initialization():
    agent = QuestionGeneratorAgent()
    assert agent is not None


def test_agent_with_config():
    config = Config()
    agent = QuestionGeneratorAgent(config=config)
    assert agent.config == config


def test_agent_generate_from_file():
    agent = QuestionGeneratorAgent()
    
    mock_questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="Test context",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with patch.object(agent.generator, "generate_questions", return_value=mock_questions):
        with patch.object(agent.validator, "validate_batch") as mock_validate:
            mock_validate.return_value = (mock_questions, {"invalid_count": 0})
            with patch.object(agent.deduplicator, "deduplicate", return_value=mock_questions):
                result, stats = agent.generate_from_file("tests/fixtures/sample.md")
    
    assert len(result) > 0
    assert isinstance(stats, GenerationStats)


def test_agent_save_results():
    agent = QuestionGeneratorAgent()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="Test context",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.json"
        agent.save_results(questions, str(output_path))
        
        assert output_path.exists()


def test_agent_config_from_yaml():
    yaml_content = """
generation:
  questions_per_chunk: 5
output:
  format: jsonl
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        f.flush()
        agent = QuestionGeneratorAgent(config_path=f.name)
    
    assert agent.config.generation.questions_per_chunk == 5
    assert agent.config.output.format == "jsonl"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_agent.py -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'src.agent'"

- [ ] **Step 3: Implement main agent**

Create: `src/agent.py`:

```python
"""Main agent for orchestrating question generation."""

import argparse
import logging
import time
from pathlib import Path

from src.config import Config
from src.generator.question_gen import QuestionGenerator
from src.models import GenerationStats, QuestionCase
from src.output.formatter import OutputFormatter
from src.parser.document_parser import DocumentParser
from src.quality.deduplicator import QuestionDeduplicator
from src.quality.validator import QuestionValidator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class QuestionGeneratorAgent:
    """Main agent for generating questions from documents."""

    def __init__(self, config: Config | None = None, config_path: str | None = None):
        if config_path:
            self.config = Config.from_yaml(config_path)
        else:
            self.config = config or Config()
        
        self.parser = DocumentParser()
        self.generator = QuestionGenerator(self.config.llm)
        self.validator = QuestionValidator(self.config.quality)
        self.deduplicator = QuestionDeduplicator(
            similarity_threshold=self.config.quality.similarity_threshold
        )
        self.formatter = OutputFormatter(self.config.output)

    def generate_from_file(
        self, file_path: str, num_questions: int | None = None
    ) -> tuple[list[QuestionCase], GenerationStats]:
        """Generate questions from a single file."""
        start_time = time.time()
        
        num_questions = num_questions or self.config.generation.questions_per_chunk
        
        chunks = self.parser.parse_file(file_path)
        
        if not chunks:
            logger.warning(f"No chunks extracted from {file_path}")
            return [], GenerationStats(skipped_documents=1)
        
        all_questions: list[QuestionCase] = []
        failed_chunks = 0
        
        for chunk in chunks:
            try:
                questions = self.generator.generate_questions(
                    chunk, num_questions=num_questions
                )
                all_questions.extend(questions)
            except Exception as e:
                logger.error(f"Failed to generate questions for chunk: {e}")
                failed_chunks += 1
        
        valid_questions, validate_stats = self.validator.validate_batch(all_questions)
        
        if self.config.quality.enable_dedup:
            unique_questions, dedup_stats = self.deduplicator.deduplicate_with_stats(
                valid_questions
            )
            duplicates_removed = dedup_stats["duplicates_removed"]
        else:
            unique_questions = valid_questions
            duplicates_removed = 0
        
        stats = GenerationStats(
            total_documents=1,
            total_chunks=len(chunks),
            total_questions=len(unique_questions),
            skipped_documents=0,
            failed_chunks=failed_chunks,
            duplicates_removed=duplicates_removed,
            processing_time=time.time() - start_time,
        )
        
        logger.info(f"Generated {len(unique_questions)} questions from {file_path}")
        
        return unique_questions, stats

    def generate_from_directory(
        self, directory: str, num_questions: int | None = None
    ) -> tuple[list[QuestionCase], GenerationStats]:
        """Generate questions from all files in a directory."""
        start_time = time.time()
        
        num_questions = num_questions or self.config.generation.questions_per_chunk
        
        all_chunks = self.parser.parse_directory(
            directory, recursive=self.config.input.recursive
        )
        
        if not all_chunks:
            logger.warning(f"No chunks extracted from {directory}")
            return [], GenerationStats(skipped_documents=1)
        
        all_questions: list[QuestionCase] = []
        failed_chunks = 0
        source_docs = {chunk.source_doc for chunk in all_chunks}
        
        for chunk in all_chunks:
            try:
                questions = self.generator.generate_questions(
                    chunk, num_questions=num_questions
                )
                all_questions.extend(questions)
            except Exception as e:
                logger.error(f"Failed to generate questions for chunk: {e}")
                failed_chunks += 1
        
        valid_questions, validate_stats = self.validator.validate_batch(all_questions)
        
        if self.config.quality.enable_dedup:
            unique_questions, dedup_stats = self.deduplicator.deduplicate_with_stats(
                valid_questions
            )
            duplicates_removed = dedup_stats["duplicates_removed"]
        else:
            unique_questions = valid_questions
            duplicates_removed = 0
        
        stats = GenerationStats(
            total_documents=len(source_docs),
            total_chunks=len(all_chunks),
            total_questions=len(unique_questions),
            skipped_documents=0,
            failed_chunks=failed_chunks,
            duplicates_removed=duplicates_removed,
            processing_time=time.time() - start_time,
        )
        
        logger.info(f"Generated {len(unique_questions)} questions from {directory}")
        
        return unique_questions, stats

    def save_results(
        self,
        questions: list[QuestionCase],
        output_path: str,
        format: str | None = None,
        source: str = "",
    ) -> None:
        """Save questions to file."""
        format = format or self.config.output.format
        self.formatter.save(questions, output_path, format=format, source=source)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate questions from documents"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input file or directory path"
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output file path"
    )
    parser.add_argument(
        "--format", "-f",
        choices=["json", "jsonl", "deepeval"],
        default="json",
        help="Output format"
    )
    parser.add_argument(
        "--questions-per-chunk", "-q",
        type=int,
        default=3,
        help="Number of questions to generate per chunk"
    )
    parser.add_argument(
        "--config", "-c",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    agent = QuestionGeneratorAgent(config_path=args.config)
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        questions, stats = agent.generate_from_file(
            str(input_path), num_questions=args.questions_per_chunk
        )
    elif input_path.is_dir():
        questions, stats = agent.generate_from_directory(
            str(input_path), num_questions=args.questions_per_chunk
        )
    else:
        raise FileNotFoundError(f"Input path not found: {args.input}")
    
    agent.save_results(questions, args.output, format=args.format, source=args.input)
    
    print(f"\nGeneration complete!")
    print(f"Total questions: {stats.total_questions}")
    print(f"Total chunks: {stats.total_chunks}")
    print(f"Duplicates removed: {stats.duplicates_removed}")
    print(f"Processing time: {stats.processing_time:.2f}s")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_agent.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add src/agent.py tests/test_agent.py
git commit -m "feat: add main agent with CLI interface"
```

---

## Task 11: Integration Test

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration test**

Create: `tests/test_integration.py`:

```python
"""Integration tests for the question generation pipeline."""

import tempfile
from pathlib import Path
from unittest.mock import patch

from src.agent import QuestionGeneratorAgent
from src.models import QuestionCase


def test_end_to_end_pipeline():
    """Test complete pipeline from file to output."""
    agent = QuestionGeneratorAgent()
    
    mock_questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is a technique...",
            source_doc="tests/fixtures/sample.md",
            difficulty="easy",
            question_type="what"
        ),
        QuestionCase(
            question="How does RAG work?",
            answer="RAG combines retrieval with generation.",
            context="RAG works by...",
            source_doc="tests/fixtures/sample.md",
            difficulty="medium",
            question_type="how"
        ),
    ]
    
    with patch.object(agent.generator, "generate_questions", return_value=mock_questions):
        questions, stats = agent.generate_from_file("tests/fixtures/sample.md")
    
    assert len(questions) > 0
    assert stats.total_documents == 1
    
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.json"
        agent.save_results(questions, str(output_path), format="json")
        assert output_path.exists()


def test_batch_processing():
    """Test processing multiple files."""
    agent = QuestionGeneratorAgent()
    
    mock_questions = [
        QuestionCase(
            question="Question 1?",
            answer="Answer 1",
            context="Context 1",
            source_doc="tests/fixtures/sample.md",
            difficulty="easy",
            question_type="what"
        ),
        QuestionCase(
            question="Question 2?",
            answer="Answer 2",
            context="Context 2",
            source_doc="tests/fixtures/multi_paragraph.md",
            difficulty="medium",
            question_type="how"
        ),
    ]
    
    with patch.object(agent.generator, "generate_questions", return_value=mock_questions):
        questions, stats = agent.generate_from_directory("tests/fixtures/")
    
    assert stats.total_documents > 0
    assert stats.total_questions > 0


def test_different_output_formats():
    """Test different output format generation."""
    agent = QuestionGeneratorAgent()
    
    questions = [
        QuestionCase(
            question="What is RAG?",
            answer="RAG is Retrieval-Augmented Generation.",
            context="RAG is a technique...",
            source_doc="test.md",
            difficulty="easy",
            question_type="what"
        ),
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        json_path = Path(tmpdir) / "output.json"
        agent.save_results(questions, str(json_path), format="json")
        assert json_path.exists()
        
        jsonl_path = Path(tmpdir) / "output.jsonl"
        agent.save_results(questions, str(jsonl_path), format="jsonl")
        assert jsonl_path.exists()
        
        deepeval_path = Path(tmpdir) / "output_deepeval.json"
        agent.save_results(questions, str(deepeval_path), format="deepeval")
        assert deepeval_path.exists()
```

- [ ] **Step 2: Run integration test**

Run: `pytest tests/test_integration.py -v`
Expected: PASS (3 tests)

- [ ] **Step 3: Run all tests**

Run: `pytest tests/ -v`
Expected: All tests pass

- [ ] **Step 4: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add integration tests for complete pipeline"
```

---

## Task 12: Example Configuration and Documentation

**Files:**
- Create: `config.yaml`
- Create: `README.md`

- [ ] **Step 1: Create example configuration file**

Create: `config.yaml`:

```yaml
input:
  path: ./docs/
  recursive: true
  file_extensions:
    - .md
    - .txt

generation:
  questions_per_chunk: 3
  question_types:
    what: 0.4
    who: 0.15
    when: 0.15
    where: 0.1
    how: 0.2

quality:
  enable_dedup: true
  similarity_threshold: 0.85
  min_answer_length: 5
  max_answer_length: 500
  difficulty_distribution:
    easy: 0.4
    medium: 0.4
    hard: 0.2

output:
  format: json
  output_dir: ./output
  include_metadata: true

llm:
  model: gpt-4
  temperature: 0.7
  max_tokens: 2000

retry:
  max_retries: 3
  retry_delay: 1.0
  exponential_backoff: true
```

- [ ] **Step 2: Create README**

Create: `README.md`:

```markdown
# Document Question Generator

Generate factual questions from Markdown and text documents for RAG system testing.

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Start

### Command Line

```bash
# Generate questions from a single file
python -m src.agent --input ./docs/readme.md --output ./output/questions.json

# Generate from a directory
python -m src.agent --input ./docs/ --output ./output/questions.jsonl --format jsonl

# Use configuration file
python -m src.agent --config config.yaml --input ./docs/ --output ./output/questions.json
```

### Python API

```python
from src.agent import QuestionGeneratorAgent

agent = QuestionGeneratorAgent(config_path="config.yaml")
questions, stats = agent.generate_from_file("./docs/readme.md")
agent.save_results(questions, "./output/questions.json")
```

## Configuration

See `config.yaml` for all available options.

## Output Formats

### JSON
```json
{
  "source": "document.md",
  "generated_at": "2026-06-25T10:00:00",
  "total_questions": 50,
  "questions": [...]
}
```

### JSONL
```jsonl
{"id": "q001", "question": "...", "answer": "..."}
{"id": "q002", "question": "...", "answer": "..."}
```

### deepeval
Compatible with deepeval's LLMTestCase format for evaluation.

## Development

```bash
# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## License

MIT
```

- [ ] **Step 3: Commit**

```bash
git add config.yaml README.md
git commit -m "docs: add example configuration and README"
```

---

## Task 13: Final Verification

- [ ] **Step 1: Run full test suite with coverage**

Run: `pytest tests/ -v --cov=src --cov-report=term-missing`
Expected: All tests pass, coverage report generated

- [ ] **Step 2: Verify CLI works**

Run: `python -m src.agent --help`
Expected: Help message displayed

- [ ] **Step 3: Final commit if any fixes needed**

If any issues found, fix and commit.

- [ ] **Step 4: Create git tag for release**

```bash
git tag -a v0.1.0 -m "Release v0.1.0 - Initial implementation"
```

---

## Summary

This plan implements a complete question generation agent with:

- Document parsing (Markdown/Txt)
- LLM-based question generation
- Quality control (deduplication, validation)
- Multiple output formats (JSON, JSONL, deepeval)
- CLI and Python API interfaces
- Comprehensive test coverage

Each task follows TDD with clear test cases before implementation.