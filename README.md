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