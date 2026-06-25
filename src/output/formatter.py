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