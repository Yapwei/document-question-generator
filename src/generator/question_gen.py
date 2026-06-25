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