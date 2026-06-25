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