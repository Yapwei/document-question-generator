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