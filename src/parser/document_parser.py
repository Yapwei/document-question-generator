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