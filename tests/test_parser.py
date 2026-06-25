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