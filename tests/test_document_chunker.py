
from pathlib import Path
import sys

from github_graphrag.parsing.document_chunker import (
    chunk_document_file,
    chunk_document_text,
)


REPOSITORY = Path(
    "data/repositories/pallets__flask-a91ba02537"
)


def test_rst_document():

    file_path = REPOSITORY / "docs" / "api.rst"

    chunks = chunk_document_file(
        file_path=file_path,
        relative_path="docs/api.rst",
        max_chunk_tokens=900,
        overlap_tokens=100,
    )

    print("\n========== RST DOCUMENT REPORT ==========")

    print("File:", file_path.name)

    print("Generated chunks:", len(chunks))

    print("\nFirst 5 chunks:")

    for chunk in chunks[:5]:

        print("\n----------------------------")

        print("ID:", chunk.chunk_id[:16])

        print("Section:", chunk.section_title)

        print("Section path:", " > ".join(chunk.section_path))

        print(
            "Lines:",
            chunk.start_line,
            "-",
            chunk.end_line,
        )

        print("Estimated tokens:", chunk.estimated_tokens)

        print("Preview:")
        print(chunk.content[:300])

    assert len(chunks) > 0

    assert all(
        chunk.content.strip()
        for chunk in chunks
    )


def test_markdown_document():

    markdown = """# Universal GitHub GraphRAG

This project indexes GitHub repositories.

## Installation

Install the dependencies.

```bash
uv sync
```

## Architecture

### Ingestion

Loads repository files.

### Parsing

Extracts code entities.

## Retrieval

Retrieves relevant chunks.
"""

    chunks = chunk_document_text(
        text=markdown,
        file_path="README.md",
        document_format="markdown",
        max_chunk_tokens=200,
        overlap_tokens=20,
    )

    print("\n========== MARKDOWN DOCUMENT REPORT ==========")

    print("Generated chunks:", len(chunks))

    for chunk in chunks:

        print(
            chunk.section_path,
            "|",
            chunk.start_line,
            "-",
            chunk.end_line,
        )

    assert len(chunks) > 0

    assert any(
        "Installation" in chunk.section_path
        for chunk in chunks
    )

    assert any(
        "Ingestion" in chunk.section_path
        for chunk in chunks
    )


if __name__ == "__main__":

    test_rst_document()

    test_markdown_document()

    print("\nAll document chunking tests passed!")
