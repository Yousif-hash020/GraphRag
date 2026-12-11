
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from github_graphrag.chunking.ast_chunker import CodeChunk
from github_graphrag.parsing.document_chunker import DocumentChunk

# ============================================================
# 1. UNIFIED REPOSITORY CHUNK MODEL
# ============================================================

@dataclass(frozen=True)
class RepositoryChunk:
    """Common representation of code and documentation chunks."""

    chunk_id: str
    content: str

    source_type: Literal["code", "documentation"]

    file_path: str

    start_line: int
    end_line: int

    part_index: int
    total_parts: int

    estimated_tokens: int

    # Code metadata
    language: str | None = None
    entity_type: str | None = None
    entity_name: str | None = None
    qualified_name: str | None = None

    # Documentation metadata
    document_format: str | None = None
    section_title: str | None = None
    section_path: tuple[str, ...] = ()
    entity_id: str | None = None
    parent_scope: str | None = None
    signature: str | None = None

    def to_payload(self) -> dict:
        """Convert chunk metadata into a vector database payload."""

        payload = {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "source_type": self.source_type,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "part_index": self.part_index,
            "total_parts": self.total_parts,
            "estimated_tokens": self.estimated_tokens,
        }

        optional_fields = {
            "language": self.language,
            "entity_type": self.entity_type,
            "entity_name": self.entity_name,
            "qualified_name": self.qualified_name,
            "document_format": self.document_format,
            "section_title": self.section_title,
            "entity_id": self.entity_id,
            "parent_scope": self.parent_scope,
            "signature": self.signature,
        }

        payload.update({
            key: value
            for key, value in optional_fields.items()
            if value is not None
        })

        if self.section_path:
            payload["section_path"] = list(
                self.section_path
            )

        return payload


# ============================================================
# 2. CONVERT CODE CHUNKS
# ============================================================

def normalize_code_chunk(
    chunk: CodeChunk,
) -> RepositoryChunk:
    """Convert AST code chunk into unified format."""

    return RepositoryChunk(
        chunk_id=chunk.chunk_id,
        content=chunk.content,

        source_type="code",

        file_path=chunk.file_path,

        start_line=chunk.start_line,
        end_line=chunk.end_line,

        part_index=chunk.part_index,
        total_parts=chunk.total_parts,

        estimated_tokens=chunk.estimated_tokens,

        language=chunk.language,

        entity_type=chunk.entity_type,
        entity_name=chunk.entity_name,
        qualified_name=chunk.qualified_name,
        entity_id=chunk.entity_id,
        parent_scope=chunk.parent_scope,
        signature=chunk.signature,
    )


# ============================================================
# 3. CONVERT DOCUMENTATION CHUNKS
# ============================================================

def normalize_document_chunk(
    chunk: DocumentChunk,
) -> RepositoryChunk:
    """Convert documentation chunk into unified format."""

    return RepositoryChunk(
        chunk_id=chunk.chunk_id,
        content=chunk.content,

        source_type="documentation",

        file_path=chunk.file_path,

        start_line=chunk.start_line,
        end_line=chunk.end_line,

        part_index=chunk.part_index,
        total_parts=chunk.total_parts,

        estimated_tokens=chunk.estimated_tokens,

        document_format=chunk.document_format,

        section_title=chunk.section_title,
        section_path=chunk.section_path,
    )


# ============================================================
# 4. COMBINE ALL REPOSITORY CHUNKS
# ============================================================

def combine_chunks(
    code_chunks: Sequence[CodeChunk],
    document_chunks: Sequence[DocumentChunk],
) -> list[RepositoryChunk]:
    """
    Combine code and documentation into one collection.

    Every chunk receives the same unified structure.
    """

    unified_chunks = []

    # Convert code chunks
    for chunk in code_chunks:

        unified_chunks.append(
            normalize_code_chunk(chunk)
        )

    # Convert documentation chunks
    for chunk in document_chunks:

        unified_chunks.append(
            normalize_document_chunk(chunk)
        )

    # Validate unique IDs
    chunk_ids = [
        chunk.chunk_id
        for chunk in unified_chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk IDs detected."
        )

    # Validate content
    for chunk in unified_chunks:

        if not chunk.content.strip():
            raise ValueError(
                f"Empty chunk detected: {chunk.chunk_id}"
            )

        if chunk.start_line < 1:
            raise ValueError(
                f"Invalid start line: {chunk.file_path}"
            )

        if chunk.end_line < chunk.start_line:
            raise ValueError(
                f"Invalid line range: {chunk.file_path}"
            )

    # Deterministic ordering
    unified_chunks.sort(
        key=lambda chunk: (
            chunk.file_path.casefold(),
            chunk.start_line,
            chunk.source_type,
            chunk.qualified_name or chunk.section_title or "",
        )
    )

    return unified_chunks


# ============================================================
# 5. COLLECTION STATISTICS
# ============================================================

def get_chunk_statistics(
    chunks: Sequence[RepositoryChunk],
) -> dict:

    code_chunks = [
        chunk for chunk in chunks
        if chunk.source_type == "code"
    ]

    document_chunks = [
        chunk for chunk in chunks
        if chunk.source_type == "documentation"
    ]

    return {
        "total_chunks": len(chunks),

        "code_chunks": len(code_chunks),

        "documentation_chunks": len(document_chunks),

        "unique_files": len({
            chunk.file_path
            for chunk in chunks
        }),

        "total_estimated_tokens": sum(
            chunk.estimated_tokens
            for chunk in chunks
        ),

        "languages": sorted({
            chunk.language
            for chunk in code_chunks
            if chunk.language
        }),

        "document_formats": sorted({
            chunk.document_format
            for chunk in document_chunks
            if chunk.document_format
        }),
    }
