
from pathlib import Path

from github_graphrag.parsing.parser import parse_file
from github_graphrag.parsing.entity_extractor import extract_entities

from github_graphrag.chunking.ast_chunker import chunk_code_file

from github_graphrag.parsing.document_chunker import (
    chunk_document_file,
)

from github_graphrag.chunking.unified_chunk import (
    combine_chunks,
    get_chunk_statistics,
)


REPOSITORY = Path(
    "data/repositories/pallets__flask-a91ba02537"
)


def test_unified_chunks():

    # ==========================================
    # 1. PROCESS SOURCE CODE
    # ==========================================

    code_path = (
        REPOSITORY / "src/flask/app.py"
    )

    parsed = parse_file(code_path)

    extraction = extract_entities(parsed)

    code_chunks = chunk_code_file(
        parsed=parsed,
        extraction=extraction,
        relative_path="src/flask/app.py",
    )

    # ==========================================
    # 2. PROCESS DOCUMENTATION
    # ==========================================

    document_path = (
        REPOSITORY / "docs/api.rst"
    )

    document_chunks = chunk_document_file(
        file_path=document_path,
        relative_path="docs/api.rst",
    )

    # ==========================================
    # 3. COMBINE EVERYTHING
    # ==========================================

    unified_chunks = combine_chunks(
        code_chunks=code_chunks,
        document_chunks=document_chunks,
    )

    # ==========================================
    # 4. GENERATE STATISTICS
    # ==========================================

    stats = get_chunk_statistics(
        unified_chunks
    )

    print("\n========== UNIFIED CHUNK REPORT ==========")

    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\nFirst 10 unified chunks:")

    for chunk in unified_chunks[:10]:

        print("\n----------------------------")

        print("ID:", chunk.chunk_id[:16])

        print("Source type:", chunk.source_type)

        print("File:", chunk.file_path)

        print("Entity:", chunk.qualified_name)

        print("Section:", chunk.section_title)

        print("Lines:", chunk.start_line, "-", chunk.end_line)

        print("Tokens:", chunk.estimated_tokens)

    # ==========================================
    # 5. VALIDATION
    # ==========================================

    assert stats["code_chunks"] == len(code_chunks)

    assert stats["documentation_chunks"] == len(document_chunks)

    assert stats["total_chunks"] == (
        len(code_chunks) + len(document_chunks)
    )

    assert len({
        chunk.chunk_id
        for chunk in unified_chunks
    }) == len(unified_chunks)

    assert all(
        chunk.to_payload()["content"]
        for chunk in unified_chunks
    )

    assert any(
        chunk.source_type == "code"
        for chunk in unified_chunks
    )

    assert any(
        chunk.source_type == "documentation"
        for chunk in unified_chunks
    )

    print("\nUnified chunk integration test passed!")


if __name__ == "__main__":

    test_unified_chunks()
