
from pathlib import Path

from github_graphrag.parsing.parser import parse_file
from github_graphrag.parsing.entity_extractor import extract_entities

from github_graphrag.chunking.ast_chunker import (
    chunk_code_file,
)


def test_flask_code_chunking():

    file_path = Path(
        "data/repositories/pallets__flask-a91ba02537/"
        "src/flask/app.py"
    )

    # Step 1: Parse file
    parsed = parse_file(file_path)

    # Step 2: Extract entities
    extraction = extract_entities(parsed)

    # Step 3: Generate chunks
    chunks = chunk_code_file(
        parsed=parsed,
        extraction=extraction,
        relative_path="src/flask/app.py",
        max_chunk_tokens=1200,
        overlap_tokens=120,
    )

    print("\n========== CHUNKING REPORT ==========")

    print("File:", file_path.name)

    print("Extracted entities:", len(extraction.entities))

    print("Generated chunks:", len(chunks))

    print("\nFirst 10 chunks:")

    for chunk in chunks[:10]:

        print("\n----------------------------")

        print("ID:", chunk.chunk_id[:16])

        print("Entity:", chunk.qualified_name)

        print("Type:", chunk.entity_type)

        print("Lines:", chunk.start_line, "-", chunk.end_line)

        print("Estimated tokens:", chunk.estimated_tokens)

        print("Content preview:")
        print(chunk.content[:250])

    assert len(chunks) > 0

    assert all(
        chunk.chunk_id for chunk in chunks
    )

    assert all(
        chunk.content.strip() for chunk in chunks
    )

    assert all(
        chunk.estimated_tokens > 0 for chunk in chunks
    )


if __name__ == "__main__":

    test_flask_code_chunking()

    print("\nAST chunking test passed!")
