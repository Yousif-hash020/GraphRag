
import hashlib

from dataclasses import dataclass
from pathlib import Path

from github_graphrag.parsing.parser import ParsedFile
from github_graphrag.parsing.entity_extractor import (
    ExtractionResult,
    LANGUAGE_RULES,
    normalize_language,
)


# ============================================================
# 1. CODE CHUNK DATA MODEL
# ============================================================

@dataclass(frozen=True)
class CodeChunk:
    """Represents a searchable source-code chunk."""

    chunk_id: str
    content: str

    file_path: str
    language: str

    entity_type: str
    entity_name: str
    qualified_name: str

    start_line: int
    end_line: int

    part_index: int
    total_parts: int

    estimated_tokens: int


# ============================================================
# 2. CONFIGURATION
# ============================================================

CONTAINER_TYPES = {
    "class",
    "interface",
    "struct",
    "enum",
    "trait",
    "impl",
    "module",
    "namespace",
    "type",
}

BODY_TYPES = {
    "block",
    "class_body",
    "declaration_list",
    "field_declaration_list",
}


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def estimate_tokens(text: str) -> int:
    """
    Estimate token count.

    This is an approximate character-based estimate.
    Actual token counts depend on the embedding tokenizer.
    """

    return max(1, (len(text) + 3) // 4)


def get_node_text(node, source: bytes) -> str:
    """Extract source text from a Tree-sitter node."""

    return source[
        node.start_byte:node.end_byte
    ].decode("utf-8", errors="replace")


def walk_tree(node):
    """Iteratively traverse a Tree-sitter syntax tree."""

    stack = [node]

    while stack:

        current = stack.pop()

        yield current

        stack.extend(
            reversed(current.children)
        )


def get_container_body(node):
    """Find the body node of a class or container."""

    body = node.child_by_field_name("body")

    if body is not None:
        return body

    for child in node.named_children:

        if child.type in BODY_TYPES:
            return child

    return None


# ============================================================
# 4. FIND CONTAINER AST NODE
# ============================================================

def find_container_node(
    parsed: ParsedFile,
    entity,
):
    """
    Find the exact Tree-sitter node corresponding
    to an extracted class or container.
    """

    language = normalize_language(
        parsed.language
    )

    rules = LANGUAGE_RULES.get(language)

    if rules is None:
        return None

    container_node_types = {
        node_type
        for node_type, entity_type in rules.definitions.items()
        if entity_type in CONTAINER_TYPES
    }

    for node in walk_tree(
        parsed.tree.root_node
    ):

        if node.type not in container_node_types:
            continue

        node_start = node.start_point.row + 1
        node_end = node.end_point.row + 1

        if (
            node_start == entity.start_line
            and node_end == entity.end_line
        ):
            return node

    return None


# ============================================================
# 5. EXTRACT CONTAINER DOCUMENTATION
# ============================================================

def find_docstring_node(body):
    """
    Find documentation inside a container.

    Supports Python Tree-sitter docstring nodes
    and expression_statement-based string nodes.
    """

    for child in body.named_children:

        if child.type == "comment":
            continue

        if child.type == "docstring":
            return child

        if child.type == "expression_statement":

            for nested in child.named_children:

                if nested.type in {
                    "string",
                    "concatenated_string",
                }:
                    return nested

        # Only the first meaningful statement can be
        # a Python-style docstring.
        break

    return None


def build_container_context(
    parsed: ParsedFile,
    entity,
):
    """
    Create a compact class/container context.

    Includes:
        - Class declaration
        - Opening body delimiter where applicable
        - Class documentation

    Does not include the complete class body,
    preventing duplication of individual methods.
    """

    node = find_container_node(
        parsed,
        entity,
    )

    if node is None:
        return None

    source = parsed.source_bytes

    body = get_container_body(node)

    if body is None:
        return None

    # Extract container declaration.
    header = source[
        node.start_byte:body.start_byte
    ].decode(
        "utf-8",
        errors="replace",
    ).rstrip()

    if not header:
        return None

    # Preserve opening brace for languages such as
    # JavaScript, Java, C++ and C#.
    if body.children:

        first_child = body.children[0]

        if not first_child.is_named:

            opening = get_node_text(
                first_child,
                source,
            )

            if opening in {"{", "begin"}:
                header += " " + opening

    parts = [header]

    end_line = entity.start_line

    # Extract documentation directly from the AST.
    docstring_node = find_docstring_node(body)

    if docstring_node is not None:

        docstring = get_node_text(
            docstring_node,
            source,
        )

        indentation = (
            " " * docstring_node.start_point.column
        )

        parts.append(
            indentation + docstring
        )

        end_line = (
            docstring_node.end_point.row + 1
        )

    elif entity.docstring:

        # Fallback to extracted entity documentation.
        parts.append(entity.docstring)

        end_line = (
            entity.start_line
            + entity.docstring.count("\n")
        )

    content = "\n".join(parts)

    return (
        content,
        entity.start_line,
        end_line,
    )


# ============================================================
# 6. SPLIT LARGE CODE ENTITIES
# ============================================================

def split_large_entity(
    text: str,
    start_line: int,
    max_chars: int,
    overlap_chars: int,
):
    """
    Split large code entities into smaller pieces.

    Preserves line boundaries whenever possible.
    """

    if not text.strip():
        return []

    if len(text) <= max_chars:

        end_line = (
            start_line
            + text.count("\n")
            - int(text.endswith("\n"))
        )

        return [
            (
                text,
                start_line,
                max(start_line, end_line),
            )
        ]

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(
            start + max_chars,
            text_length,
        )

        # Prefer a line boundary.
        if end < text_length:

            newline = text.rfind(
                "\n",
                start,
                end,
            )

            if newline > start + max_chars // 2:
                end = newline + 1

        piece = text[start:end]

        piece_start_line = (
            start_line
            + text[:start].count("\n")
        )

        piece_end_line = (
            piece_start_line
            + piece.count("\n")
            - int(piece.endswith("\n"))
        )

        chunks.append(
            (
                piece,
                piece_start_line,
                max(piece_start_line, piece_end_line),
            )
        )

        if end >= text_length:
            break

        # Calculate next overlapping section.
        next_start = max(
            start + 1,
            end - overlap_chars,
        )

        # Align overlapping section to next line.
        newline = text.find(
            "\n",
            next_start,
            end,
        )

        if newline != -1:
            next_start = newline + 1

        start = next_start

    return chunks


# ============================================================
# 7. GENERATE DETERMINISTIC CHUNK ID
# ============================================================

def create_chunk_id(
    file_path: str,
    qualified_name: str,
    start_line: int,
    part_index: int,
    content: str,
) -> str:
    """Generate a stable SHA-256 chunk identifier."""

    raw = (
        f"{file_path}|"
        f"{qualified_name}|"
        f"{start_line}|"
        f"{part_index}|"
        f"{content}"
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


# ============================================================
# 8. MAIN AST CHUNKING ENGINE
# ============================================================

def chunk_code_file(
    parsed: ParsedFile,
    extraction: ExtractionResult,
    relative_path: str | None = None,
    max_chunk_tokens: int = 1200,
    overlap_tokens: int = 120,
) -> list[CodeChunk]:
    """
    Generate AST-aware chunks from source code.

    Container entities:
        Declaration + documentation only.

    Functions and methods:
        Complete source code, split if oversized.

    Files without extracted entities:
        Fall back to module-level chunking.
    """

    # --------------------------------------------------------
    # Validate configuration
    # --------------------------------------------------------

    if max_chunk_tokens <= 0:
        raise ValueError(
            "max_chunk_tokens must be positive."
        )

    if not 0 <= overlap_tokens < max_chunk_tokens:
        raise ValueError(
            "overlap_tokens must be non-negative "
            "and smaller than max_chunk_tokens."
        )

    # --------------------------------------------------------
    # Prepare source information
    # --------------------------------------------------------

    language = normalize_language(
        parsed.language
    )

    file_path = (
        relative_path
        or (
            parsed.file_path.as_posix()
            if parsed.file_path
            else "<memory>"
        )
    )

    source = parsed.source_bytes.decode(
        "utf-8",
        errors="replace",
    )

    lines = source.splitlines(
        keepends=True
    )

    # Character-based budget with room for metadata.
    max_chars = max_chunk_tokens * 4 - 400

    overlap_chars = overlap_tokens * 4

    if max_chars <= 0:
        raise ValueError(
            "max_chunk_tokens is too small."
        )

    # --------------------------------------------------------
    # Prepare entity records
    # --------------------------------------------------------

    entity_records = []

    for entity in extraction.entities:

        # --------------------------------------------
        # Container entities: class, interface, etc.
        # --------------------------------------------

        if entity.entity_type in CONTAINER_TYPES:

            context = build_container_context(
                parsed,
                entity,
            )

            if context is None:
                continue

            content, start_line, end_line = context

        # --------------------------------------------
        # Function and method entities
        # --------------------------------------------

        else:

            start_line = entity.start_line
            end_line = entity.end_line

            content = "".join(
                lines[start_line - 1:end_line]
            )

        if not content.strip():
            continue

        entity_records.append(
            {
                "entity_type": entity.entity_type,
                "name": entity.name,
                "qualified_name": entity.qualified_name,
                "content": content,
                "start_line": start_line,
                "end_line": end_line,
            }
        )

    # --------------------------------------------------------
    # Fallback for files without extracted entities
    # --------------------------------------------------------

    if not entity_records and source.strip():

        entity_records.append(
            {
                "entity_type": "module",
                "name": Path(file_path).stem,
                "qualified_name": Path(file_path).stem,
                "content": source,
                "start_line": 1,
                "end_line": len(lines),
            }
        )

    # --------------------------------------------------------
    # Generate chunks
    # --------------------------------------------------------

    chunks = []

    for entity in entity_records:

        pieces = split_large_entity(
            text=entity["content"],
            start_line=entity["start_line"],
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )

        total_parts = len(pieces)

        for index, (
            piece,
            piece_start,
            piece_end,
        ) in enumerate(pieces):

            parent_scope = ".".join(
                entity["qualified_name"].split(".")[:-1]
            )

            header = (
                f"Repository file: {file_path}\n"
                f"Language: {language}\n"
                f"Entity type: {entity['entity_type']}\n"
                f"Entity: {entity['qualified_name']}\n"
            )

            if parent_scope:
                header += (
                    f"Enclosing scope: {parent_scope}\n"
                )

            header += (
                f"Source lines: {piece_start}-{piece_end}\n"
                f"Part: {index + 1}/{total_parts}\n\n"
            )

            final_content = header + piece

            # ----------------------------------------
            # Stable chunk ID
            # ----------------------------------------

            chunk_id = create_chunk_id(
                file_path=file_path,
                qualified_name=entity["qualified_name"],
                start_line=piece_start,
                part_index=index,
                content=final_content,
            )

            # ----------------------------------------
            # Create CodeChunk
            # ----------------------------------------

            chunks.append(
                CodeChunk(
                    chunk_id=chunk_id,

                    content=final_content,

                    file_path=file_path,

                    language=language,

                    entity_type=entity["entity_type"],

                    entity_name=entity["name"],

                    qualified_name=entity["qualified_name"],

                    start_line=piece_start,

                    end_line=piece_end,

                    part_index=index,

                    total_parts=total_parts,

                    estimated_tokens=estimate_tokens(
                        final_content
                    ),
                )
            )

    return chunks
