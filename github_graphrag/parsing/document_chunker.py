
import hashlib
import re

from dataclasses import dataclass
from pathlib import Path


# ============================================================
# 1. DOCUMENT CHUNK MODEL
# ============================================================

@dataclass(frozen=True)
class DocumentChunk:
    """Represents a searchable documentation chunk."""

    chunk_id: str
    content: str

    file_path: str
    document_format: str

    section_title: str
    section_path: tuple[str, ...]

    start_line: int
    end_line: int

    part_index: int
    total_parts: int

    estimated_tokens: int


@dataclass(frozen=True)
class Heading:
    """Represents a detected document heading."""

    start: int
    end: int
    level: int
    title: str


@dataclass(frozen=True)
class DocumentSection:
    """Represents a logical documentation section."""

    title: str
    section_path: tuple[str, ...]
    content: str
    start_line: int


# ============================================================
# 2. CONFIGURATION
# ============================================================

RST_ADORNMENTS = {
    "=": 1,
    "-": 2,
    "~": 3,
    "^": 4,
    '"': 5,
    "'": 6,
    "+": 7,
    "*": 8,
    "#": 9,
    "<": 10,
    ">": 11,
    "_": 12,
    "`": 13,
}


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def estimate_tokens(text: str) -> int:
    """Approximate token count."""

    return max(1, (len(text) + 3) // 4)


def detect_document_format(
    file_path: str | Path,
) -> str:

    extension = Path(file_path).suffix.lower()

    if extension in {".md", ".markdown", ".mdown"}:
        return "markdown"

    if extension == ".rst":
        return "rst"

    return "text"


def create_document_chunk_id(
    file_path: str,
    section_path: tuple[str, ...],
    start_line: int,
    part_index: int,
    content: str,
) -> str:

    raw = (
        f"{file_path}|"
        f"{section_path}|"
        f"{start_line}|"
        f"{part_index}|"
        f"{content}"
    )

    return hashlib.sha256(
        raw.encode("utf-8")
    ).hexdigest()


# ============================================================
# 4. HEADING DETECTION
# ============================================================

def get_adornment(line: str) -> str | None:

    stripped = line.strip()

    if len(stripped) < 2:
        return None

    if len(set(stripped)) != 1:
        return None

    character = stripped[0]

    if character in RST_ADORNMENTS:
        return character

    return None


def detect_headings(
    lines: list[str],
    document_format: str,
) -> list[Heading]:
    """
    Detect headings in Markdown and RST documents.

    Supports:
        Markdown ATX headings: # Heading
        Markdown Setext headings
        RST underline headings
        RST overline + underline headings

    Ignores Markdown fenced code blocks.
    """

    headings = []

    index = 0
    inside_fence = False
    fence_character = None
    fence_length = 0

    consumed = set()

    while index < len(lines):

        line = lines[index]

        # --------------------------------------------
        # Handle Markdown code fences
        # --------------------------------------------

        if document_format == "markdown":

            fence_match = re.match(
                r"^\s{0,3}(`{3,}|~{3,})",
                line,
            )

            if fence_match:

                marker = fence_match.group(1)

                if not inside_fence:

                    inside_fence = True
                    fence_character = marker[0]
                    fence_length = len(marker)

                elif (
                    marker[0] == fence_character
                    and len(marker) >= fence_length
                ):

                    inside_fence = False
                    fence_character = None
                    fence_length = 0

                index += 1
                continue

            if inside_fence:
                index += 1
                continue

        if index in consumed:
            index += 1
            continue

        # --------------------------------------------
        # Markdown ATX headings
        # --------------------------------------------

        if document_format == "markdown":

            match = re.match(
                r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$",
                line,
            )

            if match:

                headings.append(
                    Heading(
                        start=index,
                        end=index,
                        level=len(match.group(1)),
                        title=match.group(2).strip(),
                    )
                )

                index += 1
                continue

        # --------------------------------------------
        # RST overline + title + underline
        # --------------------------------------------

        if (
            document_format == "rst"
            and index + 2 < len(lines)
        ):

            overline = get_adornment(lines[index])

            title = lines[index + 1].strip()

            underline = get_adornment(
                lines[index + 2]
            )

            if (
                overline is not None
                and overline == underline
                and title
                and len(lines[index].strip()) >= len(title)
                and len(lines[index + 2].strip()) >= len(title)
            ):

                headings.append(
                    Heading(
                        start=index,
                        end=index + 2,
                        level=RST_ADORNMENTS[overline],
                        title=title,
                    )
                )

                consumed.add(index + 2)

                index += 3
                continue

        # --------------------------------------------
        # Markdown Setext / RST underline headings
        # --------------------------------------------

        if index + 1 < len(lines):

            title = line.strip()

            adornment = get_adornment(
                lines[index + 1]
            )

            if title and adornment:

                valid_heading = False
                level = 0

                if document_format == "markdown":

                    if adornment in {"=", "-"}:

                        valid_heading = True

                        level = (
                            1 if adornment == "=" else 2
                        )

                elif document_format == "rst":

                    if (
                        len(lines[index + 1].strip())
                        >= len(title)
                    ):

                        valid_heading = True

                        level = RST_ADORNMENTS[
                            adornment
                        ]

                if valid_heading:

                    headings.append(
                        Heading(
                            start=index,
                            end=index + 1,
                            level=level,
                            title=title,
                        )
                    )

                    consumed.add(index + 1)

                    index += 2
                    continue

        index += 1

    return headings


# ============================================================
# 5. DOCUMENT SECTION BUILDER
# ============================================================

def build_document_sections(
    text: str,
    document_format: str,
) -> list[DocumentSection]:
    """
    Divide documents into heading-based sections.

    Each section stops at the next heading,
    avoiding duplication between parent and child sections.
    """

    lines = text.splitlines(keepends=True)

    if not lines:
        return []

    headings = detect_headings(
        lines,
        document_format,
    )

    sections = []

    # --------------------------------------------
    # No headings: treat document as one section
    # --------------------------------------------

    if not headings:

        if text.strip():

            sections.append(
                DocumentSection(
                    title="Document",
                    section_path=("Document",),
                    content=text,
                    start_line=1,
                )
            )

        return sections

    # --------------------------------------------
    # Handle introductory content
    # --------------------------------------------

    first_heading = headings[0]

    if first_heading.start > 0:

        preamble = "".join(
            lines[:first_heading.start]
        )

        if preamble.strip():

            sections.append(
                DocumentSection(
                    title="Introduction",
                    section_path=("Introduction",),
                    content=preamble,
                    start_line=1,
                )
            )

    # --------------------------------------------
    # Build heading hierarchy
    # --------------------------------------------

    hierarchy = []

    for index, heading in enumerate(headings):

        # Remove previous headings at the same
        # or deeper level.
        while (
            hierarchy
            and hierarchy[-1][0] >= heading.level
        ):

            hierarchy.pop()

        hierarchy.append(
            (heading.level, heading.title)
        )

        section_path = tuple(
            title
            for _, title in hierarchy
        )

        # End section at the next heading.
        if index + 1 < len(headings):

            section_end = headings[index + 1].start

        else:

            section_end = len(lines)

        section_content = "".join(
            lines[heading.start:section_end]
        )

        if not section_content.strip():
            continue

        sections.append(
            DocumentSection(
                title=heading.title,
                section_path=section_path,
                content=section_content,
                start_line=heading.start + 1,
            )
        )

    return sections


# ============================================================
# 6. SPLIT LARGE DOCUMENT SECTIONS
# ============================================================

def split_document_section(
    text: str,
    start_line: int,
    max_chars: int,
    overlap_chars: int,
):
    """
    Split large sections while preferring paragraph
    and line boundaries.

    Code fences are kept together when they fit inside
    a chunk, but oversized blocks may be split.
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

        if end < text_length:

            minimum_boundary = (
                start + max_chars // 2
            )

            # Prefer paragraph boundary.
            paragraph = text.rfind(
                "\n\n",
                minimum_boundary,
                end,
            )

            if paragraph != -1:

                end = paragraph + 2

            else:

                # Otherwise prefer line boundary.
                newline = text.rfind(
                    "\n",
                    minimum_boundary,
                    end,
                )

                if newline != -1:
                    end = newline + 1

        piece = text[start:end]

        piece_start_line = (
            start_line
            + text[:start].count("\n")
        )

        piece_end_line = (
            start_line
            + text[:end].count("\n")
            - int(
                end > start
                and text[end - 1:end] == "\n"
            )
        )

        chunks.append(
            (
                piece,
                piece_start_line,
                max(
                    piece_start_line,
                    piece_end_line,
                ),
            )
        )

        if end >= text_length:
            break

        next_start = max(
            start + 1,
            end - overlap_chars,
        )

        # Align next chunk to a paragraph boundary
        # where possible.
        paragraph = text.find(
            "\n\n",
            next_start,
            end,
        )

        if paragraph != -1:

            next_start = paragraph + 2

        else:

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
# 7. UNIVERSAL DOCUMENT CHUNKER
# ============================================================

def chunk_document_text(
    text: str,
    file_path: str,
    document_format: str | None = None,
    max_chunk_tokens: int = 900,
    overlap_tokens: int = 100,
) -> list[DocumentChunk]:
    """
    Convert Markdown, RST or plain text into
    searchable document chunks.
    """

    if max_chunk_tokens <= 0:
        raise ValueError(
            "max_chunk_tokens must be positive."
        )

    if not 0 <= overlap_tokens < max_chunk_tokens:
        raise ValueError(
            "overlap_tokens must be non-negative "
            "and smaller than max_chunk_tokens."
        )

    if document_format is None:

        document_format = detect_document_format(
            file_path
        )

    if document_format not in {
        "markdown",
        "rst",
        "text",
    }:

        raise ValueError(
            f"Unsupported document format: {document_format}"
        )

    if not text.strip():
        return []

    # Reserve space for metadata.
    max_chars = max_chunk_tokens * 4 - 350

    overlap_chars = overlap_tokens * 4

    if max_chars <= 0:
        raise ValueError(
            "Chunk size is too small."
        )

    sections = build_document_sections(
        text=text,
        document_format=document_format,
    )

    chunks = []

    for section in sections:

        pieces = split_document_section(
            text=section.content,
            start_line=section.start_line,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )

        total_parts = len(pieces)

        for index, (
            piece,
            piece_start,
            piece_end,
        ) in enumerate(pieces):

            section_name = " > ".join(
                section.section_path
            )

            header = (
                f"Document file: {file_path}\n"
                f"Document format: {document_format}\n"
                f"Section: {section_name}\n"
                f"Source lines: {piece_start}-{piece_end}\n"
                f"Part: {index + 1}/{total_parts}\n\n"
            )

            content = header + piece

            chunk_id = create_document_chunk_id(
                file_path=file_path,
                section_path=section.section_path,
                start_line=piece_start,
                part_index=index,
                content=content,
            )

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    content=content,
                    file_path=file_path,
                    document_format=document_format,
                    section_title=section.title,
                    section_path=section.section_path,
                    start_line=piece_start,
                    end_line=piece_end,
                    part_index=index,
                    total_parts=total_parts,
                    estimated_tokens=estimate_tokens(
                        content
                    ),
                )
            )

    return chunks


# ============================================================
# 8. DOCUMENT FILE LOADER
# ============================================================

def chunk_document_file(
    file_path: Path,
    relative_path: str | None = None,
    max_chunk_tokens: int = 900,
    overlap_tokens: int = 100,
) -> list[DocumentChunk]:
    """
    Read a documentation file and generate chunks.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    document_format = detect_document_format(
        file_path
    )

    text = file_path.read_bytes().decode(
        "utf-8-sig",
        errors="replace",
    )

    display_path = (
        relative_path
        or file_path.as_posix()
    )

    return chunk_document_text(
        text=text,
        file_path=display_path,
        document_format=document_format,
        max_chunk_tokens=max_chunk_tokens,
        overlap_tokens=overlap_tokens,
    )
