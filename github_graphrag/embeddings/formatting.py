from collections.abc import Mapping

DOCUMENT_FORMAT_VERSION = "1"
QUERY_FORMAT_VERSION = "1"

_QUERY_TASKS = {
    "code retrieval": "code retrieval",
    "search result": "search result",
    "general document search": "search result",
}


def format_document(
    chunk: Mapping[str, object],
    repository_id: str | None = None,
) -> str:
    """Format one code or documentation chunk for Gemini Embedding 2."""

    content = chunk.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Chunk content must be a non-empty string.")

    source_type = chunk.get("source_type")
    file_path = chunk.get("file_path")
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("Chunk file_path must be a non-empty string.")

    if source_type == "documentation":
        section_path = chunk.get("section_path")
        if isinstance(section_path, (list, tuple)):
            section = " / ".join(
                item for item in section_path if isinstance(item, str) and item
            )
        else:
            section = ""
        title = (
            chunk.get("section_title")
            if isinstance(chunk.get("section_title"), str)
            and chunk.get("section_title")
            else section or file_path
        )
        title_parts = [str(title)]
        if title != file_path:
            title_parts.append(file_path)
    elif source_type == "code":
        title_parts = []
        name_field = (
            "qualified_name"
            if isinstance(chunk.get("qualified_name"), str)
            and chunk.get("qualified_name")
            else "entity_name"
        )
        for key in (name_field, "entity_type", "language"):
            value = chunk.get(key)
            if isinstance(value, str) and value.strip() and value not in title_parts:
                title_parts.append(value)
        if file_path not in title_parts:
            title_parts.append(file_path)
    else:
        raise ValueError("Chunk source_type must be 'code' or 'documentation'.")

    if repository_id:
        title_parts.insert(0, repository_id)

    return f"title: {' | '.join(title_parts)} | text: {content}"


def format_query(query: str, task: str = "search result") -> str:
    """Format a retrieval query using Gemini Embedding 2 task instructions."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")
    try:
        selected_task = _QUERY_TASKS[task.strip().casefold()]
    except (AttributeError, KeyError) as exc:
        raise ValueError(
            "Query task must be 'code retrieval' or 'search result'."
        ) from exc
    return f"task: {selected_task} | query: {query}"
