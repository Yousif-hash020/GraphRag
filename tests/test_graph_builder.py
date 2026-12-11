import json

import pytest

from github_graphrag.graph.graph_builder import build_knowledge_graph
from github_graphrag.graph.graph_store import GraphStore


def _write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def _write_jsonl(path, records):
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def _entity(
    entity_id,
    file_path,
    name,
    qualified_name,
    line,
    source_hash,
    entity_type="function",
    parent_scope=None,
):
    return {
        "entity_id": entity_id,
        "repository_id": "sample-repo",
        "file_path": file_path,
        "language": "python",
        "entity_type": entity_type,
        "name": name,
        "qualified_name": qualified_name,
        "parent_scope": parent_scope,
        "signature": f"{name}()",
        "start_line": line,
        "end_line": line + 2,
        "source_code": f"def {name}(): pass",
        "source_hash": source_hash,
        "profile_name": "python",
        "metadata": {},
    }


def _relationship(
    relationship_id,
    relationship_type,
    source_file,
    source_name,
    target_name,
    source_line,
    **values,
):
    return {
        "relationship_id": relationship_id,
        "repository_id": "sample-repo",
        "source_entity_id": values.get("source_entity_id"),
        "source_name": source_name,
        "relationship_type": relationship_type,
        "target_entity_id": values.get("target_entity_id"),
        "target_name": target_name,
        "source_file": source_file,
        "target_file": values.get("target_file"),
        "language": "python",
        "source_line": source_line,
        "target_line": values.get("target_line"),
        "resolution_status": values.get(
            "resolution_status",
            "unknown",
        ),
        "evidence": values.get("evidence", target_name),
        "metadata": values.get("metadata", {}),
    }


def _make_processed_repository(directory):
    files = {
        "src/main.py": {
            "extension": ".py",
            "detected_language": "python",
            "file_size_bytes": 64,
            "sha256": "hash-main",
            "processing_status": "processed_code",
        },
        "src/utils.py": {
            "extension": ".py",
            "detected_language": "python",
            "file_size_bytes": 64,
            "sha256": "hash-utils",
            "processing_status": "processed_code",
        },
    }
    entities = [
        _entity(
            "entity-main",
            "src/main.py",
            "main",
            "main",
            1,
            "hash-main",
        ),
        _entity(
            "entity-utility",
            "src/utils.py",
            "Utility",
            "Utility",
            1,
            "hash-utils",
            entity_type="class",
        ),
        _entity(
            "entity-calculate",
            "src/utils.py",
            "calculate",
            "Utility.calculate",
            2,
            "hash-utils",
            parent_scope="Utility",
        ),
    ]
    relationships = [
        _relationship(
            "relationship-import",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "utils",
            1,
            evidence="from utils import calculate",
            metadata={"import_statement": "from utils import calculate"},
        ),
        _relationship(
            "relationship-call",
            "CALLS",
            "src/main.py",
            "main",
            "calculate",
            3,
            source_entity_id="entity-main",
            evidence="calculate()",
        ),
        _relationship(
            "relationship-unresolved",
            "CALLS",
            "src/main.py",
            "main",
            "missing_symbol",
            4,
            source_entity_id="entity-main",
            resolution_status="unresolved_internal",
        ),
    ]
    chunks = [
        {
            "chunk_id": "chunk-main",
            "content": "def main(): calculate()",
            "source_type": "code",
            "file_path": "src/main.py",
            "start_line": 1,
            "end_line": 3,
            "estimated_tokens": 8,
            "language": "python",
            "entity_id": "entity-main",
        },
        {
            "chunk_id": "chunk-docs",
            "content": "Guide section",
            "source_type": "documentation",
            "file_path": "src/utils.py",
            "start_line": 1,
            "end_line": 1,
            "estimated_tokens": 2,
            "document_format": "markdown",
            "section_title": "Guide",
            "section_path": ["Guide"],
        },
    ]
    manifest = {
        "schema_version": 1,
        "repository_id": "sample-repo",
        "repository_path": str(directory / "source"),
        "files": files,
    }
    report = {
        "schema_version": 1,
        "repository_id": "sample-repo",
        "total_chunks": len(chunks),
        "entity_count": len(entities),
        "relationship_count": len(relationships),
    }
    _write_json(directory / "file_manifest.json", manifest)
    _write_json(directory / "report.json", report)
    _write_jsonl(directory / "chunks.jsonl", chunks)
    _write_jsonl(directory / "entities.jsonl", entities)
    _write_jsonl(directory / "relationships.jsonl", relationships)


def test_builds_persistent_graph_and_resolves_imported_symbols(tmp_path):
    _make_processed_repository(tmp_path)

    result = build_knowledge_graph(tmp_path)

    assert result.repository_id == "sample-repo"
    assert result.node_counts_by_type["Repository"] == 1
    assert result.node_counts_by_type["Chunk"] == 2
    assert result.edge_counts_by_type["DEFINES"] >= 2
    assert result.edge_counts_by_type["CONTAINS"] >= 1
    assert result.validation_results["valid"] is True
    assert (tmp_path / "graph.sqlite3").is_file()
    assert (tmp_path / "graph_report.json").is_file()

    edges = [
        json.loads(line)
        for line in (tmp_path / "edges.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    entities = {
        json.loads(line)["node_id"]
        for line in (tmp_path / "nodes.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if json.loads(line)["node_type"] == "Entity"
    }
    assert any(
        edge["relationship_type"] == "CALLS"
        and edge["target_node_id"] == "entity-calculate"
        and edge["resolution_status"] == "resolved_internal"
        for edge in edges
    )
    assert "entity-calculate" in entities
    assert any(
        edge["relationship_type"] == "CONTAINS"
        and edge["source_node_id"] == "entity-utility"
        and edge["target_node_id"] == "entity-calculate"
        for edge in edges
    )

    first_ids = (
        [record["node_id"] for record in (
            json.loads(line)
            for line in (tmp_path / "nodes.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        )],
        [record["edge_id"] for record in edges],
    )
    repeated = build_knowledge_graph(tmp_path)
    second_nodes = [
        json.loads(line)["node_id"]
        for line in (tmp_path / "nodes.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    second_edges = [
        json.loads(line)["edge_id"]
        for line in (tmp_path / "edges.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert (second_nodes, second_edges) == first_ids
    assert repeated.node_count == result.node_count
    assert repeated.edge_count == result.edge_count

    with GraphStore(tmp_path / "graph.sqlite3") as store:
        assert store.find_entities_by_name("calculate")[0].node_id == (
            "entity-calculate"
        )
        assert store.get_function_callers("entity-calculate")[0].node_id == (
            "entity-main"
        )
        documentation_chunk = store.get_node("chunk-docs")
        assert documentation_chunk is not None
        assert documentation_chunk.properties["source_type"] == "documentation"


def test_builds_empty_repository_graph(tmp_path):
    manifest = {
        "schema_version": 1,
        "repository_id": "empty-repo",
        "repository_path": str(tmp_path / "source"),
        "files": {},
    }
    report = {
        "schema_version": 1,
        "repository_id": "empty-repo",
        "total_chunks": 0,
        "entity_count": 0,
        "relationship_count": 0,
    }
    _write_json(tmp_path / "file_manifest.json", manifest)
    _write_json(tmp_path / "report.json", report)
    for filename in ("chunks.jsonl", "entities.jsonl", "relationships.jsonl"):
        (tmp_path / filename).write_text("", encoding="utf-8")

    result = build_knowledge_graph(tmp_path)

    assert result.node_count == 1
    assert result.edge_count == 0
    assert result.validation_results["valid"] is True


def test_incremental_graph_updates_fail_explicitly(tmp_path):
    with pytest.raises(NotImplementedError, match="Incremental graph updates"):
        build_knowledge_graph(tmp_path, full_rebuild=False)
