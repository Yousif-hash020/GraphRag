"""Build deterministic repository graphs from processed artifacts."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from github_graphrag.graph.graph_models import (
    RELATIONSHIP_TYPES,
    GraphBuildResult,
    GraphEdge,
    GraphNode,
)
from github_graphrag.graph.graph_store import GraphStore
from github_graphrag.graph.symbol_resolver import SymbolResolver
from github_graphrag.ingestion.repository_processor import (
    _atomic_write_text,
)


def _stable_id(*parts: str) -> str:
    value = "\x1f".join(parts)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read JSON artifact {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8") as source:
            records = []
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at {path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(value, dict):
                    raise TypeError(
                        f"Expected object at {path}:{line_number}"
                    )
                records.append(value)
    except OSError as exc:
        raise ValueError(f"Could not read JSONL artifact {path}: {exc}") from exc
    return records


def _jsonl_text(records: list[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
        for record in records
    )


def _edge_id(
    repository_id: str,
    source_id: str,
    target_id: str,
    relationship_type: str,
    evidence_id: str,
    suffix: str = "",
) -> str:
    return _stable_id(
        "edge",
        repository_id,
        source_id,
        target_id,
        relationship_type,
        evidence_id,
        suffix,
    )


def _node_id(repository_id: str, node_type: str, key: str) -> str:
    return _stable_id("node", repository_id, node_type, key)


def _count_by_type(records: list[Any], field: str) -> dict[str, int]:
    counts = Counter(getattr(record, field) for record in records)
    return dict(sorted(counts.items()))


def build_knowledge_graph(
    processed_directory: Path,
    full_rebuild: bool = True,
) -> GraphBuildResult:
    """Construct and persist the repository graph from Stage 1.5 artifacts.

    Incremental graph updates are intentionally not supported yet; callers
    must request a full rebuild to avoid stale cross-file edges.
    """

    started_at = time.perf_counter()
    if not full_rebuild:
        raise NotImplementedError(
            "Incremental graph updates are not implemented; "
            "use full_rebuild=True."
        )

    output_directory = Path(processed_directory).resolve()
    manifest_path = output_directory / "file_manifest.json"
    processing_report_path = output_directory / "report.json"
    chunks_path = output_directory / "chunks.jsonl"
    entities_path = output_directory / "entities.jsonl"
    relationships_path = output_directory / "relationships.jsonl"
    required_paths = (
        manifest_path,
        processing_report_path,
        chunks_path,
        entities_path,
        relationships_path,
    )
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Missing processed graph inputs: " + ", ".join(missing_paths)
        )

    manifest = _read_json(manifest_path)
    processing_report = _read_json(processing_report_path)
    repository_id = manifest.get("repository_id")
    if not isinstance(repository_id, str) or not repository_id:
        raise ValueError("File manifest has no valid repository_id.")
    if processing_report.get("repository_id") != repository_id:
        raise ValueError("Processing report and manifest repository IDs differ.")
    manifest_files = manifest.get("files")
    if not isinstance(manifest_files, dict):
        raise TypeError("File manifest 'files' field must be an object.")

    chunks = _read_jsonl(chunks_path)
    entities = _read_jsonl(entities_path)
    raw_relationships = _read_jsonl(relationships_path)
    if len(chunks) != processing_report.get("total_chunks"):
        raise ValueError("Chunk JSONL count does not match processing report.")
    if len(entities) != processing_report.get("entity_count"):
        raise ValueError("Entity JSONL count does not match processing report.")
    if len(raw_relationships) != processing_report.get("relationship_count"):
        raise ValueError(
            "Relationship JSONL count does not match processing report."
        )

    resolver = SymbolResolver(
        repository_id=repository_id,
        repository_path=manifest.get("repository_path"),
        manifest_files=manifest_files,
        entities=entities,
    )
    relationships, resolution_by_language = resolver.resolve_relationships(
        raw_relationships
    )

    nodes_by_id: dict[str, GraphNode] = {}
    edges_by_id: dict[str, GraphEdge] = {}
    semantic_import_edges: dict[tuple[str, str, str, str], str] = {}
    validation_errors: list[dict[str, Any]] = []
    validation_warnings: list[dict[str, Any]] = []
    duplicate_node_ids: list[str] = []
    duplicate_edge_ids: list[str] = []
    merged_semantic_import_duplicates = 0

    def add_node(node: GraphNode) -> None:
        previous = nodes_by_id.get(node.node_id)
        if previous is None:
            nodes_by_id[node.node_id] = node
        elif previous != node:
            duplicate_node_ids.append(node.node_id)

    def import_binding_metadata(
        metadata: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        merged = dict(metadata)
        binding_fields = {
            "alias": "alias",
            "imported_name": "imported_name",
            "binding_resolution_status": "resolution_status",
            "binding_target_entity_id": "target_entity_id",
            "binding_candidate_entity_ids": "candidate_entity_ids",
        }
        binding = {
            target: merged.pop(source)
            for source, target in binding_fields.items()
            if source in merged
        }
        return merged, binding

    def add_edge(edge: GraphEdge) -> None:
        nonlocal merged_semantic_import_duplicates
        relationship_id = edge.metadata.get("relationship_id")
        semantic_key = (
            relationship_id,
            edge.relationship_type,
            edge.source_node_id,
            edge.target_node_id,
        )
        if edge.relationship_type == "IMPORTS" and relationship_id:
            canonical_id = semantic_import_edges.get(semantic_key)
            if canonical_id is None:
                canonical_id = _edge_id(
                    repository_id,
                    edge.source_node_id,
                    edge.target_node_id,
                    edge.relationship_type,
                    relationship_id,
                    "semantic",
                )
                semantic_import_edges[semantic_key] = canonical_id
                metadata, binding = import_binding_metadata(edge.metadata)
                if binding:
                    metadata["bindings"] = [binding]
                edge = GraphEdge(
                    edge_id=canonical_id,
                    source_node_id=edge.source_node_id,
                    target_node_id=edge.target_node_id,
                    relationship_type=edge.relationship_type,
                    resolution_status=edge.resolution_status,
                    evidence=edge.evidence,
                    source_file=edge.source_file,
                    source_line=edge.source_line,
                    metadata=metadata,
                )
            previous = edges_by_id.get(canonical_id)
            if previous is not None:
                merged_semantic_import_duplicates += 1
                metadata = dict(previous.metadata)
                _, binding = import_binding_metadata(edge.metadata)
                bindings = list(metadata.get("bindings", []))
                if binding and binding not in bindings:
                    bindings.append(binding)
                metadata["bindings"] = sorted(
                    bindings,
                    key=lambda item: (
                        item.get("alias", ""),
                        item.get("imported_name", ""),
                        item.get("target_entity_id", ""),
                    ),
                )
                edges_by_id[canonical_id] = GraphEdge(
                    edge_id=canonical_id,
                    source_node_id=previous.source_node_id,
                    target_node_id=previous.target_node_id,
                    relationship_type=previous.relationship_type,
                    resolution_status=previous.resolution_status,
                    evidence=previous.evidence,
                    source_file=previous.source_file,
                    source_line=previous.source_line,
                    metadata=metadata,
                )
                return

        previous = edges_by_id.get(edge.edge_id)
        if previous is None:
            edges_by_id[edge.edge_id] = edge
        elif previous != edge:
            duplicate_edge_ids.append(edge.edge_id)

    file_nodes: dict[str, str] = {}
    entity_nodes: dict[str, str] = {}
    entities_by_file: dict[str, list[dict[str, Any]]] = {}
    for entity in entities:
        if isinstance(entity.get("file_path"), str):
            entities_by_file.setdefault(entity["file_path"], []).append(entity)

    repository_node_id = _node_id(repository_id, "Repository", repository_id)
    add_node(
        GraphNode(
            node_id=repository_node_id,
            node_type="Repository",
            name=repository_id,
            repository_id=repository_id,
            properties={
                "repository_path": manifest.get("repository_path"),
                "manifest_schema_version": manifest.get("schema_version"),
                "processing_report_schema_version": processing_report.get(
                    "schema_version"
                ),
            },
        )
    )

    for relative_path, entry in sorted(manifest_files.items()):
        if not isinstance(relative_path, str) or not isinstance(entry, dict):
            validation_errors.append({
                "kind": "invalid_manifest_entry",
                "file_path": str(relative_path),
            })
            continue
        file_node_id = _node_id(repository_id, "File", relative_path)
        file_nodes[relative_path] = file_node_id
        file_properties = {
            "relative_path": relative_path,
            "extension": entry.get("extension"),
            "detected_language": entry.get("detected_language"),
            "file_size_bytes": entry.get("file_size_bytes"),
            "source_hash": entry.get("sha256"),
            "processing_status": entry.get("processing_status"),
        }
        add_node(
            GraphNode(
                node_id=file_node_id,
                node_type="File",
                name=relative_path,
                repository_id=repository_id,
                properties=file_properties,
                source_file=relative_path,
            )
        )
        add_edge(
            GraphEdge(
                edge_id=_edge_id(
                    repository_id,
                    repository_node_id,
                    file_node_id,
                    "CONTAINS",
                    relative_path,
                ),
                source_node_id=repository_node_id,
                target_node_id=file_node_id,
                relationship_type="CONTAINS",
                resolution_status="resolved_internal",
                evidence=relative_path,
                source_file=relative_path,
                metadata={"structure": "repository_file"},
            )
        )

    seen_entity_ids: set[str] = set()
    for entity in entities:
        entity_id = entity.get("entity_id")
        file_path = entity.get("file_path")
        if not isinstance(entity_id, str) or not entity_id:
            validation_errors.append({
                "kind": "entity_missing_stable_id",
                "file_path": file_path,
                "name": entity.get("name"),
            })
            continue
        if entity_id in seen_entity_ids:
            validation_errors.append({
                "kind": "duplicate_entity_id",
                "entity_id": entity_id,
            })
            continue
        seen_entity_ids.add(entity_id)
        if file_path not in file_nodes:
            validation_errors.append({
                "kind": "entity_file_missing_from_manifest",
                "entity_id": entity_id,
                "file_path": file_path,
            })
            continue
        manifest_hash = manifest_files[file_path].get("sha256")
        if entity.get("source_hash") != manifest_hash:
            validation_errors.append({
                "kind": "entity_source_hash_mismatch",
                "entity_id": entity_id,
                "file_path": file_path,
            })
        if (
            not isinstance(entity.get("start_line"), int)
            or not isinstance(entity.get("end_line"), int)
            or entity["start_line"] < 1
            or entity["end_line"] < entity["start_line"]
        ):
            validation_errors.append({
                "kind": "invalid_entity_line_range",
                "entity_id": entity_id,
                "file_path": file_path,
            })
        properties = {
            key: value
            for key, value in entity.items()
            if key not in {"repository_id", "entity_id"}
        }
        add_node(
            GraphNode(
                node_id=entity_id,
                node_type="Entity",
                name=entity.get("name", entity_id),
                repository_id=repository_id,
                properties=properties,
                source_file=file_path,
                source_line=entity.get("start_line"),
            )
        )
        entity_nodes[entity_id] = entity_id

    for file_path, file_entities in sorted(entities_by_file.items()):
        if file_path not in file_nodes:
            continue
        by_name: dict[str, list[dict[str, Any]]] = {}
        for entity in file_entities:
            by_name.setdefault(entity.get("name", ""), []).append(entity)
            by_name.setdefault(entity.get("qualified_name", ""), []).append(
                entity
            )
        for entity in file_entities:
            entity_id = entity.get("entity_id")
            if entity_id not in entity_nodes:
                continue
            parent_scope = entity.get("parent_scope")
            parent_candidates = by_name.get(parent_scope, []) if parent_scope else []
            unique_parent_ids = {
                candidate.get("entity_id")
                for candidate in parent_candidates
                if candidate.get("entity_id") in entity_nodes
            }
            if len(unique_parent_ids) == 1:
                parent_id = next(iter(unique_parent_ids))
                if parent_id != entity_id:
                    add_edge(
                        GraphEdge(
                            edge_id=_edge_id(
                                repository_id,
                                parent_id,
                                entity_id,
                                "CONTAINS",
                                entity_id,
                            ),
                            source_node_id=parent_id,
                            target_node_id=entity_id,
                            relationship_type="CONTAINS",
                            resolution_status="resolved_internal",
                            evidence=f"parent_scope:{parent_scope}",
                            source_file=file_path,
                            source_line=entity.get("start_line"),
                            metadata={"structure": "nested_entity"},
                        )
                    )
                    continue
            add_edge(
                GraphEdge(
                    edge_id=_edge_id(
                        repository_id,
                        file_nodes[file_path],
                        entity_id,
                        "DEFINES",
                        entity_id,
                    ),
                    source_node_id=file_nodes[file_path],
                    target_node_id=entity_id,
                    relationship_type="DEFINES",
                    resolution_status="resolved_internal",
                    evidence=entity.get("qualified_name", ""),
                    source_file=file_path,
                    source_line=entity.get("start_line"),
                    metadata={"entity_type": entity.get("entity_type")},
                )
            )

    seen_chunk_ids: set[str] = set()
    for chunk in chunks:
        chunk_id = chunk.get("chunk_id")
        file_path = chunk.get("file_path")
        if not isinstance(chunk_id, str) or not chunk_id:
            validation_errors.append({
                "kind": "chunk_missing_id",
                "file_path": file_path,
            })
            continue
        if chunk_id in seen_chunk_ids:
            validation_errors.append({
                "kind": "duplicate_chunk_id",
                "chunk_id": chunk_id,
            })
            continue
        seen_chunk_ids.add(chunk_id)
        if file_path not in file_nodes:
            validation_errors.append({
                "kind": "chunk_file_missing_from_manifest",
                "chunk_id": chunk_id,
                "file_path": file_path,
            })
            continue
        start_line = chunk.get("start_line")
        end_line = chunk.get("end_line")
        if (
            not isinstance(start_line, int)
            or not isinstance(end_line, int)
            or start_line < 1
            or end_line < start_line
        ):
            validation_errors.append({
                "kind": "invalid_chunk_line_range",
                "chunk_id": chunk_id,
                "file_path": file_path,
            })
        entity_id = chunk.get("entity_id")
        if entity_id is not None and entity_id not in entity_nodes:
            validation_errors.append({
                "kind": "chunk_entity_reference_missing",
                "chunk_id": chunk_id,
                "entity_id": entity_id,
            })
        chunk_node_id = chunk_id
        chunk_properties = {
            key: chunk.get(key)
            for key in (
                "chunk_id",
                "file_path",
                "source_type",
                "language",
                "start_line",
                "end_line",
                "estimated_tokens",
                "entity_id",
                "entity_type",
                "qualified_name",
                "document_format",
                "section_title",
                "section_path",
            )
        }
        add_node(
            GraphNode(
                node_id=chunk_node_id,
                node_type="Chunk",
                name=chunk_id,
                repository_id=repository_id,
                properties=chunk_properties,
                source_file=file_path,
                source_line=start_line,
            )
        )
        add_edge(
            GraphEdge(
                edge_id=_edge_id(
                    repository_id,
                    file_nodes[file_path],
                    chunk_node_id,
                    "HAS_CHUNK",
                    chunk_id,
                ),
                source_node_id=file_nodes[file_path],
                target_node_id=chunk_node_id,
                relationship_type="HAS_CHUNK",
                resolution_status="resolved_internal",
                evidence=chunk_id,
                source_file=file_path,
                source_line=start_line,
                metadata={"chunk_id": chunk_id},
            )
        )
        if entity_id in entity_nodes:
            add_edge(
                GraphEdge(
                    edge_id=_edge_id(
                        repository_id,
                        entity_nodes[entity_id],
                        chunk_node_id,
                        "REPRESENTS",
                        chunk_id,
                    ),
                    source_node_id=entity_nodes[entity_id],
                    target_node_id=chunk_node_id,
                    relationship_type="REPRESENTS",
                    resolution_status="resolved_internal",
                    evidence=chunk_id,
                    source_file=file_path,
                    source_line=start_line,
                    metadata={"chunk_id": chunk_id},
                )
            )

    unresolved_relationships = []
    ambiguous_relationships = []
    unknown_relationships = []
    external_dependencies: dict[tuple[str, str, str], str] = {}
    unresolved_symbols: dict[tuple[str, str, str, str], str] = {}
    invalid_relationships = []

    def dependency_node(
        language: str,
        name: str,
        status: str,
    ) -> str:
        key = (language, name, status)
        if key not in external_dependencies:
            dependency_id = _node_id(
                repository_id,
                "ExternalDependency",
                "\x1f".join(key),
            )
            external_dependencies[key] = dependency_id
            add_node(
                GraphNode(
                    node_id=dependency_id,
                    node_type="ExternalDependency",
                    name=name,
                    repository_id=repository_id,
                    properties={
                        "language": language,
                        "dependency_kind": status,
                    },
                )
            )
        return external_dependencies[key]

    def unresolved_node(relationship: dict[str, Any]) -> str:
        key = (
            relationship.get("language") or "unknown",
            relationship.get("source_file") or "",
            relationship.get("relationship_type") or "unknown",
            relationship.get("target_name") or "",
        )
        if key not in unresolved_symbols:
            unresolved_id = _node_id(
                repository_id,
                "UnresolvedSymbol",
                "\x1f".join(key),
            )
            unresolved_symbols[key] = unresolved_id
            add_node(
                GraphNode(
                    node_id=unresolved_id,
                    node_type="UnresolvedSymbol",
                    name=key[3],
                    repository_id=repository_id,
                    properties={
                        "language": key[0],
                        "source_file": key[1],
                        "relationship_type": key[2],
                        "resolution_status": relationship.get(
                            "resolution_status",
                            "unknown",
                        ),
                        "candidate_entity_ids": relationship.get(
                            "metadata", {}
                        ).get("candidate_entity_ids", []),
                    },
                    source_file=key[1] or None,
                    source_line=relationship.get("source_line"),
                )
            )
        return unresolved_symbols[key]

    def relationship_source_node(
        relationship: dict[str, Any],
    ) -> str | None:
        source_entity_id = relationship.get("source_entity_id")
        if source_entity_id in entity_nodes:
            return entity_nodes[source_entity_id]
        source_file = relationship.get("source_file")
        if source_file not in file_nodes:
            return None
        source_name = relationship.get("source_name")
        if source_name == source_file:
            return file_nodes[source_file]
        matches = [
            entity.get("entity_id")
            for entity in entities_by_file.get(source_file, [])
            if entity.get("qualified_name") == source_name
            and entity.get("entity_id") in entity_nodes
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            relationship["resolution_status"] = "ambiguous"
            relationship["metadata"]["source_candidate_entity_ids"] = matches
            return unresolved_node({
                **relationship,
                "target_name": f"source:{source_name}",
            })
        return file_nodes[source_file]

    def relationship_target_nodes(
        relationship: dict[str, Any],
    ) -> list[str]:
        target_entity_id = relationship.get("target_entity_id")
        if target_entity_id in entity_nodes:
            return [entity_nodes[target_entity_id]]
        if target_entity_id:
            validation_errors.append({
                "kind": "relationship_target_entity_missing",
                "relationship_id": relationship.get("relationship_id"),
                "target_entity_id": target_entity_id,
            })
            relationship["resolution_status"] = "unresolved_internal"

        target_files = relationship.get("target_files") or []
        target_file = relationship.get("target_file")
        if target_file and target_file in file_nodes:
            target_files = [target_file]
        elif target_file:
            validation_errors.append({
                "kind": "relationship_target_file_missing",
                "relationship_id": relationship.get("relationship_id"),
                "target_file": target_file,
            })
            relationship["resolution_status"] = "unresolved_internal"
        if target_files:
            return [
                file_nodes[path]
                for path in sorted(set(target_files))
                if path in file_nodes
            ]

        status = relationship.get("resolution_status", "unknown")
        language = relationship.get("language") or "unknown"
        target_name = relationship.get("target_name") or "<unknown>"
        dependency_name = relationship.get("metadata", {}).get(
            "external_dependency",
            target_name,
        )
        if status in {"external", "builtin"}:
            return [
                dependency_node(
                    language,
                    dependency_name,
                    status,
                )
            ]
        return [unresolved_node(relationship)]

    for relationship in relationships:
        relationship_type = relationship.get("relationship_type")
        relationship_id = relationship.get("relationship_id")
        source_file = relationship.get("source_file")
        source_line = relationship.get("source_line")
        if not isinstance(relationship_id, str) or not relationship_id:
            invalid_relationships.append({
                "relationship_id": relationship_id,
                "kind": "relationship_missing_id",
            })
            continue
        if relationship_type not in RELATIONSHIP_TYPES:
            invalid_relationships.append({
                "relationship_id": relationship_id,
                "kind": "invalid_relationship_type",
                "relationship_type": relationship_type,
            })
            continue
        if source_file not in file_nodes:
            invalid_relationships.append({
                "relationship_id": relationship_id,
                "kind": "relationship_source_file_missing",
                "source_file": source_file,
            })
            continue
        source_node_id = relationship_source_node(relationship)
        if source_node_id is None:
            invalid_relationships.append({
                "relationship_id": relationship_id,
                "kind": "relationship_source_missing",
                "source_file": source_file,
                "source_name": relationship.get("source_name"),
            })
            continue
        source_entity_id = relationship.get("source_entity_id")
        target_entity_id = relationship.get("target_entity_id")
        rejected_self_target = (
            target_entity_id is not None
            and target_entity_id == source_entity_id
            and not relationship.get("metadata", {}).get(
                "confirmed_recursive_call"
            )
        )
        same_file_import = (
            relationship_type == "IMPORTS"
            and relationship.get("target_file") == source_file
        )
        if rejected_self_target or same_file_import:
            relationship.setdefault("metadata", {})[
                "rejected_self_target_entity_id"
                if rejected_self_target
                else "rejected_self_target_file"
            ] = target_entity_id if rejected_self_target else source_file
            relationship["target_entity_id"] = None
            relationship["target_file"] = None
            relationship["target_files"] = [
                path
                for path in relationship.get("target_files", [])
                if path != source_file
            ]
            relationship["resolution_status"] = "unresolved_internal"
            validation_warnings.append({
                "kind": "self_relationship_downgraded",
                "relationship_id": relationship_id,
                "relationship_type": relationship_type,
            })
        target_node_ids = relationship_target_nodes(relationship)
        if not target_node_ids:
            invalid_relationships.append({
                "relationship_id": relationship_id,
                "kind": "relationship_target_missing",
                "target_name": relationship.get("target_name"),
            })
            continue

        status = relationship.get("resolution_status", "unknown")
        if status not in {
            "resolved_internal",
            "unresolved_internal",
            "external",
            "builtin",
            "ambiguous",
            "unknown",
        }:
            status = "unknown"
            relationship["resolution_status"] = status
        if status == "unresolved_internal":
            unresolved_relationships.append(relationship_id)
        elif status == "ambiguous":
            ambiguous_relationships.append(relationship_id)
        elif status == "unknown":
            unknown_relationships.append(relationship_id)

        for index, target_node_id in enumerate(target_node_ids):
            if source_node_id == target_node_id and relationship_type != "CALLS":
                validation_warnings.append({
                    "kind": "self_relationship",
                    "relationship_id": relationship_id,
                    "relationship_type": relationship_type,
                })
            add_edge(
                GraphEdge(
                    edge_id=_edge_id(
                        repository_id,
                        source_node_id,
                        target_node_id,
                        relationship_type,
                        relationship_id or "",
                        str(index),
                    ),
                    source_node_id=source_node_id,
                    target_node_id=target_node_id,
                    relationship_type=relationship_type,
                    resolution_status=status,
                    evidence=relationship.get("evidence") or "",
                    source_file=source_file,
                    source_line=source_line,
                    metadata={
                        "relationship_id": relationship_id,
                        "target_file": relationship.get("target_file"),
                        "target_line": relationship.get("target_line"),
                        **relationship.get("metadata", {}),
                    },
                )
            )

        if relationship_type == "IMPORTS":
            for binding in relationship.get("metadata", {}).get(
                "resolved_bindings",
                [],
            ):
                binding_status = binding.get("resolution_status", "unknown")
                binding_target_id = binding.get("target_entity_id")
                if binding_target_id in entity_nodes:
                    binding_target = entity_nodes[binding_target_id]
                elif binding_status in {"external", "builtin"}:
                    binding_target = dependency_node(
                        relationship.get("language") or "unknown",
                        binding.get("module_target")
                        or relationship.get("target_name", "<unknown>"),
                        binding_status,
                    )
                elif binding_status == "ambiguous":
                    binding_target = unresolved_node({
                        **relationship,
                        "target_name": binding.get(
                            "imported_name"
                        ) or binding.get("alias", "<ambiguous>"),
                        "resolution_status": "ambiguous",
                        "metadata": {
                            **relationship.get("metadata", {}),
                            "candidate_entity_ids": binding.get(
                                "candidate_entity_ids",
                                [],
                            ),
                        },
                    })
                else:
                    continue
                add_edge(
                    GraphEdge(
                        edge_id=_edge_id(
                            repository_id,
                            file_nodes[source_file],
                            binding_target,
                            "IMPORTS",
                            relationship_id or "",
                            binding.get("alias", ""),
                        ),
                        source_node_id=file_nodes[source_file],
                        target_node_id=binding_target,
                        relationship_type="IMPORTS",
                        resolution_status=binding_status,
                        evidence=relationship.get("evidence") or "",
                        source_file=source_file,
                        source_line=source_line,
                        metadata={
                            "relationship_id": relationship_id,
                            "imported_name": binding.get("imported_name"),
                            "alias": binding.get("alias"),
                            "binding_resolution_status": binding_status,
                            "binding_target_entity_id": binding_target_id,
                            "binding_candidate_entity_ids": binding.get(
                                "candidate_entity_ids",
                                [],
                            ),
                        },
                    )
                )

            if status in {"external", "builtin"}:
                dependency_id = target_node_ids[0]
                add_edge(
                    GraphEdge(
                        edge_id=_edge_id(
                            repository_id,
                            file_nodes[source_file],
                            dependency_id,
                            "DEPENDS_ON",
                            relationship_id or "",
                        ),
                        source_node_id=file_nodes[source_file],
                        target_node_id=dependency_id,
                        relationship_type="DEPENDS_ON",
                        resolution_status=status,
                        evidence=relationship.get("evidence", ""),
                        source_file=source_file,
                        source_line=source_line,
                        metadata={"relationship_id": relationship_id},
                    )
                )

    nodes = sorted(nodes_by_id.values(), key=lambda node: node.node_id)
    edges = sorted(edges_by_id.values(), key=lambda edge: edge.edge_id)
    if duplicate_node_ids:
        validation_errors.extend({
            "kind": "duplicate_node_id",
            "node_id": node_id,
        } for node_id in sorted(set(duplicate_node_ids)))
    if duplicate_edge_ids:
        validation_errors.extend({
            "kind": "duplicate_edge_id",
            "edge_id": edge_id,
        } for edge_id in sorted(set(duplicate_edge_ids)))

    semantic_import_counts = Counter(
        (
            edge.metadata["relationship_id"],
            edge.relationship_type,
            edge.source_node_id,
            edge.target_node_id,
        )
        for edge in edges
        if edge.relationship_type == "IMPORTS"
        and edge.metadata.get("relationship_id")
    )
    semantic_duplicate_count = sum(
        count - 1
        for count in semantic_import_counts.values()
        if count > 1
    )
    if semantic_duplicate_count:
        validation_errors.append({
            "kind": "duplicate_semantic_import_edges",
            "count": semantic_duplicate_count,
        })

    node_ids = {node.node_id for node in nodes}
    for edge in edges:
        if edge.source_node_id not in node_ids or edge.target_node_id not in node_ids:
            validation_errors.append({
                "kind": "edge_endpoint_missing",
                "edge_id": edge.edge_id,
            })

    degree = Counter()
    for edge in edges:
        degree[edge.source_node_id] += 1
        degree[edge.target_node_id] += 1
    orphan_nodes = [
        node.node_id
        for node in nodes
        if degree[node.node_id] == 0
        and not (
            node.node_type == "Repository"
            and not manifest_files
        )
    ]
    validation_results: dict[str, Any] = {
        "valid": not validation_errors and not invalid_relationships,
        "errors": validation_errors,
        "warnings": validation_warnings,
        "invalid_relationships": invalid_relationships,
        "duplicate_node_ids": sorted(set(duplicate_node_ids)),
        "duplicate_edge_ids": sorted(set(duplicate_edge_ids)),
        "orphan_node_ids": sorted(orphan_nodes),
        "unresolved_relationship_count": len(unresolved_relationships),
        "unresolved_relationship_ids": sorted(
            item for item in unresolved_relationships if item
        ),
    }

    database_path = output_directory / "graph.sqlite3"
    nodes_path = output_directory / "nodes.jsonl"
    edges_path = output_directory / "edges.jsonl"
    report_path = output_directory / "graph_report.json"
    node_counts = _count_by_type(nodes, "node_type")
    edge_counts = _count_by_type(edges, "relationship_type")
    duration = time.perf_counter() - started_at
    binding_status_counts: dict[str, Counter[str]] = {}
    binding_reason_counts: dict[str, Counter[str]] = {}
    relationship_status_counts: Counter[str] = Counter()
    language_status_counts: dict[str, Counter[str]] = {}
    for relationship in relationships:
        language = relationship.get("language") or "unknown"
        status = relationship.get("resolution_status", "unknown")
        relationship_status_counts[status] += 1
        language_counts = language_status_counts.setdefault(
            language,
            Counter(),
        )
        language_counts[status] += 1
        if relationship.get("relationship_type") != "IMPORTS":
            continue
        counts = binding_status_counts.setdefault(language, Counter())
        for binding in relationship.get("metadata", {}).get(
            "resolved_bindings",
            [],
        ):
            counts[binding.get("resolution_status", "unknown")] += 1
            reason = binding.get("resolution_reason")
            if reason:
                binding_reason_counts.setdefault(language, Counter())[reason] += 1
    resolution_by_language = {
        language: {
            "total_relationships": sum(counts.values()),
            "resolved_internal": counts["resolved_internal"],
            "unresolved_internal": counts["unresolved_internal"],
            "external": counts["external"],
            "builtin": counts["builtin"],
            "ambiguous": counts["ambiguous"],
            "unknown": counts["unknown"],
            "internal_resolution_rate": (
                round(
                    counts["resolved_internal"] / sum(counts.values()),
                    6,
                )
                if sum(counts.values())
                else 0.0
            ),
        }
        for language, counts in sorted(language_status_counts.items())
    }
    represented_relationship_ids = {
        edge.metadata["relationship_id"]
        for edge in edges
        if edge.metadata.get("relationship_id")
    }
    source_relationship_ids = {
        relationship.get("relationship_id")
        for relationship in relationships
        if relationship.get("relationship_id")
    }
    resolution_reason_counts = Counter(
        relationship.get("metadata", {}).get("resolution_reason")
        for relationship in relationships
        if relationship.get("metadata", {}).get("resolution_reason")
    )
    relationship_counts_by_type = Counter(
        relationship.get("relationship_type", "unknown")
        for relationship in relationships
    )
    provenance_edge_count = sum(
        bool(edge.metadata.get("relationship_id"))
        for edge in edges
    )
    artifact_paths = {
        "entities.jsonl": str(entities_path),
        "relationships.jsonl": str(relationships_path),
        "nodes.jsonl": str(nodes_path),
        "edges.jsonl": str(edges_path),
        "graph.sqlite3": str(database_path),
        "graph_report.json": str(report_path),
    }
    report = {
        "schema_version": 1,
        "repository_id": repository_id,
        "full_rebuild": True,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "node_counts_by_type": node_counts,
        "edge_counts_by_type": edge_counts,
        "resolution_statistics": {
            "by_language": resolution_by_language,
            "import_bindings_by_language": {
                language: dict(sorted(counts.items()))
                for language, counts in sorted(binding_status_counts.items())
            },
            "relationship_status_counts": dict(
                sorted(relationship_status_counts.items())
            ),
            "resolution_reason_counts": dict(
                sorted(resolution_reason_counts.items())
            ),
            "binding_resolution_reasons_by_language": {
                language: dict(sorted(counts.items()))
                for language, counts in sorted(binding_reason_counts.items())
            },
            "unresolved_relationship_count": len(unresolved_relationships),
            "unresolved_relationship_ids": sorted(
                item for item in unresolved_relationships if item
            ),
            "ambiguous_relationship_count": len(ambiguous_relationships),
            "ambiguous_relationship_ids": sorted(
                item for item in ambiguous_relationships if item
            ),
            "unknown_relationship_count": len(unknown_relationships),
            "external_dependency_nodes": sum(
                node.node_type == "ExternalDependency" for node in nodes
            ),
            "unresolved_symbol_nodes": sum(
                node.node_type == "UnresolvedSymbol" for node in nodes
            ),
        },
        "relationship_statistics": {
            "source_relationship_count": len(relationships),
            "unique_relationship_id_count": len(source_relationship_ids),
            "relationship_counts_by_type": dict(
                sorted(relationship_counts_by_type.items())
            ),
            "provenance_linked_edge_count": provenance_edge_count,
            "derived_edge_count": len(edges) - provenance_edge_count,
            "relationships_without_graph_representation": sorted(
                source_relationship_ids - represented_relationship_ids
            ),
            "semantic_duplicate_import_edge_count": semantic_duplicate_count,
            "semantic_import_edge_merge_operations": (
                merged_semantic_import_duplicates
            ),
        },
        "validation_results": validation_results,
        "input_counts": {
            "manifest_files": len(manifest_files),
            "chunks": len(chunks),
            "entities": len(entities),
            "relationships": len(relationships),
        },
        "generated_artifacts": artifact_paths,
        "processing_duration_seconds": round(duration, 6),
    }

    with GraphStore(database_path) as store:
        store.replace_graph(
            nodes,
            edges,
            {
                "repository_id": repository_id,
                "schema_version": "1",
                "full_rebuild": "true",
            },
        )
        database_statistics = store.get_repository_graph_statistics()
        foreign_key_violations = store.connection.execute(
            "PRAGMA foreign_key_check"
        ).fetchall()
    if foreign_key_violations:
        validation_results["errors"].append({
            "kind": "sqlite_foreign_key_check",
            "violations": len(foreign_key_violations),
        })
        validation_results["valid"] = False
    if (
        database_statistics["node_count"] != len(nodes)
        or database_statistics["edge_count"] != len(edges)
    ):
        validation_results["errors"].append({
            "kind": "sqlite_export_count_mismatch",
            "sqlite": database_statistics,
            "jsonl": {
                "node_count": len(nodes),
                "edge_count": len(edges),
            },
        })
        validation_results["valid"] = False

    _atomic_write_text(relationships_path, _jsonl_text(relationships))
    _atomic_write_text(nodes_path, _jsonl_text([
        node.to_record() for node in nodes
    ]))
    _atomic_write_text(edges_path, _jsonl_text([
        edge.to_record() for edge in edges
    ]))
    _atomic_write_text(
        report_path,
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )

    if database_statistics["node_count"] != len(
        _read_jsonl(nodes_path)
    ) or database_statistics["edge_count"] != len(_read_jsonl(edges_path)):
        raise ValueError("SQLite and JSONL graph exports have different counts.")

    return GraphBuildResult(
        repository_id=repository_id,
        output_directory=output_directory,
        node_count=len(nodes),
        edge_count=len(edges),
        node_counts_by_type=node_counts,
        edge_counts_by_type=edge_counts,
        resolution_statistics=report["resolution_statistics"],
        validation_results=validation_results,
        generated_artifacts=artifact_paths,
        processing_duration_seconds=round(duration, 6),
    )
