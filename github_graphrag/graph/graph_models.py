"""Typed records used by the persistent repository graph."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

NODE_TYPES = frozenset({
    "Repository",
    "File",
    "Entity",
    "Chunk",
    "ExternalDependency",
    "UnresolvedSymbol",
})

RELATIONSHIP_TYPES = frozenset({
    "CONTAINS",
    "DEFINES",
    "IMPORTS",
    "CALLS",
    "INHERITS",
    "IMPLEMENTS",
    "REFERENCES",
    "DEPENDS_ON",
    "HAS_CHUNK",
    "REPRESENTS",
})

RESOLUTION_STATUSES = frozenset({
    "resolved_internal",
    "unresolved_internal",
    "external",
    "builtin",
    "ambiguous",
    "unknown",
})


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    node_type: str
    name: str
    repository_id: str
    properties: dict[str, Any] = field(default_factory=dict)
    source_file: str | None = None
    source_line: int | None = None

    def __post_init__(self) -> None:
        if self.node_type not in NODE_TYPES:
            raise ValueError(f"Invalid graph node type: {self.node_type}")
        if not self.node_id:
            raise ValueError("Graph nodes must have a non-empty node_id.")
        if not self.repository_id:
            raise ValueError("Graph nodes must have a repository_id.")

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GraphEdge:
    edge_id: str
    source_node_id: str
    target_node_id: str
    relationship_type: str
    resolution_status: str
    evidence: str = ""
    source_file: str | None = None
    source_line: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.relationship_type not in RELATIONSHIP_TYPES:
            raise ValueError(
                f"Invalid graph relationship type: {self.relationship_type}"
            )
        if self.resolution_status not in RESOLUTION_STATUSES:
            raise ValueError(
                f"Invalid resolution status: {self.resolution_status}"
            )
        if not self.edge_id:
            raise ValueError("Graph edges must have a non-empty edge_id.")
        if not self.source_node_id or not self.target_node_id:
            raise ValueError("Graph edges must reference source and target nodes.")

    def to_record(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GraphBuildResult:
    repository_id: str
    output_directory: Path
    node_count: int
    edge_count: int
    node_counts_by_type: dict[str, int]
    edge_counts_by_type: dict[str, int]
    resolution_statistics: dict[str, Any]
    validation_results: dict[str, Any]
    generated_artifacts: dict[str, str]
    processing_duration_seconds: float

