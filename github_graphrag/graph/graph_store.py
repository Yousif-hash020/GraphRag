"""SQLite-backed persistent graph storage and indexed queries."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Self

from github_graphrag.graph.graph_models import GraphEdge, GraphNode

SCHEMA_VERSION = "1"


class GraphStore:
    """Persistent graph store. Caller owns the connection lifecycle."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.database_path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS graph_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS nodes (
                node_id TEXT PRIMARY KEY,
                node_type TEXT NOT NULL,
                name TEXT NOT NULL,
                qualified_name TEXT,
                repository_id TEXT NOT NULL,
                source_file TEXT,
                source_line INTEGER,
                properties_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS edges (
                edge_id TEXT PRIMARY KEY,
                source_node_id TEXT NOT NULL REFERENCES nodes(node_id),
                target_node_id TEXT NOT NULL REFERENCES nodes(node_id),
                relationship_type TEXT NOT NULL,
                resolution_status TEXT NOT NULL,
                evidence TEXT NOT NULL,
                source_file TEXT,
                source_line INTEGER,
                properties_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_nodes_type
                ON nodes(node_type);
            CREATE INDEX IF NOT EXISTS idx_nodes_name
                ON nodes(name);
            CREATE INDEX IF NOT EXISTS idx_nodes_qualified_name
                ON nodes(qualified_name);
            CREATE INDEX IF NOT EXISTS idx_nodes_source_file
                ON nodes(source_file);
            CREATE INDEX IF NOT EXISTS idx_edges_source
                ON edges(source_node_id);
            CREATE INDEX IF NOT EXISTS idx_edges_target
                ON edges(target_node_id);
            CREATE INDEX IF NOT EXISTS idx_edges_type
                ON edges(relationship_type);
            """
        )
        version = self.connection.execute(
            "SELECT value FROM graph_metadata WHERE key = 'schema_version'"
        ).fetchone()
        if version is not None and version["value"] != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported graph schema version: {version['value']}"
            )
        self.connection.execute(
            "INSERT OR IGNORE INTO graph_metadata(key, value) "
            "VALUES ('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        self.connection.commit()

    @staticmethod
    def _node_from_row(row: sqlite3.Row | None) -> GraphNode | None:
        if row is None:
            return None
        return GraphNode(
            node_id=row["node_id"],
            node_type=row["node_type"],
            name=row["name"],
            repository_id=row["repository_id"],
            properties=json.loads(row["properties_json"]),
            source_file=row["source_file"],
            source_line=row["source_line"],
        )

    @staticmethod
    def _edge_from_row(row: sqlite3.Row) -> GraphEdge:
        return GraphEdge(
            edge_id=row["edge_id"],
            source_node_id=row["source_node_id"],
            target_node_id=row["target_node_id"],
            relationship_type=row["relationship_type"],
            resolution_status=row["resolution_status"],
            evidence=row["evidence"],
            source_file=row["source_file"],
            source_line=row["source_line"],
            metadata=json.loads(row["properties_json"]),
        )

    def replace_graph(
        self,
        nodes: Iterable[GraphNode],
        edges: Iterable[GraphEdge],
        metadata: dict[str, str],
    ) -> None:
        """Replace graph contents as one rollback-safe transaction."""

        node_rows = [
            (
                node.node_id,
                node.node_type,
                node.name,
                node.properties.get("qualified_name"),
                node.repository_id,
                node.source_file,
                node.source_line,
                json.dumps(
                    node.properties,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
            for node in nodes
        ]
        edge_rows = [
            (
                edge.edge_id,
                edge.source_node_id,
                edge.target_node_id,
                edge.relationship_type,
                edge.resolution_status,
                edge.evidence,
                edge.source_file,
                edge.source_line,
                json.dumps(
                    edge.metadata,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
            for edge in edges
        ]
        try:
            self.connection.execute("BEGIN IMMEDIATE")
            self.connection.execute("DELETE FROM edges")
            self.connection.execute("DELETE FROM nodes")
            self.connection.executemany(
                """
                INSERT INTO nodes (
                    node_id, node_type, name, qualified_name,
                    repository_id, source_file, source_line, properties_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                node_rows,
            )
            self.connection.executemany(
                """
                INSERT INTO edges (
                    edge_id, source_node_id, target_node_id,
                    relationship_type, resolution_status, evidence,
                    source_file, source_line, properties_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                edge_rows,
            )
            self.connection.executemany(
                "INSERT OR REPLACE INTO graph_metadata(key, value) "
                "VALUES (?, ?)",
                sorted(metadata.items()),
            )
            self.connection.commit()
        except Exception:
            self.connection.rollback()
            raise

    def get_node(self, node_id: str) -> GraphNode | None:
        row = self.connection.execute(
            "SELECT * FROM nodes WHERE node_id = ?",
            (node_id,),
        ).fetchone()
        return self._node_from_row(row)

    def get_neighbors(self, node_id: str) -> list[GraphNode]:
        rows = self.connection.execute(
            """
            SELECT DISTINCT nodes.*
            FROM nodes
            JOIN edges ON (
                edges.source_node_id = nodes.node_id
                OR edges.target_node_id = nodes.node_id
            )
            WHERE edges.source_node_id = ?
               OR edges.target_node_id = ?
            ORDER BY nodes.node_type, nodes.name, nodes.node_id
            """,
            (node_id, node_id),
        ).fetchall()
        return [
            node
            for row in rows
            if (node := self._node_from_row(row)) is not None
            and node.node_id != node_id
        ]

    def get_incoming_edges(self, node_id: str) -> list[GraphEdge]:
        rows = self.connection.execute(
            "SELECT * FROM edges WHERE target_node_id = ? "
            "ORDER BY relationship_type, edge_id",
            (node_id,),
        ).fetchall()
        return [self._edge_from_row(row) for row in rows]

    def get_outgoing_edges(self, node_id: str) -> list[GraphEdge]:
        rows = self.connection.execute(
            "SELECT * FROM edges WHERE source_node_id = ? "
            "ORDER BY relationship_type, edge_id",
            (node_id,),
        ).fetchall()
        return [self._edge_from_row(row) for row in rows]

    def get_edges_by_type(self, relationship_type: str) -> list[GraphEdge]:
        rows = self.connection.execute(
            "SELECT * FROM edges WHERE relationship_type = ? "
            "ORDER BY source_node_id, target_node_id, edge_id",
            (relationship_type,),
        ).fetchall()
        return [self._edge_from_row(row) for row in rows]

    def find_entities_by_name(self, name: str) -> list[GraphNode]:
        rows = self.connection.execute(
            "SELECT * FROM nodes WHERE node_type = 'Entity' AND name = ? "
            "ORDER BY qualified_name, source_file, node_id",
            (name,),
        ).fetchall()
        return [
            node
            for row in rows
            if (node := self._node_from_row(row)) is not None
        ]

    def find_entities_by_qualified_name(
        self,
        name: str,
    ) -> list[GraphNode]:
        rows = self.connection.execute(
            "SELECT * FROM nodes WHERE node_type = 'Entity' "
            "AND qualified_name = ? ORDER BY source_file, node_id",
            (name,),
        ).fetchall()
        return [
            node
            for row in rows
            if (node := self._node_from_row(row)) is not None
        ]

    def get_file_entities(self, file_path: str) -> list[GraphNode]:
        rows = self.connection.execute(
            "SELECT * FROM nodes WHERE node_type = 'Entity' "
            "AND source_file = ? ORDER BY source_line, qualified_name",
            (file_path,),
        ).fetchall()
        return [
            node
            for row in rows
            if (node := self._node_from_row(row)) is not None
        ]

    def get_function_callers(self, entity_id: str) -> list[GraphNode]:
        rows = self.connection.execute(
            """
            SELECT DISTINCT nodes.*
            FROM nodes
            JOIN edges ON edges.source_node_id = nodes.node_id
            WHERE edges.target_node_id = ?
              AND edges.relationship_type = 'CALLS'
            ORDER BY nodes.name, nodes.node_id
            """,
            (entity_id,),
        ).fetchall()
        return [
            node
            for row in rows
            if (node := self._node_from_row(row)) is not None
        ]

    def get_function_dependencies(self, entity_id: str) -> list[GraphNode]:
        rows = self.connection.execute(
            """
            SELECT DISTINCT nodes.*
            FROM nodes
            JOIN edges ON edges.target_node_id = nodes.node_id
            WHERE edges.source_node_id = ?
              AND edges.relationship_type IN (
                  'CALLS', 'REFERENCES', 'IMPORTS', 'DEPENDS_ON'
              )
            ORDER BY nodes.node_type, nodes.name, nodes.node_id
            """,
            (entity_id,),
        ).fetchall()
        return [
            node
            for row in rows
            if (node := self._node_from_row(row)) is not None
        ]

    def get_class_inheritance(self, entity_id: str) -> list[GraphNode]:
        rows = self.connection.execute(
            """
            SELECT DISTINCT nodes.*
            FROM nodes
            JOIN edges ON edges.target_node_id = nodes.node_id
            WHERE edges.source_node_id = ?
              AND edges.relationship_type IN ('INHERITS', 'IMPLEMENTS')
            ORDER BY nodes.name, nodes.node_id
            """,
            (entity_id,),
        ).fetchall()
        return [
            node
            for row in rows
            if (node := self._node_from_row(row)) is not None
        ]

    def get_repository_graph_statistics(self) -> dict[str, Any]:
        node_counts = {
            row["node_type"]: row["count"]
            for row in self.connection.execute(
                "SELECT node_type, COUNT(*) AS count FROM nodes "
                "GROUP BY node_type ORDER BY node_type"
            )
        }
        edge_counts = {
            row["relationship_type"]: row["count"]
            for row in self.connection.execute(
                "SELECT relationship_type, COUNT(*) AS count FROM edges "
                "GROUP BY relationship_type ORDER BY relationship_type"
            )
        }
        return {
            "node_count": sum(node_counts.values()),
            "edge_count": sum(edge_counts.values()),
            "node_counts_by_type": node_counts,
            "edge_counts_by_type": edge_counts,
        }

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

