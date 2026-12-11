import sqlite3

import pytest

from github_graphrag.graph.graph_models import GraphEdge, GraphNode
from github_graphrag.graph.graph_store import GraphStore


def _repository():
    return GraphNode(
        node_id="repo",
        node_type="Repository",
        name="repo",
        repository_id="repo",
    )


def _file():
    return GraphNode(
        node_id="file",
        node_type="File",
        name="src/app.py",
        repository_id="repo",
        source_file="src/app.py",
    )


def _edge():
    return GraphEdge(
        edge_id="contains",
        source_node_id="repo",
        target_node_id="file",
        relationship_type="CONTAINS",
        resolution_status="resolved_internal",
    )


def test_store_persists_queries_and_reopens(tmp_path):
    database = tmp_path / "graph.sqlite3"
    with GraphStore(database) as store:
        store.replace_graph([_repository(), _file()], [_edge()], {})
        assert store.get_node("repo").name == "repo"
        assert store.get_neighbors("repo")[0].node_id == "file"
        assert store.get_outgoing_edges("repo")[0].edge_id == "contains"
        assert store.get_repository_graph_statistics()["edge_count"] == 1

    with GraphStore(database) as reopened:
        assert reopened.get_node("file").source_file == "src/app.py"
        assert reopened.get_edges_by_type("CONTAINS")[0].target_node_id == (
            "file"
        )


def test_replace_graph_rolls_back_on_invalid_edge(tmp_path):
    database = tmp_path / "graph.sqlite3"
    with GraphStore(database) as store:
        store.replace_graph([_repository(), _file()], [_edge()], {})
        invalid_edge = GraphEdge(
            edge_id="invalid",
            source_node_id="repo",
            target_node_id="missing",
            relationship_type="CALLS",
            resolution_status="unknown",
        )

        with pytest.raises(sqlite3.IntegrityError):
            store.replace_graph([_repository()], [invalid_edge], {})

        statistics = store.get_repository_graph_statistics()
        assert statistics["node_count"] == 2
        assert statistics["edge_count"] == 1
        assert store.get_node("file") is not None
