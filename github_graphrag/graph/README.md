# Persistent knowledge graph

The graph is built locally from repository-processing artifacts. It uses
SQLite from the Python standard library and adds no graph-store dependency.

```powershell
uv run python -c "from pathlib import Path; from github_graphrag.graph import build_knowledge_graph; result = build_knowledge_graph(Path('data/processed/pallets__flask-a91ba02537')); print(result)"
```

Run `process_repository()` first so the processed directory contains
`file_manifest.json`, `chunks.jsonl`, `entities.jsonl`, and
`relationships.jsonl`. The builder validates those inputs, resolves
high-confidence local references, and writes `nodes.jsonl`, `edges.jsonl`,
`graph.sqlite3`, `graph_report.json`, and the resolved relationship records.
Repeated full builds retain stable node and edge IDs for unchanged inputs.

The supported resolution statuses are `resolved_internal`,
`unresolved_internal`, `external`, `builtin`, `ambiguous`, and `unknown`.
External or standard-library imports are represented with
`ExternalDependency` nodes. Unresolved and ambiguous targets remain explicit
`UnresolvedSymbol` nodes; ambiguous or missing matches are not guessed.
Resolution coverage is included in `graph_report.json` by language.

Open the persistent store and query it without loading the complete graph:

```python
from pathlib import Path

from github_graphrag.graph import GraphStore

with GraphStore(Path("data/processed/pallets__flask-a91ba02537/graph.sqlite3")) as graph:
    flask_methods = graph.get_file_entities("src/flask/app.py")
    wsgi_app = next(
        node for node in flask_methods
        if node.properties.get("qualified_name") == "Flask.wsgi_app"
    )
    callers = graph.get_function_callers(wsgi_app.node_id)
```

`GraphStore` provides `get_node`, `get_neighbors`, `get_incoming_edges`,
`get_outgoing_edges`, `get_edges_by_type`, `find_entities_by_name`,
`find_entities_by_qualified_name`, `get_file_entities`,
`get_function_callers`, `get_function_dependencies`,
`get_class_inheritance`, and `get_repository_graph_statistics`.

Only full rebuilds are supported. Incremental graph updates are pending;
`build_knowledge_graph(..., full_rebuild=False)` fails explicitly rather than
risking stale cross-file edges.
