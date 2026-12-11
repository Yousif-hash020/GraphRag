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
Resolution coverage is included in `graph_report.json` by language. When
supported by direct resolver evidence, relationship metadata also includes a
`resolution_reason`, such as `standard_library`, `builtin_symbol`,
`ambiguous_module_candidates`, `dynamic_receiver_unresolved`,
`missing_source_entity`, `self_reference_guard`,
`no_matching_internal_symbol`, `external_dependency`, or
`unsupported_language_syntax`. Older JSONL records without this optional
field remain valid.

## Symbol resolution and provenance

The resolver indexes files and extracted entities by language, qualified name,
and source file before examining imports. It resolves a relationship only when
its import path or binding identifies a unique repository target. Python
absolute imports use qualified paths at configured or conventional import
roots; relative imports are resolved from the importing file. C and C++ quoted
includes search the importing directory, repository root, conventional include
directories, and configured `compile_commands.json` include roots. Angle
bracket headers are treated as external. C# namespace/using aliases and PHP
namespace/use aliases use extracted qualified type names.

`resolved_internal` means the target is uniquely supported by repository
evidence. `external` and `builtin` describe dependencies that are not
repository entities. `ambiguous` retains candidate IDs or files when multiple
targets match. `unresolved_internal` means an internal target was indicated
but the requested symbol was not found. `unknown` is retained when the
available evidence does not justify a stronger conclusion. In particular,
importing a module does not establish a dynamic receiver's runtime type, and
missing source entities are not fabricated.

Each graph edge created from a source relationship retains its
`relationship_id` in metadata. Import edges that map the same relationship,
type, source, and target are emitted once; distinct alias/imported-name and
binding-resolution metadata is retained in the edge's `bindings` list. Edges
with different source relationship IDs remain distinct. The graph builder's
`relationship_statistics` reports source relationship coverage,
provenance-linked and derived edge counts, relationships without a graph
representation, and semantic duplicate mappings merged during construction.
`DEPENDS_ON` edges are intentional dependency projections, not duplicate
`IMPORTS` relationships.

## Resolver support matrix

The matrix reflects committed synthetic-fixture tests, not a promise of
complete language semantics.

| Language | Verified patterns | Known limits |
| --- | --- | --- |
| Python | Qualified absolute and relative module paths, aliases, standard-library and built-in imports, built-in inheritance, ambiguous modules | Dynamic receiver types and unsupported import-root layouts remain unresolved |
| JavaScript | Relative module imports, named imports, aliases | Package export maps and runtime module resolution are not modeled |
| TypeScript | Relative module imports, named imports, aliases | `tsconfig` path aliases and package export maps are not modeled |
| Java | Package imports and qualified types | Wildcard and module-system edge cases are not fully modeled |
| Go | `go.mod` module paths and package imports | Build tags and platform-specific file selection are not modeled |
| Rust | `crate`/module paths and `use` aliases | Macro expansion and complex grouped imports are not modeled |
| C | Quoted headers, normalized relative paths, ambiguity | Full compiler include semantics and macros are not evaluated |
| C++ | Quoted headers and external angle-bracket includes | Full compiler include semantics, modules, and macros are not evaluated |
| C# | Namespaces, `using` directives, type aliases, cross-file member calls | `global using`, static imports, and advanced project/assembly references have limited support |
| PHP | Namespaced classes, `use` aliases, cross-file member calls | Grouped imports, trait composition, and dynamic class names are not modeled |
| Bash | Existing unresolved-call behavior is preserved | Shell execution and command lookup are not statically resolved |

Language support is intentionally partial: unsupported syntax stays unresolved
instead of being guessed. Add or extend fixture tests before describing a
pattern as supported.

## Tests

Run the resolver and graph-builder regression tests with:

```powershell
.venv\Scripts\python.exe -m pytest -v tests\test_symbol_resolver.py tests\test_symbol_resolver_languages.py tests\test_graph_builder.py
```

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
