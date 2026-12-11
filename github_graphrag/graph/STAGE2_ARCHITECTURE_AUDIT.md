# Stage 2 Architecture Audit

Observed before Stage 2 implementation.

## Existing models and persistence

- `CodeEntity` in `parsing/entity_extractor.py` contains `entity_type`,
  `name`, `qualified_name`, `file_path`, line bounds, `parameters`,
  `return_type`, `bases`, `docstring`, `language`, `parent_scope`,
  `signature`, `source_code`, and optional `entity_id`.
- `ImportReference` contains the import statement/type/items, file path,
  line bounds, and language. `FunctionCall` contains callee, optional caller,
  file path, line bounds, and language.
- `CodeRelationship` contains relationship type, source and target names,
  file path, line bounds, resolution status, and source evidence. It does
  not contain entity IDs or repository IDs.
- `ExtractionResult` holds entities, imports, calls, relationships, profile
  name, and generic-fallback status in memory.
- Entity IDs are SHA-256 values derived from language, file path, entity
  type, qualified name, and start line. The processor passed an absolute
  path to the parser, so entity IDs were checkout-path-dependent.
- Code chunk IDs are SHA-256 values derived from relative file path,
  qualified name, start line, part index, and chunk content. Unified code
  chunks retain optional entity IDs, parent scopes, and signatures.
  Documentation chunks carry section metadata and no entity ID.
- The repository processor persisted `chunks.jsonl`, `report.json`, and
  `file_manifest.json`. It retained extraction counts in the manifest/report,
  but did not persist complete entities or relationships.
- Manifest file entries contain relative path, extension, detected language,
  document format, file size, SHA-256 source hash, status, chunk count,
  timestamp, binary/oversize flags, and optional extraction/error details.

## Flask artifacts observed

The processed Flask output contained all three Stage 1.5 artifacts, 2,408
chunk records, and 236 manifest file records. It did not contain
`entities.jsonl` or `relationships.jsonl`.

## Graph/storage state

There was no `github_graphrag/graph` implementation or graph test suite.
`requirements.txt` lists Neo4j and NetworkX, but no integrated graph-storage
code uses them. SQLite is available through Python's standard library and
is the selected local persistent backend; no dependency addition is needed.

## Baseline

Before implementation, `uv run python -m pytest -v tests` passed all 38 tests.
