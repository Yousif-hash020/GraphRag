# Repository processing

`process_repository()` converts a cloned repository into a stable collection of
code and documentation chunks. It uses the project language registry and
`LANGUAGE_RULES`; detected languages without extraction rules are reported as
unsupported instead of being treated as processed.

```powershell
uv run python -c "from pathlib import Path; from github_graphrag.ingestion.repository_processor import process_repository; result = process_repository(Path('data/repositories/pallets__flask-a91ba02537')); print(result.report)"
```

By default, artifacts are written outside the clone under
`data/processed/<repository_id>/`:

- `chunks.jsonl` contains the complete unified chunk collection.
- `entities.jsonl` contains each extracted entity and its source metadata.
- `relationships.jsonl` contains extracted relationships and their evidence.
- `file_manifest.json` records per-file hashes, classifications, processing
  status, and chunk counts.
- `report.json` contains processing statistics, errors, and stale chunk IDs.

Each artifact is replaced atomically. The five-file update is not a
transaction, so an interrupted run may leave artifacts from different runs;
the processor detects manifest/chunk count mismatches and asks for a full
rebuild instead of silently reusing incomplete data.

## Incremental processing

Each readable file is hashed with SHA-256. If its hash, repository path, and
processing options match the prior manifest, its saved chunks and manifest
entry are reused. New and modified files are parsed and chunked again; deleted
files are removed from the new chunk collection. `report.json` lists old chunk
IDs no longer present in `stale_chunk_ids`, allowing a later indexing stage to
remove corresponding vector records.

Use `full_rebuild=True` to bypass chunk reuse and process every discovered
file. Changing chunk or file-size options also disables reuse. Files excluded
by the sensitive-file policy are never read and therefore have a null hash in
the manifest. Read failures and processing failures are reported separately;
one file failure does not stop the rest of the repository.
