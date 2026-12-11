from github_graphrag.graph.symbol_resolver import SymbolResolver


def _entity(entity_id, file_path, name, qualified_name):
    return {
        "entity_id": entity_id,
        "file_path": file_path,
        "name": name,
        "qualified_name": qualified_name,
        "start_line": 1,
    }


def _relationship(
    relationship_id,
    relationship_type,
    source_file,
    source_name,
    target_name,
    evidence,
    metadata=None,
):
    return {
        "relationship_id": relationship_id,
        "relationship_type": relationship_type,
        "source_file": source_file,
        "source_name": source_name,
        "target_name": target_name,
        "language": "python",
        "source_line": 1,
        "resolution_status": "unknown",
        "evidence": evidence,
        "metadata": metadata or {},
    }


def test_resolves_python_import_alias_and_call_without_global_guessing():
    entities = [
        _entity("target", "src/utils.py", "calculate", "calculate"),
        _entity("unrelated", "other/helpers.py", "calculate", "calculate"),
    ]
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={
            "src/main.py": {},
            "src/utils.py": {},
            "other/helpers.py": {},
        },
        entities=entities,
    )
    relationships = [
        _relationship(
            "import",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "utils",
            "from utils import calculate as calc",
            {"import_statement": "from utils import calculate as calc"},
        ),
        _relationship(
            "call",
            "CALLS",
            "src/main.py",
            "main",
            "calc",
            "calc()",
        ),
        _relationship(
            "unknown-call",
            "CALLS",
            "src/main.py",
            "main",
            "unimported",
            "unimported()",
        ),
    ]

    resolved, coverage = resolver.resolve_relationships(relationships)

    call = next(item for item in resolved if item["relationship_id"] == "call")
    unknown = next(
        item for item in resolved
        if item["relationship_id"] == "unknown-call"
    )
    assert call["target_entity_id"] == "target"
    assert call["resolution_status"] == "resolved_internal"
    assert unknown.get("target_entity_id") is None
    assert unknown["resolution_status"] == "unknown"
    assert coverage["python"]["resolved_internal"] == 2


def test_marks_ambiguous_module_import_instead_of_guessing():
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={
            "src/main.py": {},
            "one/utils.py": {},
            "two/utils.py": {},
        },
        entities=[
            _entity("one-calc", "one/utils.py", "calculate", "calculate"),
            _entity("two-calc", "two/utils.py", "calculate", "calculate"),
        ],
    )
    relationship = _relationship(
        "ambiguous-import",
        "IMPORTS",
        "src/main.py",
        "src/main.py",
        "utils",
        "from utils import calculate",
        {"import_statement": "from utils import calculate"},
    )

    resolved, _ = resolver.resolve_relationships([relationship])

    assert resolved[0]["resolution_status"] == "ambiguous"
    assert resolved[0]["metadata"]["candidate_files"] == [
        "one/utils.py",
        "two/utils.py",
    ]


def test_resolves_relative_package_submodule_import():
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={
            "src/pkg/__init__.py": {},
            "src/pkg/db.py": {},
        },
        entities=[
            _entity("db-module", "src/pkg/db.py", "db", "db"),
        ],
    )
    relationship = _relationship(
        "relative-import",
        "IMPORTS",
        "src/pkg/__init__.py",
        "src/pkg/__init__.py",
        ".",
        "from . import db",
        {"import_statement": "from . import db"},
    )

    resolved, _ = resolver.resolve_relationships([relationship])

    assert resolved[0]["target_file"] == "src/pkg/db.py"
    assert resolved[0]["resolution_status"] == "resolved_internal"


def test_downgrades_unproven_self_reference_but_keeps_direct_recursion():
    entity = _entity("function", "src/functions.py", "run", "run")
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={"src/functions.py": {}},
        entities=[entity],
    )
    super_call = _relationship(
        "super-call",
        "CALLS",
        "src/functions.py",
        "run",
        "run",
        "super().run()",
        {"extraction_target_entity_id": "function"},
    )
    super_call["source_entity_id"] = "function"
    super_call["target_entity_id"] = "function"
    recursive_call = _relationship(
        "recursive-call",
        "CALLS",
        "src/functions.py",
        "run",
        "run",
        "run()",
        {"extraction_target_entity_id": "function"},
    )
    recursive_call["source_entity_id"] = "function"
    recursive_call["target_entity_id"] = "function"

    resolved, _ = resolver.resolve_relationships([super_call, recursive_call])
    by_id = {item["relationship_id"]: item for item in resolved}

    assert by_id["super-call"]["target_entity_id"] is None
    assert by_id["super-call"]["resolution_status"] == "unresolved_internal"
    assert by_id["recursive-call"]["target_entity_id"] == "function"
    assert by_id["recursive-call"]["metadata"]["confirmed_recursive_call"]


def test_import_binding_prevents_false_self_call_resolution():
    entity = _entity("loads", "src/module.py", "loads", "loads")
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={"src/module.py": {}},
        entities=[entity],
    )
    imported = _relationship(
        "json-import",
        "IMPORTS",
        "src/module.py",
        "src/module.py",
        "json",
        "from json import loads",
        {"import_statement": "from json import loads"},
    )
    call = _relationship(
        "json-loads",
        "CALLS",
        "src/module.py",
        "loads",
        "TaggedJSONSerializer.loads",
        "loads(value)",
        {"extraction_target_entity_id": "loads"},
    )
    call["source_entity_id"] = "loads"
    call["target_entity_id"] = "loads"

    resolved, _ = resolver.resolve_relationships([imported, call])
    call_result = next(
        item for item in resolved
        if item["relationship_id"] == "json-loads"
    )

    assert call_result["target_entity_id"] is None
    assert call_result["resolution_status"] == "builtin"
    assert call_result["metadata"]["external_dependency"] == "json"


def test_classifies_unresolved_python_imports_as_external_or_builtin():
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={"src/main.py": {}},
        entities=[],
    )
    external_import = _relationship(
        "external",
        "IMPORTS",
        "src/main.py",
        "src/main.py",
        "third_party",
        "import third_party",
        {"import_statement": "import third_party"},
    )
    builtin_import = _relationship(
        "builtin",
        "IMPORTS",
        "src/main.py",
        "src/main.py",
        "json",
        "import json",
        {"import_statement": "import json"},
    )

    resolved, _ = resolver.resolve_relationships([
        external_import,
        builtin_import,
    ])
    by_id = {item["relationship_id"]: item for item in resolved}

    assert by_id["external"]["resolution_status"] == "external"
    assert by_id["builtin"]["resolution_status"] == "builtin"


def test_resolves_typescript_named_import_with_alias():
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={
            "src/app.ts": {},
            "src/helpers.ts": {},
        },
        entities=[
            _entity(
                "calculate",
                "src/helpers.ts",
                "calculate",
                "calculate",
            ),
        ],
    )
    imported = _relationship(
        "ts-import",
        "IMPORTS",
        "src/app.ts",
        "src/app.ts",
        "./helpers",
        'import { calculate as compute } from "./helpers";',
        {
            "import_statement": (
                'import { calculate as compute } from "./helpers";'
            ),
        },
    )
    imported["language"] = "typescript"
    call = _relationship(
        "ts-call",
        "CALLS",
        "src/app.ts",
        "main",
        "compute",
        "compute()",
    )
    call["language"] = "typescript"

    resolved, _ = resolver.resolve_relationships([imported, call])
    by_id = {item["relationship_id"]: item for item in resolved}

    assert by_id["ts-import"]["target_file"] == "src/helpers.ts"
    assert by_id["ts-call"]["target_entity_id"] == "calculate"
    assert by_id["ts-call"]["resolution_status"] == "resolved_internal"
