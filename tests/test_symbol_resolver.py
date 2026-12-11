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
            "utils.py": {},
            "src/utils.py": {},
        },
        entities=[
            _entity("root-calc", "utils.py", "calculate", "calculate"),
            _entity("src-calc", "src/utils.py", "calculate", "calculate"),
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
    assert resolved[0]["metadata"]["resolution_reason"] == (
        "ambiguous_module_candidates"
    )
    assert resolved[0]["metadata"]["candidate_files"] == [
        "src/utils.py",
        "utils.py",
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
    assert by_id["super-call"]["metadata"]["resolution_reason"] == (
        "self_reference_guard"
    )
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


def test_python_standard_library_names_do_not_match_nested_repository_files():
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={
            "src/main.py": {},
            "src/flask/__init__.py": {},
            "src/flask/json/__init__.py": {},
            "src/flask/logging.py": {},
            "src/utils.py": {},
        },
        entities=[
            _entity(
                "jsonify",
                "src/flask/json/__init__.py",
                "jsonify",
                "jsonify",
            ),
            _entity(
                "create-logger",
                "src/flask/logging.py",
                "create_logger",
                "create_logger",
            ),
            _entity("calculate", "src/utils.py", "calculate", "calculate"),
        ],
    )
    relationships = [
        _relationship(
            "json-module",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "json",
            "import json",
            {"import_statement": "import json"},
        ),
        _relationship(
            "json-symbol",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "json",
            "from json import loads",
            {"import_statement": "from json import loads"},
        ),
        _relationship(
            "logging-module",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "logging",
            "import logging",
            {"import_statement": "import logging"},
        ),
        _relationship(
            "logging-symbol",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "logging",
            "from logging import getLogger",
            {"import_statement": "from logging import getLogger"},
        ),
        _relationship(
            "flask-json",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "flask.json",
            "from flask.json import jsonify",
            {"import_statement": "from flask.json import jsonify"},
        ),
        _relationship(
            "flask-logging",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "flask.logging",
            "from flask.logging import create_logger",
            {"import_statement": "from flask.logging import create_logger"},
        ),
        _relationship(
            "local-alias",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "utils",
            "from utils import calculate as calc",
            {"import_statement": "from utils import calculate as calc"},
        ),
        _relationship(
            "external-package",
            "IMPORTS",
            "src/main.py",
            "src/main.py",
            "third_party",
            "import third_party",
            {"import_statement": "import third_party"},
        ),
    ]
    relationships[0]["target_file"] = "src/flask/json/__init__.py"
    relationships[0]["target_entity_id"] = "jsonify"

    resolved, _ = resolver.resolve_relationships(relationships)
    by_id = {item["relationship_id"]: item for item in resolved}

    for relationship_id in ("json-module", "json-symbol", "logging-module", "logging-symbol"):
        assert by_id[relationship_id]["resolution_status"] == "builtin"
        assert by_id[relationship_id].get("target_file") is None
        assert by_id[relationship_id]["metadata"]["resolution_reason"] == (
            "standard_library"
        )

    assert by_id["flask-json"]["target_file"] == (
        "src/flask/json/__init__.py"
    )
    assert by_id["flask-json"]["resolution_status"] == "resolved_internal"
    assert by_id["flask-logging"]["target_file"] == "src/flask/logging.py"
    assert by_id["flask-logging"]["resolution_status"] == "resolved_internal"
    assert by_id["local-alias"]["target_file"] == "src/utils.py"
    assert by_id["local-alias"]["resolution_status"] == "resolved_internal"
    assert by_id["external-package"]["resolution_status"] == "external"


def test_python_absolute_import_roots_allow_exact_local_stdlib_shadow():
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={
            "src/main.py": {},
            "src/json.py": {},
        },
        entities=[
            _entity("local-json", "src/json.py", "loads", "loads"),
        ],
    )
    relationship = _relationship(
        "local-json-import",
        "IMPORTS",
        "src/main.py",
        "src/main.py",
        "json",
        "from json import loads",
        {"import_statement": "from json import loads"},
    )

    resolved, _ = resolver.resolve_relationships([relationship])

    assert resolved[0]["target_file"] == "src/json.py"
    assert resolved[0]["resolution_status"] == "resolved_internal"
    assert resolved[0]["metadata"]["resolved_bindings"][0][
        "target_entity_id"
    ] == "local-json"


def test_ambiguous_python_module_keeps_binding_ambiguous():
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={
            "main.py": {},
            "utils.py": {},
            "src/utils.py": {},
        },
        entities=[
            _entity("root-calc", "utils.py", "calculate", "calculate"),
            _entity("src-calc", "src/utils.py", "calculate", "calculate"),
        ],
    )
    relationship = _relationship(
        "ambiguous-module",
        "IMPORTS",
        "main.py",
        "main.py",
        "utils",
        "import utils",
        {"import_statement": "import utils"},
    )

    resolved, _ = resolver.resolve_relationships([relationship])
    imported = resolved[0]
    binding = imported["metadata"]["resolved_bindings"][0]

    assert imported["resolution_status"] == "ambiguous"
    assert binding["resolution_status"] == "ambiguous"
    assert binding["target_entity_id"] is None
    assert binding["module_files"] == ["src/utils.py", "utils.py"]
    assert binding["resolution_reason"] == "ambiguous_module_candidates"


def test_python_builtin_inheritance_and_local_shadow_resolution():
    local_dict = _entity("local-dict", "src/custom.py", "dict", "dict")
    local_dict["entity_type"] = "class"
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={
            "src/errors.py": {},
            "src/custom.py": {},
        },
        entities=[
            _entity("custom-error", "src/errors.py", "CustomError", "CustomError"),
            local_dict,
            _entity("my-dict", "src/custom.py", "MyDictionary", "MyDictionary"),
        ],
    )
    builtin_base = _relationship(
        "builtin-base",
        "INHERITS",
        "src/errors.py",
        "CustomError",
        "Exception",
        "Exception",
    )
    builtin_base["source_entity_id"] = "custom-error"
    local_base = _relationship(
        "local-base",
        "INHERITS",
        "src/custom.py",
        "MyDictionary",
        "dict",
        "dict",
    )
    local_base["source_entity_id"] = "my-dict"

    resolved, _ = resolver.resolve_relationships([builtin_base, local_base])
    by_id = {item["relationship_id"]: item for item in resolved}

    assert by_id["builtin-base"]["resolution_status"] == "builtin"
    assert by_id["builtin-base"].get("target_entity_id") is None
    assert by_id["builtin-base"]["metadata"]["resolution_reason"] == (
        "builtin_symbol"
    )
    assert by_id["local-base"]["resolution_status"] == "resolved_internal"
    assert by_id["local-base"]["target_entity_id"] == "local-dict"


def test_dynamic_python_call_stays_unknown_with_evidence_reason():
    source = _entity("source", "src/main.py", "main", "main")
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={"src/main.py": {}},
        entities=[source],
    )
    call = _relationship(
        "dynamic-call",
        "CALLS",
        "src/main.py",
        "main",
        "app.route",
        "app.route('/path')",
    )
    call["source_entity_id"] = "source"

    resolved, _ = resolver.resolve_relationships([call])

    assert resolved[0]["resolution_status"] == "unknown"
    assert resolved[0]["metadata"]["resolution_reason"] == (
        "dynamic_receiver_unresolved"
    )


def test_call_without_source_entity_records_missing_source_reason():
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={"src/main.py": {}},
        entities=[],
    )
    call = _relationship(
        "missing-source-call",
        "CALLS",
        "src/main.py",
        "main",
        "helper",
        "helper()",
    )

    resolved, _ = resolver.resolve_relationships([call])

    assert resolved[0]["resolution_status"] == "unknown"
    assert resolved[0]["metadata"]["resolution_reason"] == (
        "missing_source_entity"
    )
