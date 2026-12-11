from __future__ import annotations

import json
from pathlib import Path

import pytest

from github_graphrag.graph.symbol_resolver import SymbolResolver
from github_graphrag.parsing.entity_extractor import extract_entities
from github_graphrag.parsing.parser import parse_source


def _entity(
    entity_id: str,
    file_path: str,
    name: str,
    qualified_name: str,
    language: str,
    *,
    entity_type: str = "function",
    parent_scope: str | None = None,
) -> dict:
    return {
        "entity_id": entity_id,
        "file_path": file_path,
        "name": name,
        "qualified_name": qualified_name,
        "language": language,
        "entity_type": entity_type,
        "parent_scope": parent_scope,
        "start_line": 1,
    }


def _relationship(
    relationship_id: str,
    language: str,
    source_file: str,
    target_name: str,
    statement: str,
    *,
    relationship_type: str = "IMPORTS",
    source_name: str | None = None,
    metadata: dict | None = None,
) -> dict:
    return {
        "relationship_id": relationship_id,
        "relationship_type": relationship_type,
        "source_file": source_file,
        "source_name": source_name or source_file,
        "target_name": target_name,
        "language": language,
        "source_line": 1,
        "resolution_status": "unknown",
        "evidence": statement,
        "metadata": metadata or {"import_statement": statement},
    }


def _make_resolver(
    tmp_path: Path,
    files: dict[str, str],
    entities: list[dict],
    *,
    go_module: str | None = None,
) -> SymbolResolver:
    for relative_path, content in files.items():
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    if go_module:
        (tmp_path / "go.mod").write_text(
            f"module {go_module}\n",
            encoding="utf-8",
        )
    return SymbolResolver(
        repository_id="language-fixture",
        repository_path=str(tmp_path),
        manifest_files={path: {} for path in files},
        entities=entities,
    )


@pytest.mark.parametrize(
    (
        "language",
        "source_file",
        "target_file",
        "target_name",
        "statement",
        "entity_name",
        "entity_qualified_name",
        "alias",
        "call_name",
        "go_module",
    ),
    [
        (
            "python",
            "src/main.py",
            "src/utils.py",
            "utils",
            "from utils import calculate as calc",
            "calculate",
            "calculate",
            "calc",
            "calc",
            None,
        ),
        (
            "javascript",
            "src/main.js",
            "src/utils.js",
            "./utils",
            'import { calculate as calc } from "./utils";',
            "calculate",
            "calculate",
            "calc",
            "calc",
            None,
        ),
        (
            "typescript",
            "src/main.ts",
            "src/utils.ts",
            "./utils",
            'import { calculate as calc } from "./utils";',
            "calculate",
            "calculate",
            "calc",
            "calc",
            None,
        ),
        (
            "java",
            "src/main/java/com/acme/Main.java",
            "src/main/java/com/acme/Api.java",
            "com.acme.Api",
            "import com.acme.Api;",
            "Api",
            "com.acme.Api",
            "Api",
            "Api",
            None,
        ),
        (
            "go",
            "cmd/main.go",
            "pkg/api.go",
            "example.com/project/pkg",
            'import "example.com/project/pkg"',
            "Api",
            "Api",
            "pkg",
            "pkg.Api",
            "example.com/project",
        ),
        (
            "rust",
            "src/main.rs",
            "src/models.rs",
            "crate::models::Api",
            "use crate::models::Api;",
            "Api",
            "Api",
            "Api",
            "Api",
            None,
        ),
    ],
)
def test_language_specific_imports_resolve_cross_file_entities(
    tmp_path: Path,
    language: str,
    source_file: str,
    target_file: str,
    target_name: str,
    statement: str,
    entity_name: str,
    entity_qualified_name: str,
    alias: str,
    call_name: str,
    go_module: str | None,
) -> None:
    resolver = _make_resolver(
        tmp_path,
        {
            source_file: statement,
            target_file: "class Api: pass\n",
        },
        [
            _entity(
                "target",
                target_file,
                entity_name,
                entity_qualified_name,
                language,
                entity_type="class" if language == "java" else "function",
            ),
        ],
        go_module=go_module,
    )
    imported = _relationship(
        f"{language}-import",
        language,
        source_file,
        target_name,
        statement,
    )
    call = _relationship(
        f"{language}-call",
        language,
        source_file,
        call_name,
        f"{call_name}()",
        relationship_type="CALLS",
        source_name="main",
    )

    relationships, _ = resolver.resolve_relationships([imported, call])
    by_id = {item["relationship_id"]: item for item in relationships}

    assert by_id[f"{language}-import"]["resolution_status"] == (
        "resolved_internal"
    )
    assert by_id[f"{language}-call"]["target_entity_id"] == "target"
    assert by_id[f"{language}-call"]["resolution_status"] == (
        "resolved_internal"
    )
    binding = next(
        binding
        for binding in by_id[f"{language}-import"]["metadata"][
            "resolved_bindings"
        ]
        if binding["alias"] == alias
    )
    if language == "go":
        assert binding["resolution_status"] == "resolved_internal"
    else:
        assert binding["target_entity_id"] == "target"


@pytest.mark.parametrize(
    ("language", "source_file", "target_name", "statement", "candidate_files"),
    [
        (
            "javascript",
            "src/main.js",
            "./utils",
            'import { Api } from "./utils";',
            ["src/utils.js", "src/utils/index.js"],
        ),
        (
            "typescript",
            "src/main.ts",
            "./utils",
            'import { Api } from "./utils";',
            ["src/utils.ts", "src/utils/index.ts"],
        ),
        (
            "java",
            "src/main/java/com/acme/Main.java",
            "com.acme.Api",
            "import com.acme.Api;",
            [
                "src/main/java/com/acme/Api.java",
                "vendor/com/acme/Api.java",
            ],
        ),
        (
            "rust",
            "src/main.rs",
            "crate::models",
            "use crate::models::Api;",
            ["src/models.rs", "src/models/mod.rs"],
        ),
    ],
)
def test_module_import_ambiguity_is_preserved(
    tmp_path: Path,
    language: str,
    source_file: str,
    target_name: str,
    statement: str,
    candidate_files: list[str],
) -> None:
    resolver = _make_resolver(
        tmp_path,
        {
            source_file: statement,
            **{file_path: "" for file_path in candidate_files},
        },
        [
            _entity(
                f"candidate-{index}",
                file_path,
                "Api",
                "Api",
                language,
            )
            for index, file_path in enumerate(candidate_files)
        ],
    )
    imported = _relationship(
        f"{language}-ambiguous-import",
        language,
        source_file,
        target_name,
        statement,
    )

    resolved, _ = resolver.resolve_relationships([imported])

    assert resolved[0]["resolution_status"] == "ambiguous"
    assert resolved[0]["metadata"]["candidate_files"] == candidate_files
    binding = resolved[0]["metadata"]["resolved_bindings"][0]
    assert binding["resolution_status"] == "ambiguous"
    assert binding["target_entity_id"] is None


@pytest.mark.parametrize(
    ("language", "source_file", "header", "include", "statement"),
    [
        ("c", "src/main.c", "src/api.h", "api.h", '#include "api.h"'),
        (
            "c",
            "src/main.c",
            "src/api.h",
            "./api.h",
            '#include "./api.h"',
        ),
        (
            "cpp",
            "src/main.cpp",
            "src/api.hpp",
            "api.hpp",
            '#include "api.hpp"',
        ),
        (
            "cpp",
            "src/main.cpp",
            "src/api.hpp",
            "./api.hpp",
            '#include "./api.hpp"',
        ),
    ],
)
def test_c_and_cpp_quoted_headers_resolve(
    tmp_path: Path,
    language: str,
    source_file: str,
    header: str,
    include: str,
    statement: str,
) -> None:
    resolver = _make_resolver(
        tmp_path,
        {source_file: statement, header: "typedef int Api;\n"},
        [],
    )
    relationship = _relationship(
        f"{language}-{include}",
        language,
        source_file,
        include,
        statement,
    )

    resolved, _ = resolver.resolve_relationships([relationship])

    assert resolved[0]["target_file"] == header
    assert resolved[0]["resolution_status"] == "resolved_internal"


def test_c_and_cpp_include_paths_are_ambiguous_or_external_when_appropriate(
    tmp_path: Path,
) -> None:
    ambiguous_resolver = _make_resolver(
        tmp_path / "ambiguous",
        {
            "src/main.cpp": '#include "api.hpp"',
            "src/api.hpp": "struct Api {};\n",
            "include/api.hpp": "struct Api {};\n",
        },
        [],
    )
    ambiguous = _relationship(
        "ambiguous-header",
        "cpp",
        "src/main.cpp",
        "api.hpp",
        '#include "api.hpp"',
    )
    system = _relationship(
        "system-header",
        "cpp",
        "src/main.cpp",
        "stdio.h",
        "#include <stdio.h>",
    )

    results, _ = ambiguous_resolver.resolve_relationships([ambiguous, system])
    by_id = {item["relationship_id"]: item for item in results}

    assert by_id["ambiguous-header"]["resolution_status"] == "ambiguous"
    assert by_id["ambiguous-header"]["metadata"]["candidate_files"] == [
        "include/api.hpp",
        "src/api.hpp",
    ]
    assert by_id["system-header"]["resolution_status"] == "external"


def test_nested_and_configured_c_include_paths_resolve(tmp_path: Path) -> None:
    nested_resolver = _make_resolver(
        tmp_path / "nested",
        {
            "src/main.c": '#include "nested/api.h"',
            "src/nested/api.h": "typedef int Api;\n",
        },
        [],
    )
    nested = _relationship(
        "nested-header",
        "c",
        "src/main.c",
        "nested/api.h",
        '#include "nested/api.h"',
    )
    nested_result, _ = nested_resolver.resolve_relationships([nested])
    assert nested_result[0]["target_file"] == "src/nested/api.h"

    compile_commands = json.dumps([
        {
            "directory": str(tmp_path / "configured"),
            "command": "cc -I vendor/include src/main.c",
            "file": "src/main.c",
        },
    ])
    configured_resolver = _make_resolver(
        tmp_path / "configured",
        {
            "src/main.c": '#include "api.h"',
            "vendor/include/api.h": "typedef int Api;\n",
            "compile_commands.json": compile_commands,
        },
        [],
    )
    configured = _relationship(
        "configured-header",
        "c",
        "src/main.c",
        "api.h",
        '#include "api.h"',
    )
    configured_result, _ = configured_resolver.resolve_relationships(
        [configured]
    )
    assert configured_result[0]["target_file"] == "vendor/include/api.h"


def _entities_from_source(language: str, file_path: str, source: str) -> list[dict]:
    extraction = extract_entities(
        parse_source(source, language, Path(file_path)),
    )
    return [
        {
            "entity_id": entity.entity_id,
            "file_path": entity.file_path,
            "name": entity.name,
            "qualified_name": entity.qualified_name,
            "language": entity.language,
            "entity_type": entity.entity_type,
            "parent_scope": entity.parent_scope,
            "start_line": entity.start_line,
        }
        for entity in extraction.entities
    ]


def _imports_from_source(language: str, file_path: str, source: str) -> list[dict]:
    extraction = extract_entities(
        parse_source(source, language, Path(file_path)),
    )
    return [
        _relationship(
            f"{language}-import-{index}",
            language,
            relationship.file_path,
            relationship.target,
            relationship.evidence,
        )
        for index, relationship in enumerate(extraction.relationships)
        if relationship.relationship_type == "IMPORTS"
    ]


@pytest.mark.parametrize(
    ("language", "type_file", "type_source", "import_file", "import_source", "qualified_name", "alias", "call_name"),
    [
        (
            "csharp",
            "src/Api.cs",
            "namespace Demo.Services { public class Api { public void Run() {} } }",
            "src/Main.cs",
            "using Api = Demo.Services.Api;\n",
            "Demo.Services.Api",
            "Api",
            "Api.Run",
        ),
        (
            "php",
            "src/Api.php",
            "<?php\nnamespace App\\Models;\nclass Api { public function run() {} }\n",
            "src/Main.php",
            "<?php\nuse App\\Models\\Api as ApiModel;\n",
            "App\\Models\\Api",
            "ApiModel",
            "ApiModel.run",
        ),
    ],
)
def test_csharp_and_php_namespaced_aliases_resolve_types_and_members(
    tmp_path: Path,
    language: str,
    type_file: str,
    type_source: str,
    import_file: str,
    import_source: str,
    qualified_name: str,
    alias: str,
    call_name: str,
) -> None:
    entities = _entities_from_source(language, type_file, type_source)
    assert any(entity["qualified_name"] == qualified_name for entity in entities)
    imports = _imports_from_source(language, import_file, import_source)
    resolver = _make_resolver(
        tmp_path,
        {
            type_file: type_source,
            import_file: import_source,
        },
        entities,
    )
    call = _relationship(
        f"{language}-member-call",
        language,
        import_file,
        call_name,
        f"{call_name}()",
        relationship_type="CALLS",
        source_name="main",
    )

    resolved, _ = resolver.resolve_relationships([*imports, call])
    by_id = {item["relationship_id"]: item for item in resolved}
    member_name = "Run" if language == "csharp" else "run"

    assert by_id[f"{language}-member-call"]["target_name"] == call_name
    assert by_id[f"{language}-member-call"]["resolution_status"] == (
        "resolved_internal"
    )
    assert by_id[f"{language}-member-call"]["metadata"][
        "resolved_target_name"
    ].endswith(member_name)
    assert by_id[imports[0]["relationship_id"]]["resolution_status"] == (
        "resolved_internal"
    )
    assert by_id[imports[0]["relationship_id"]]["metadata"][
        "resolved_bindings"
    ][0][
        "target_name"
    ] == qualified_name


def test_csharp_namespace_import_resolves_qualified_member_call(tmp_path: Path):
    source = (
        "namespace Demo.Services { "
        "public class Api { public void Run() {} } }"
    )
    entities = _entities_from_source("csharp", "src/Api.cs", source)
    resolver = _make_resolver(
        tmp_path,
        {
            "src/Api.cs": source,
            "src/Main.cs": "using Demo.Services;\n",
        },
        entities,
    )
    imported = _relationship(
        "csharp-namespace-import",
        "csharp",
        "src/Main.cs",
        "Demo.Services",
        "using Demo.Services;",
    )
    call = _relationship(
        "csharp-namespace-call",
        "csharp",
        "src/Main.cs",
        "Api.Run",
        "Api.Run()",
        relationship_type="CALLS",
        source_name="main",
    )

    resolved, _ = resolver.resolve_relationships([imported, call])
    by_id = {item["relationship_id"]: item for item in resolved}

    assert by_id["csharp-namespace-import"]["resolution_status"] == (
        "resolved_internal"
    )
    assert by_id["csharp-namespace-import"]["metadata"][
        "resolved_bindings"
    ][0]["resolution_status"] == "resolved_internal"
    assert by_id["csharp-namespace-call"]["resolution_status"] == (
        "resolved_internal"
    )
    assert by_id["csharp-namespace-call"]["metadata"][
        "resolved_target_name"
    ] == "Demo.Services.Api.Run"


@pytest.mark.parametrize(
    ("language", "target", "statement", "qualified_name"),
    [
        (
            "csharp",
            "Demo.Services.Api",
            "using Api = Demo.Services.Api;",
            "Demo.Services.Api",
        ),
        (
            "php",
            "App\\Models\\Api",
            "use App\\Models\\Api as ApiModel;",
            "App\\Models\\Api",
        ),
    ],
)
def test_namespaced_alias_imports_preserve_missing_and_ambiguous_status(
    tmp_path: Path,
    language: str,
    target: str,
    statement: str,
    qualified_name: str,
) -> None:
    extension = "cs" if language == "csharp" else "php"
    source_file = f"src/Main.{extension}"
    missing_resolver = _make_resolver(
        tmp_path / "missing",
        {source_file: statement},
        [],
    )
    missing = _relationship(
        f"{language}-missing",
        language,
        source_file,
        target,
        statement,
    )
    missing_result, _ = missing_resolver.resolve_relationships([missing])
    assert missing_result[0]["resolution_status"] == "unknown"
    assert missing_result[0]["metadata"]["resolution_reason"] == (
        "no_matching_internal_symbol"
    )

    ambiguous_resolver = _make_resolver(
        tmp_path / "ambiguous",
        {
            source_file: statement,
            f"src/One.{extension}": "",
            f"src/Two.{extension}": "",
        },
        [
            _entity(
                "first",
                f"src/One.{extension}",
                "Api",
                qualified_name,
                language,
                entity_type="class",
            ),
            _entity(
                "second",
                f"src/Two.{extension}",
                "Api",
                qualified_name,
                language,
                entity_type="class",
            ),
        ],
    )
    ambiguous = _relationship(
        f"{language}-ambiguous",
        language,
        source_file,
        target,
        statement,
    )
    ambiguous_result, _ = ambiguous_resolver.resolve_relationships(
        [ambiguous]
    )
    binding = ambiguous_result[0]["metadata"]["resolved_bindings"][0]

    assert ambiguous_result[0]["resolution_status"] == "ambiguous"
    assert binding["resolution_status"] == "ambiguous"
    assert binding["target_entity_id"] is None
    assert binding["candidate_entity_ids"] == ["first", "second"]


@pytest.mark.parametrize(
    ("language", "source_file", "target_name", "statement", "expected_status"),
    [
        ("python", "src/main.py", "vendor", "import vendor", "external"),
        (
            "javascript",
            "src/main.js",
            "react",
            'import React from "react";',
            "external",
        ),
        (
            "typescript",
            "src/main.ts",
            "react",
            'import React from "react";',
            "external",
        ),
        (
            "java",
            "src/Main.java",
            "com.vendor.Api",
            "import com.vendor.Api;",
            "external",
        ),
        (
            "rust",
            "src/main.rs",
            "serde::Serialize",
            "use serde::Serialize;",
            "external",
        ),
        (
            "cpp",
            "src/main.cpp",
            "stdio.h",
            "#include <stdio.h>",
            "external",
        ),
        (
            "csharp",
            "src/Main.cs",
            "System",
            "using System;",
            "builtin",
        ),
    ],
)
def test_external_and_builtin_imports_keep_non_internal_status(
    tmp_path: Path,
    language: str,
    source_file: str,
    target_name: str,
    statement: str,
    expected_status: str,
) -> None:
    resolver = _make_resolver(tmp_path, {source_file: statement}, [])
    relationship = _relationship(
        f"{language}-external",
        language,
        source_file,
        target_name,
        statement,
    )

    resolved, _ = resolver.resolve_relationships([relationship])

    assert resolved[0]["resolution_status"] == expected_status
    assert resolved[0].get("target_entity_id") is None


@pytest.mark.parametrize(
    ("language", "source_file", "target_name", "statement", "expected_status", "go_module"),
    [
        (
            "python",
            "src/main.py",
            ".missing",
            "from .missing import Api",
            "unresolved_internal",
            None,
        ),
        (
            "javascript",
            "src/main.js",
            "./missing",
            'import { Api } from "./missing";',
            "unresolved_internal",
            None,
        ),
        (
            "typescript",
            "src/main.ts",
            "./missing",
            'import { Api } from "./missing";',
            "unresolved_internal",
            None,
        ),
        (
            "java",
            "src/Main.java",
            "com.vendor.Missing",
            "import com.vendor.Missing;",
            "external",
            None,
        ),
        (
            "go",
            "cmd/main.go",
            "example.com/project/missing",
            'import "example.com/project/missing"',
            "unresolved_internal",
            "example.com/project",
        ),
        (
            "rust",
            "src/main.rs",
            "crate::missing",
            "use crate::missing::Api;",
            "unresolved_internal",
            None,
        ),
        (
            "c",
            "src/main.c",
            "missing.h",
            '#include "missing.h"',
            "unresolved_internal",
            None,
        ),
        (
            "csharp",
            "src/Main.cs",
            "Demo.Services.Missing",
            "using Missing = Demo.Services.Missing;",
            "unknown",
            None,
        ),
        (
            "php",
            "src/Main.php",
            "App\\Models\\Missing",
            "use App\\Models\\Missing;",
            "unknown",
            None,
        ),
    ],
)
def test_missing_cross_language_import_targets_are_not_fabricated(
    tmp_path: Path,
    language: str,
    source_file: str,
    target_name: str,
    statement: str,
    expected_status: str,
    go_module: str | None,
) -> None:
    resolver = _make_resolver(
        tmp_path,
        {source_file: statement},
        [],
        go_module=go_module,
    )
    relationship = _relationship(
        f"{language}-missing",
        language,
        source_file,
        target_name,
        statement,
    )

    resolved, _ = resolver.resolve_relationships([relationship])

    assert resolved[0]["resolution_status"] == expected_status
    assert resolved[0].get("target_entity_id") is None


def test_unsupported_csharp_static_import_has_explicit_reason(tmp_path: Path):
    source_file = "src/Main.cs"
    resolver = _make_resolver(
        tmp_path,
        {source_file: "using static Demo.Services.Api;"},
        [],
    )
    relationship = _relationship(
        "csharp-static-import",
        "csharp",
        source_file,
        "Demo.Services.Api",
        "using static Demo.Services.Api;",
    )

    resolved, _ = resolver.resolve_relationships([relationship])

    assert resolved[0]["resolution_status"] == "unknown"
    assert resolved[0]["metadata"]["resolution_reason"] == (
        "unsupported_language_syntax"
    )


def test_bash_unknown_call_behavior_is_preserved_with_reason():
    resolver = SymbolResolver(
        repository_id="repo",
        repository_path=None,
        manifest_files={"scripts/main.sh": {}},
        entities=[],
    )
    call = _relationship(
        "bash-call",
        "bash",
        "scripts/main.sh",
        "deploy_tool",
        "deploy_tool",
        relationship_type="CALLS",
    )

    resolved, _ = resolver.resolve_relationships([call])

    assert resolved[0]["resolution_status"] == "unknown"
    assert resolved[0]["metadata"]["resolution_reason"] == (
        "unsupported_language_syntax"
    )
