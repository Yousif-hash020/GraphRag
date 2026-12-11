from pathlib import Path

import pytest

from github_graphrag.chunking.ast_chunker import chunk_code_file
from github_graphrag.parsing.entity_extractor import extract_entities
from github_graphrag.parsing.language_registry import detect_language
from github_graphrag.parsing.parser import parse_source

LANGUAGE_FIXTURES = {
    "python": (
        ".py",
        (
            "from module import dependency\n"
            "class Base:\n"
            "    pass\n"
            "class Child(Base):\n"
            "    def run(self):\n"
            "        dependency()\n"
            "def top():\n"
            "    return len([])\n"
        ),
        "Child",
    ),
    "javascript": (
        ".js",
        (
            "import { dependency } from 'module';\n"
            "class Base {}\n"
            "class Child extends Base { run() { dependency(); } }\n"
            "function top() { dependency(); }\n"
            "const answer = 42;\n"
        ),
        "Child",
    ),
    "typescript": (
        ".ts",
        (
            "import { dependency } from 'module';\n"
            "interface Contract { run(): void }\n"
            "class Child implements Contract { run(): void { dependency(); } }\n"
            "function top(): void { dependency(); }\n"
            "const answer: number = 42;\n"
        ),
        "Contract",
    ),
    "tsx": (
        ".tsx",
        (
            "import React from 'react';\n"
            "interface Props { title: string }\n"
            "export const App = (props: Props) => <div>{props.title}</div>;\n"
        ),
        "Props",
    ),
    "java": (
        ".java",
        (
            "import a.Dependency;\n"
            "interface Contract { void run(); }\n"
            "class Child extends Base implements Contract {\n"
            "  void run() { Dependency.call(); }\n"
            "}\n"
        ),
        "Contract",
    ),
    "go": (
        ".go",
        (
            "package main\n"
            "import \"fmt\"\n"
            "type Contract interface { Run() }\n"
            "type Child struct{}\n"
            "func (c Child) Run() { fmt.Println(\"ok\") }\n"
            "func top() { call() }\n"
        ),
        "Contract",
    ),
    "rust": (
        ".rs",
        (
            "use std::fmt;\n"
            "trait Contract { fn run(&self); }\n"
            "struct Child;\n"
            "impl Contract for Child { fn run(&self) { call(); } }\n"
            "fn top() { call(); }\n"
        ),
        "Contract",
    ),
    "c": (
        ".c",
        (
            "#include <stdio.h>\n"
            "struct Child { int value; };\n"
            "int top(int value) { call(); return value; }\n"
        ),
        "Child",
    ),
    "cpp": (
        ".cpp",
        (
            "#include <string>\n"
            "namespace app { class Base {}; class Child : public Base { "
            "void run() { call(); } }; }\n"
        ),
        "Child",
    ),
    "csharp": (
        ".cs",
        (
            "using System;\n"
            "namespace Demo {\n"
            "interface Contract { void Run(); }\n"
            "class Child : Contract { public void Run() { Call(); } }\n"
            "}\n"
        ),
        "Contract",
    ),
    "ruby": (
        ".rb",
        (
            "require 'json'\n"
            "class Child < Base\n"
            "  def run(value)\n"
            "    call(value)\n"
            "  end\n"
            "end\n"
        ),
        "Child",
    ),
    "php": (
        ".php",
        (
            "<?php\n"
            "use A\\Dependency;\n"
            "interface Contract { public function run(); }\n"
            "class Child extends Base implements Contract {\n"
            " public function run() { call(); }\n"
            "}\n"
        ),
        "Contract",
    ),
    "bash": (
        ".sh",
        (
            "source lib.sh\n"
            "run() {\n"
            "  dependency\n"
            "}\n"
        ),
        "run",
    ),
    "html": (
        ".html",
        "<main><section><p>content</p></section></main>\n",
        "element[0]",
    ),
    "css": (
        ".css",
        "@import url('base.css');\n.card { color: red; }\n",
        "import_statement[0]",
    ),
    "sql": (
        ".sql",
        "CREATE TABLE items(id INT);\nSELECT id FROM items;\n",
        "statement[0]",
    ),
    "json": (
        ".json",
        "{\"items\": [{\"name\": \"one\"}]}\n",
        "object[0]",
    ),
    "yaml": (
        ".yaml",
        "items:\n  - name: one\n",
        "document[0]",
    ),
    "toml": (
        ".toml",
        "[service]\nname = \"one\"\n",
        "table[0]",
    ),
}


@pytest.mark.parametrize(
    ("language", "fixture"),
    LANGUAGE_FIXTURES.items(),
)
def test_language_registry_parser_and_central_extractor(
    language: str,
    fixture: tuple[str, str, str],
) -> None:
    extension, source, expected_name = fixture
    detected_language = detect_language(Path(f"fixture{extension}"))

    assert detected_language == language

    parsed = parse_source(source, detected_language)
    extraction = extract_entities(parsed)

    assert not parsed.has_error
    assert extraction.profile_name
    assert extraction.entities
    assert any(entity.name == expected_name for entity in extraction.entities)

    if language in {
        "python",
        "javascript",
        "typescript",
        "tsx",
        "java",
        "go",
        "rust",
        "c",
        "cpp",
        "csharp",
        "ruby",
        "php",
        "bash",
    }:
        assert not extraction.generic_fallback_used
    else:
        assert extraction.generic_fallback_used
        assert all(
            entity.entity_type == "syntax_node"
            for entity in extraction.entities
        )

    chunks = chunk_code_file(
        parsed,
        extraction,
        relative_path=f"fixture{extension}",
        max_chunk_tokens=300,
        overlap_tokens=20,
    )
    assert chunks
    assert all(chunk.start_line >= 1 for chunk in chunks)
    assert all(chunk.end_line >= chunk.start_line for chunk in chunks)

    second_chunks = chunk_code_file(
        parsed,
        extraction,
        relative_path=f"fixture{extension}",
        max_chunk_tokens=300,
        overlap_tokens=20,
    )
    assert [chunk.chunk_id for chunk in chunks] == [
        chunk.chunk_id for chunk in second_chunks
    ]


def test_extractor_preserves_python_counts_and_structured_metadata() -> None:
    source = (
        "class Base:\n"
        "    pass\n"
        "class Child(Base):\n"
        "    def run(self):\n"
        "        return len([])\n"
        "def top():\n"
        "    return 1\n"
    )
    parsed = parse_source(source, "python", Path("sample.py"))
    extraction = extract_entities(parsed)

    assert [entity.entity_type for entity in extraction.entities].count(
        "class"
    ) == 2
    assert [entity.entity_type for entity in extraction.entities].count(
        "method"
    ) == 1
    assert [entity.entity_type for entity in extraction.entities].count(
        "function"
    ) == 1

    method = next(
        entity for entity in extraction.entities if entity.name == "run"
    )
    assert method.parent_scope == "Child"
    assert method.signature == "def run(self):"
    assert method.source_code == "def run(self):\n        return len([])"
    assert method.entity_id
    assert method.start_line == 4
    assert any(
        relationship.relationship_type == "INHERITS"
        and relationship.resolution_status == "resolved"
        and relationship.target == "Base"
        for relationship in extraction.relationships
    )
    assert any(
        relationship.relationship_type == "CALLS"
        and relationship.resolution_status == "builtin"
        and relationship.target == "len"
        for relationship in extraction.relationships
    )


def test_language_relationships_include_imports_calls_and_implements() -> None:
    source = (
        "import { dependency } from 'module';\n"
        "interface Contract { run(): void }\n"
        "class Child implements Contract {\n"
        "  run(): void { dependency(); }\n"
        "}\n"
    )
    extraction = extract_entities(parse_source(source, "typescript"))

    assert any(
        relationship.relationship_type == "IMPORTS"
        and relationship.target == "module"
        and relationship.start_line == 1
        for relationship in extraction.relationships
    )
    assert any(
        relationship.relationship_type == "IMPLEMENTS"
        and relationship.target == "Contract"
        and relationship.resolution_status == "resolved"
        for relationship in extraction.relationships
    )
    assert any(
        relationship.relationship_type == "CALLS"
        and relationship.target == "dependency"
        and relationship.start_line == 4
        for relationship in extraction.relationships
    )


def test_relationships_distinguish_internal_external_builtin_and_unknown() -> None:
    source = (
        "import { dependency } from 'external-package';\n"
        "import { helper } from './local.js';\n"
        "const count = 1;\n"
        "function read() { return count; }\n"
        "function run() { dependency(); missing(); }\n"
    )
    extraction = extract_entities(
        parse_source(source, "javascript", Path("sample.js"))
    )
    relationships = extraction.relationships

    assert any(
        relation.relationship_type == "IMPORTS"
        and relation.target == "external-package"
        and relation.resolution_status == "external_dependency"
        for relation in relationships
    )
    assert any(
        relation.relationship_type == "IMPORTS"
        and relation.target == "./local.js"
        and relation.resolution_status == "unresolved_internal"
        for relation in relationships
    )
    assert any(
        relation.relationship_type == "REFERENCES"
        and relation.source == "read"
        and relation.target == "count"
        and relation.resolution_status == "resolved"
        and relation.start_line == 4
        for relation in relationships
    )
    assert {
        relation.target: relation.resolution_status
        for relation in relationships
        if relation.relationship_type == "CALLS"
    } == {
        "dependency": "unknown",
        "missing": "unknown",
    }

    python_extraction = extract_entities(
        parse_source("def read():\n    return len([])\n", "python")
    )
    assert any(
        relation.relationship_type == "CALLS"
        and relation.target == "len"
        and relation.resolution_status == "builtin"
        for relation in python_extraction.relationships
    )


def test_entity_ids_are_stable_for_identical_input() -> None:
    source = "function calculate() { return 1; }\n"
    first = extract_entities(parse_source(source, "javascript", Path("a.js")))
    second = extract_entities(parse_source(source, "javascript", Path("a.js")))

    assert [entity.entity_id for entity in first.entities] == [
        entity.entity_id for entity in second.entities
    ]


def test_generic_fallback_chunks_large_json_at_ast_boundaries() -> None:
    source = (
        '{"records":['
        + ",".join(
            f'{{"name":"record-{index:03d}","values":[1,2,3]}}'
            for index in range(80)
        )
        + "]}"
    )
    parsed = parse_source(source, "json", Path("records.json"))
    extraction = extract_entities(parsed)

    chunks = chunk_code_file(
        parsed,
        extraction,
        relative_path="records.json",
        max_chunk_tokens=120,
        overlap_tokens=10,
    )

    assert extraction.generic_fallback_used
    assert len(chunks) > 1
    assert all(chunk.entity_type == "syntax_node" for chunk in chunks)
    assert all(chunk.start_line == 1 for chunk in chunks)
    assert all(chunk.entity_id for chunk in chunks)
    assert all(chunk.estimated_tokens <= 120 for chunk in chunks)
