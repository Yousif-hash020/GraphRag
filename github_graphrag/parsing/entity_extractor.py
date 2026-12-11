
from dataclasses import dataclass
from typing import Any


# ============================================================
# 1. DATA MODELS
# ============================================================

@dataclass(frozen=True)
class CodeEntity:
    entity_type: str
    name: str
    qualified_name: str
    file_path: str
    start_line: int
    end_line: int
    parameters: tuple[str, ...] = ()
    return_type: str | None = None
    bases: tuple[str, ...] = ()
    docstring: str | None = None
    language: str = "unknown"


@dataclass(frozen=True)
class ImportReference:
    statement: str
    import_type: str
    imported_items: tuple[str, ...]
    file_path: str
    start_line: int
    end_line: int
    language: str = "unknown"


@dataclass(frozen=True)
class FunctionCall:
    callee: str
    caller: str | None
    file_path: str
    start_line: int
    end_line: int
    language: str = "unknown"


@dataclass
class ExtractionResult:
    entities: list[CodeEntity]
    imports: list[ImportReference]
    calls: list[FunctionCall]


# ============================================================
# 2. LANGUAGE RULES
# ============================================================

@dataclass(frozen=True)
class LanguageRules:
    definitions: dict[str, str]
    imports: frozenset[str]
    calls: frozenset[str]


PYTHON = LanguageRules(
    definitions={
        "class_definition": "class",
        "function_definition": "function",
    },
    imports=frozenset({
        "import_statement",
        "import_from_statement",
    }),
    calls=frozenset({"call"}),
)


JAVASCRIPT_TYPESCRIPT = LanguageRules(
    definitions={
        "class_declaration": "class",
        "abstract_class_declaration": "class",
        "interface_declaration": "interface",
        "function_declaration": "function",
        "generator_function_declaration": "function",
        "function_expression": "function",
        "arrow_function": "function",
        "method_definition": "method",
        "method_signature": "method",
        "abstract_method_signature": "method",
    },
    imports=frozenset({"import_statement"}),
    calls=frozenset({
        "call_expression",
        "new_expression",
    }),
)


JAVA = LanguageRules(
    definitions={
        "class_declaration": "class",
        "interface_declaration": "interface",
        "enum_declaration": "enum",
        "record_declaration": "class",
        "method_declaration": "method",
        "constructor_declaration": "method",
        "annotation_type_declaration": "interface",
    },
    imports=frozenset({"import_declaration"}),
    calls=frozenset({
        "method_invocation",
        "object_creation_expression",
    }),
)


GO = LanguageRules(
    definitions={
        "function_declaration": "function",
        "method_declaration": "method",
        "type_spec": "type",
    },
    imports=frozenset({"import_declaration"}),
    calls=frozenset({"call_expression"}),
)


RUST = LanguageRules(
    definitions={
        "function_item": "function",
        "function_signature_item": "method",
        "struct_item": "struct",
        "enum_item": "enum",
        "trait_item": "trait",
        "impl_item": "impl",
        "mod_item": "module",
    },
    imports=frozenset({"use_declaration"}),
    calls=frozenset({
        "call_expression",
        "macro_invocation",
    }),
)


C_CPP = LanguageRules(
    definitions={
        "function_definition": "function",
        "class_specifier": "class",
        "struct_specifier": "struct",
        "enum_specifier": "enum",
        "namespace_definition": "namespace",
    },
    imports=frozenset({"preproc_include"}),
    calls=frozenset({"call_expression"}),
)


CSHARP = LanguageRules(
    definitions={
        "class_declaration": "class",
        "interface_declaration": "interface",
        "struct_declaration": "struct",
        "record_declaration": "class",
        "enum_declaration": "enum",
        "method_declaration": "method",
        "constructor_declaration": "method",
        "local_function_statement": "function",
    },
    imports=frozenset({"using_directive"}),
    calls=frozenset({
        "invocation_expression",
        "object_creation_expression",
    }),
)


RUBY = LanguageRules(
    definitions={
        "class": "class",
        "module": "module",
        "method": "method",
        "singleton_method": "method",
    },
    imports=frozenset(),
    calls=frozenset({
        "call",
        "command_call",
    }),
)


PHP = LanguageRules(
    definitions={
        "class_declaration": "class",
        "interface_declaration": "interface",
        "trait_declaration": "trait",
        "enum_declaration": "enum",
        "function_definition": "function",
        "method_declaration": "method",
    },
    imports=frozenset({
        "namespace_use_declaration",
    }),
    calls=frozenset({
        "function_call_expression",
        "member_call_expression",
        "scoped_call_expression",
    }),
)


SWIFT = LanguageRules(
    definitions={
        "class_declaration": "class",
        "struct_declaration": "struct",
        "enum_declaration": "enum",
        "protocol_declaration": "interface",
        "function_declaration": "function",
    },
    imports=frozenset({"import_declaration"}),
    calls=frozenset({"call_expression"}),
)


LANGUAGE_RULES = {
    "python": PYTHON,

    "javascript": JAVASCRIPT_TYPESCRIPT,
    "typescript": JAVASCRIPT_TYPESCRIPT,
    "tsx": JAVASCRIPT_TYPESCRIPT,

    "java": JAVA,
    "go": GO,
    "rust": RUST,

    "c": C_CPP,
    "cpp": C_CPP,

    "csharp": CSHARP,

    "ruby": RUBY,
    "php": PHP,
    "swift": SWIFT,
}


LANGUAGE_ALIASES = {
    "py": "python",
    "js": "javascript",
    "ts": "typescript",
    "c++": "cpp",
    "c#": "csharp",
    "c_sharp": "csharp",
}


# ============================================================
# 3. GENERAL TREE-SITTER HELPERS
# ============================================================

IDENTIFIER_TYPES = {
    "identifier",
    "type_identifier",
    "field_identifier",
    "property_identifier",
    "namespace_identifier",
    "qualified_identifier",
    "simple_identifier",
}


CLASS_LIKE_TYPES = {
    "class",
    "interface",
    "struct",
    "trait",
    "impl",
}


def normalize_language(language: str) -> str:
    language = language.lower()

    return LANGUAGE_ALIASES.get(
        language,
        language,
    )


def get_node_text(node, source: bytes) -> str:
    return source[
        node.start_byte:node.end_byte
    ].decode("utf-8", errors="replace")


def walk_tree(node):
    """Iterative traversal of the complete syntax tree."""

    stack = [node]

    while stack:

        current = stack.pop()

        yield current

        stack.extend(reversed(current.children))


def get_field(node, field_names):
    """Find the first available named field."""

    for field_name in field_names:

        result = node.child_by_field_name(field_name)

        if result is not None:
            return result

    return None


# ============================================================
# 4. ENTITY NAME EXTRACTION
# ============================================================

def find_declarator_name(node, source):
    """Find function names in C/C++ declarators."""

    if node.type in IDENTIFIER_TYPES:
        return get_node_text(node, source)

    declarator = node.child_by_field_name(
        "declarator"
    )

    if declarator is not None:
        return find_declarator_name(
            declarator,
            source,
        )

    for child in node.named_children:

        if child.type in {
            "parameter_list",
            "parameters",
            "formal_parameters",
        }:
            continue

        result = find_declarator_name(
            child,
            source,
        )

        if result:
            return result

    return None


def get_entity_name(node, source):
    """Extract names across different grammars."""

    name_node = node.child_by_field_name("name")

    if name_node is not None:
        return get_node_text(name_node, source)

    # Arrow functions and assigned function expressions.
    if node.type in {
        "arrow_function",
        "function_expression",
    }:

        parent = node.parent

        if parent and parent.type == "variable_declarator":

            name_node = parent.child_by_field_name("name")

            if name_node:
                return get_node_text(name_node, source)

    # C/C++ function declarators.
    declarator = node.child_by_field_name(
        "declarator"
    )

    if declarator is not None:
        return find_declarator_name(
            declarator,
            source,
        )

    return None


# ============================================================
# 5. SCOPE AND QUALIFIED NAMES
# ============================================================

def get_scopes(node, source, rules):
    """Find enclosing classes and functions."""

    scopes = []
    current = node.parent

    while current is not None:

        if current.type in rules.definitions:

            name = get_entity_name(
                current,
                source,
            )

            if name:
                scopes.append(name)

        current = current.parent

    return list(reversed(scopes))


def get_qualified_name(node, name, source, rules):

    scopes = get_scopes(
        node,
        source,
        rules,
    )

    return ".".join(scopes + [name])


def infer_entity_type(node, rules):
    """Distinguish methods from nested functions."""

    entity_type = rules.definitions[node.type]

    if entity_type != "function":
        return entity_type

    current = node.parent

    while current is not None:

        parent_type = rules.definitions.get(
            current.type
        )

        if parent_type is not None:

            if parent_type in CLASS_LIKE_TYPES:
                return "method"

            # Nested function inside another function.
            return "function"

        current = current.parent

    return "function"


# ============================================================
# 6. PARAMETERS, RETURN TYPES AND DOCSTRINGS
# ============================================================

def get_parameters(node, source):
    """Extract parameters using common field names."""

    parameters_node = get_field(
        node,
        (
            "parameters",
            "parameter_list",
            "formal_parameters",
        ),
    )

    if parameters_node is None:

        parameter_node = node.child_by_field_name(
            "parameter"
        )

        if parameter_node is None:
            return ()

        return (
            get_node_text(parameter_node, source),
        )

    return tuple(
        get_node_text(child, source)
        for child in parameters_node.named_children
        if child.type != "comment"
    )


def get_return_type(node, source):

    return_node = get_field(
        node,
        (
            "return_type",
            "result",
        ),
    )

    if return_node is None:
        return None

    return get_node_text(
        return_node,
        source,
    )


def get_base_types(node, source):

    base_node = get_field(
        node,
        (
            "superclasses",
            "superclass",
            "interfaces",
            "super_interfaces",
            "base_class",
            "bases",
        ),
    )

    if base_node is None:
        return ()

    return tuple(
        get_node_text(child, source)
        for child in base_node.named_children
    )





def get_docstring(node, source: bytes) -> str | None:

    body = node.child_by_field_name("body")

    if body is None:
        return None

    for first in body.named_children:

        if first.type == "comment":
            continue

        if first.type == "docstring":
            return get_node_text(first, source)

        if first.type == "expression_statement":

            for child in first.named_children:

                if child.type in {
                    "string",
                    "concatenated_string",
                }:
                    return get_node_text(child, source)

        break

    return None


def extract_import(node, source, file_path, language):

    return ImportReference(
        statement=get_node_text(node, source),

        import_type=node.type,

        imported_items=tuple(
            get_node_text(child, source)
            for child in node.named_children
        ),

        file_path=file_path,

        start_line=node.start_point.row + 1,

        end_line=node.end_point.row + 1,

        language=language,
    )


# ============================================================
# 8. FUNCTION CALL EXTRACTION
# ============================================================

def get_call_target(node, source):

    # Java method invocation can have an object and a name.
    object_node = node.child_by_field_name("object")
    name_node = node.child_by_field_name("name")

    if object_node is not None and name_node is not None:

        return (
            get_node_text(object_node, source)
            + "."
            + get_node_text(name_node, source)
        )

    target_node = get_field(
        node,
        (
            "function",
            "method",
            "constructor",
            "name",
            "type",
        ),
    )

    if target_node is not None:
        return get_node_text(target_node, source)

    # Fallback for grammars with different field names.
    if node.named_children:
        return get_node_text(
            node.named_children[0],
            source,
        )

    return None


def get_call_caller(node, source, rules):

    current = node.parent

    while current is not None:

        if current.type in rules.definitions:

            entity_type = rules.definitions[
                current.type
            ]

            if entity_type in {
                "function",
                "method",
            }:

                name = get_entity_name(
                    current,
                    source,
                )

                if name:
                    return get_qualified_name(
                        current,
                        name,
                        source,
                        rules,
                    )

        current = current.parent

    return None


def extract_call(node, source, file_path, language, rules):

    callee = get_call_target(
        node,
        source,
    )

    if not callee:
        return None

    return FunctionCall(
        callee=callee,

        caller=get_call_caller(
            node,
            source,
            rules,
        ),

        file_path=file_path,

        start_line=node.start_point.row + 1,

        end_line=node.end_point.row + 1,

        language=language,
    )


# ============================================================
# 9. UNIVERSAL ENTITY EXTRACTION ENGINE
# ============================================================

def extract_entities(parsed) -> ExtractionResult:
    """
    Universal extraction engine.

    Supports multiple languages through one common
    extraction algorithm and centralized language rules.
    """

    language = normalize_language(
        parsed.language
    )

    rules = LANGUAGE_RULES.get(language)

    if rules is None:

        raise ValueError(
            f"Unsupported language: {parsed.language}. "
            f"Available languages: {', '.join(LANGUAGE_RULES)}"
        )

    source = parsed.source_bytes

    file_path = (
        str(parsed.file_path)
        if parsed.file_path
        else "<memory>"
    )

    entities = []
    imports = []
    calls = []

    root = parsed.tree.root_node

    for node in walk_tree(root):

        # ----------------------------------
        # ENTITY EXTRACTION
        # ----------------------------------

        if node.type in rules.definitions:

            name = get_entity_name(
                node,
                source,
            )

            if not name:
                continue

            entity_type = infer_entity_type(
                node,
                rules,
            )

            qualified_name = get_qualified_name(
                node,
                name,
                source,
                rules,
            )

            entities.append(
                CodeEntity(
                    entity_type=entity_type,

                    name=name,

                    qualified_name=qualified_name,

                    file_path=file_path,

                    start_line=node.start_point.row + 1,

                    end_line=node.end_point.row + 1,

                    parameters=get_parameters(
                        node,
                        source,
                    ),

                    return_type=get_return_type(
                        node,
                        source,
                    ),

                    bases=get_base_types(
                        node,
                        source,
                    ),

                    docstring=get_docstring(
                        node,
                        source,
                    ),

                    language=language,
                )
            )

        # ----------------------------------
        # IMPORT EXTRACTION
        # ----------------------------------

        if node.type in rules.imports:

            imports.append(
                extract_import(
                    node,
                    source,
                    file_path,
                    language,
                )
            )

        # ----------------------------------
        # FUNCTION CALL EXTRACTION
        # ----------------------------------

        if node.type in rules.calls:

            call = extract_call(
                node,
                source,
                file_path,
                language,
                rules,
            )

            if call is not None:
                calls.append(call)

    return ExtractionResult(
        entities=entities,
        imports=imports,
        calls=calls,
    )
