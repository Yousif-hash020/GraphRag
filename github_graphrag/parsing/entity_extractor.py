
import hashlib
import re
from dataclasses import dataclass, field, replace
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
    parent_scope: str | None = None
    signature: str | None = None
    source_code: str | None = None
    entity_id: str | None = None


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


@dataclass(frozen=True)
class CodeRelationship:
    relationship_type: str
    source: str
    target: str
    file_path: str
    start_line: int
    end_line: int
    resolution_status: str
    evidence: str


@dataclass
class ExtractionResult:
    entities: list[CodeEntity]
    imports: list[ImportReference]
    calls: list[FunctionCall]
    relationships: list[CodeRelationship] = field(default_factory=list)
    profile_name: str = "generic"
    generic_fallback_used: bool = False


# ============================================================
# 2. LANGUAGE RULES
# ============================================================

@dataclass(frozen=True)
class LanguageRules:
    definitions: dict[str, str]
    imports: frozenset[str]
    calls: frozenset[str]
    variables: frozenset[str] = frozenset()
    generic_fallback: bool = False
    profile_name: str = "semantic"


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
    profile_name="python",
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
    profile_name="javascript-typescript",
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
    profile_name="java",
)


GO = LanguageRules(
    definitions={
        "function_declaration": "function",
        "method_declaration": "method",
        "type_spec": "type",
    },
    imports=frozenset({"import_declaration"}),
    calls=frozenset({"call_expression"}),
    profile_name="go",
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
    profile_name="rust",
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
    profile_name="c-cpp",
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
    profile_name="csharp",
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
    profile_name="ruby",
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
    profile_name="php",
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
    profile_name="swift",
)


BASH = LanguageRules(
    definitions={"function_definition": "function"},
    imports=frozenset({"command"}),
    calls=frozenset({"command"}),
    profile_name="bash",
)


GENERIC = LanguageRules(
    definitions={},
    imports=frozenset(),
    calls=frozenset(),
    generic_fallback=True,
    profile_name="generic-ast",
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
    "bash": BASH,
    "html": GENERIC,
    "css": GENERIC,
    "sql": GENERIC,
    "json": GENERIC,
    "yaml": GENERIC,
    "toml": GENERIC,
}


LANGUAGE_ALIASES = {
    "py": "python",
    "js": "javascript",
    "ts": "typescript",
    "c++": "cpp",
    "c#": "csharp",
    "c_sharp": "csharp",
    "c-sharp": "csharp",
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
    "module",
    "namespace",
    "type",
}


VARIABLE_DECLARATION_TYPES = {
    "lexical_declaration",
    "variable_declaration",
}

PYTHON_BUILTINS = frozenset({
    "abs", "all", "any", "ascii", "bin", "bool", "breakpoint",
    "bytearray", "bytes", "callable", "chr", "classmethod", "compile",
    "complex", "delattr", "dict", "dir", "divmod", "enumerate", "eval",
    "filter", "float", "format", "frozenset", "getattr", "globals",
    "hasattr", "hash", "help", "hex", "id", "input", "int", "isinstance",
    "issubclass", "iter", "len", "list", "locals", "map", "max",
    "memoryview", "min", "next", "object", "oct", "open", "ord", "pow",
    "print", "property", "range", "repr", "reversed", "round", "set",
    "setattr", "slice", "sorted", "staticmethod", "str", "sum", "super",
    "tuple", "type", "vars", "zip",
})


def normalize_language(language: str) -> str:
    language = language.lower()

    return LANGUAGE_ALIASES.get(
        language,
        language,
    )


def get_language_profile(language: str) -> LanguageRules:
    """Return configured semantic rules or an explicit generic AST profile."""

    return LANGUAGE_RULES.get(
        normalize_language(language),
        GENERIC,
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


def _ancestors(node):
    current = node.parent
    while current is not None:
        yield current
        current = current.parent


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

    if node.type == "function_definition":
        first_child = next(iter(node.named_children), None)
        if first_child is not None and first_child.type in {
            "word",
            "identifier",
        }:
            return get_node_text(first_child, source)

    if node.type == "type_spec":
        name_node = next(
            (
                child
                for child in node.named_children
                if child.type in {"type_identifier", "identifier"}
            ),
            None,
        )
        if name_node is not None:
            return get_node_text(name_node, source)

    if node.type == "impl_item":
        type_names = [
            child
            for child in node.named_children
            if child.type in {
                "type_identifier",
                "scoped_type_identifier",
                "generic_type",
            }
        ]
        if type_names:
            return get_node_text(type_names[-1], source)

    if node.type in {"class", "method", "singleton_method"}:
        first_child = next(iter(node.named_children), None)
        if first_child is not None and first_child.type in {
            "constant",
            "identifier",
        }:
            return get_node_text(first_child, source)

    if node.type == "command":
        command_name = next(
            (
                child
                for child in node.named_children
                if child.type == "command_name"
            ),
            None,
        )
        if command_name is not None:
            return get_node_text(command_name, source)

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
    if node.type == "method_declaration" and rules.profile_name == "go":
        receiver = next(
            (
                child
                for child in node.named_children
                if child.type == "parameter_list"
            ),
            None,
        )
        if receiver is not None:
            receiver_types = [
                child
                for child in walk_tree(receiver)
                if child.type in {
                    "type_identifier",
                    "pointer_type",
                }
            ]
            if receiver_types:
                scopes.append(
                    get_node_text(receiver_types[-1], source)
                )

    current = node.parent

    while current is not None:

        if current.type in rules.definitions:

            name = get_entity_name(
                current,
                source,
            )

            if name:
                scopes.append(name)

        if current.type == "method_declaration" and rules.profile_name == "go":
            receiver = current.child_by_field_name("receiver")
            if receiver is None:
                receiver = next(
                    (
                        child
                        for child in current.named_children
                        if child.type == "parameter_list"
                    ),
                    None,
                )
            if receiver is not None:
                receiver_types = [
                    child
                    for child in walk_tree(receiver)
                    if child.type in {
                        "type_identifier",
                        "pointer_type",
                    }
                ]
                if receiver_types:
                    scopes.append(
                        get_node_text(receiver_types[-1], source)
                    )

        current = current.parent

    return list(reversed(scopes))


def get_namespace_scope(node, source, rules):
    """Return the active C# or PHP namespace for a syntax node."""

    if rules.profile_name == "csharp":
        scopes = []
        current = node.parent
        while current is not None:
            if current.type in {
                "namespace_declaration",
                "file_scoped_namespace_declaration",
            }:
                name_node = current.child_by_field_name("name")
                if name_node is not None:
                    scopes.append(get_node_text(name_node, source))
            current = current.parent
        return ".".join(reversed(scopes))

    if rules.profile_name != "php":
        return ""

    current = node.parent
    while current is not None:
        if current.type == "namespace_definition":
            name_node = current.child_by_field_name("name")
            return get_node_text(name_node, source) if name_node else ""
        current = current.parent

    root = node
    while root.parent is not None:
        root = root.parent
    active_namespace = ""
    for candidate in root.named_children:
        if (
            candidate.type != "namespace_definition"
            or candidate.start_byte > node.start_byte
            or candidate.child_by_field_name("body") is not None
        ):
            continue
        name_node = candidate.child_by_field_name("name")
        active_namespace = (
            get_node_text(name_node, source) if name_node else ""
        )
    return active_namespace


def get_qualified_parent_scope(node, source, rules):
    scopes = get_scopes(node, source, rules)
    if not scopes:
        return None
    qualified_scopes = ".".join(scopes)
    namespace = get_namespace_scope(node, source, rules)
    if namespace:
        separator = "\\" if rules.profile_name == "php" else "."
        return f"{namespace}{separator}{qualified_scopes}"
    return qualified_scopes


def get_qualified_name(node, name, source, rules):
    scopes = get_scopes(
        node,
        source,
        rules,
    )
    qualified_scopes = ".".join(scopes + [name])
    namespace = get_namespace_scope(node, source, rules)
    if namespace:
        separator = "\\" if rules.profile_name == "php" else "."
        return f"{namespace}{separator}{qualified_scopes}"
    return qualified_scopes


def infer_entity_type(node, rules):
    """Distinguish methods from nested functions."""

    entity_type = rules.definitions[node.type]

    if node.type == "type_spec" and rules.profile_name == "go":
        if any(child.type == "interface_type" for child in node.named_children):
            return "interface"
        if any(child.type == "struct_type" for child in node.named_children):
            return "struct"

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
            "base_list",
            "base_class_clause",
        ),
    )

    if base_node is None:
        heritage = next(
            (
                child
                for child in node.named_children
                if child.type in {
                    "class_heritage",
                    "base_list",
                    "base_clause",
                    "class_interface_clause",
                }
            ),
            None,
        )
        if heritage is None:
            return ()

        if heritage.type == "class_heritage":
            extends = next(
                (
                    child
                    for child in heritage.named_children
                    if child.type == "extends_clause"
                ),
                None,
            )
            if extends is None:
                return ()
            return tuple(
                get_node_text(child, source)
                for child in extends.named_children
            )

        return tuple(
            get_node_text(child, source)
            for child in heritage.named_children
        )

    return tuple(
        get_node_text(child, source)
        for child in base_node.named_children
    )


def get_implementation_types(node, source) -> tuple[str, ...]:
    """Extract explicitly declared implemented-interface names."""

    fields = (
        "implements",
        "super_interfaces",
        "class_interface_clause",
    )
    implementation_node = get_field(node, fields)

    if implementation_node is not None:
        return tuple(
            get_node_text(child, source)
            for child in implementation_node.named_children
        )

    if node.type == "impl_item":
        type_names = [
            child
            for child in node.named_children
            if child.type in {
                "type_identifier",
                "scoped_type_identifier",
                "generic_type",
            }
        ]
        return (
            (get_node_text(type_names[0], source),)
            if len(type_names) > 1
            else ()
        )

    heritage = next(
        (
            child
            for child in node.named_children
            if child.type in {
                "class_heritage",
                "base_list",
                "class_interface_clause",
            }
        ),
        None,
    )

    if heritage is None:
        return ()

    implementations = []
    for candidate in walk_tree(heritage):
        if candidate.type in {
            "implements_clause",
            "class_interface_clause",
            "super_interfaces",
        }:
            implementations.extend(
                get_node_text(child, source)
                for child in candidate.named_children
            )
    return tuple(implementations)


def get_signature(node, source: bytes) -> str:
    body = get_field(node, ("body",))
    end_byte = body.start_byte if body is not None else node.end_byte
    return source[node.start_byte:end_byte].decode(
        "utf-8",
        errors="replace",
    ).strip()


def create_entity_id(
    language: str,
    file_path: str,
    entity_type: str,
    qualified_name: str,
    start_line: int,
) -> str:
    stable_value = (
        f"{language}|{file_path}|{entity_type}|"
        f"{qualified_name}|{start_line}"
    )
    return hashlib.sha256(
        stable_value.encode("utf-8")
    ).hexdigest()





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
    if node.type == "command":
        command_name = next(
            (
                child
                for child in node.named_children
                if child.type == "command_name"
            ),
            None,
        )
        if command_name is not None:
            return get_node_text(command_name, source)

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

        if current.type == "method_declaration" and rules.profile_name == "go":
            name = get_entity_name(current, source)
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
        caller=get_call_caller(node, source, rules),
        file_path=file_path,
        start_line=node.start_point.row + 1,
        end_line=node.end_point.row + 1,
        language=language,
    )


def _entity_source(node, source: bytes) -> str:
    return get_node_text(node, source)


def _extract_variables(
    node,
    source: bytes,
    language: str,
    file_path: str,
    rules: LanguageRules,
) -> list[CodeEntity]:
    if node.type != "variable_declarator":
        return []

    declaration = node.parent
    if declaration is None or declaration.type not in VARIABLE_DECLARATION_TYPES:
        return []
    value_node = node.child_by_field_name("value")
    if value_node is not None and value_node.type in {
        "arrow_function",
        "function_expression",
    }:
        return []

    name_node = node.child_by_field_name("name")
    if name_node is None:
        return []

    name = get_node_text(name_node, source)
    declaration_text = get_node_text(declaration, source).lstrip()
    entity_type = (
        "constant"
        if declaration_text.startswith("const ")
        else "variable"
    )
    parent_scope = get_qualified_parent_scope(
        node,
        source,
        rules,
    )
    qualified_name = ".".join(
        part
        for part in (parent_scope, name)
        if part
    )
    line = node.start_point.row + 1
    return [
        CodeEntity(
            entity_type=entity_type,
            name=name,
            qualified_name=qualified_name,
            file_path=file_path,
            start_line=line,
            end_line=node.end_point.row + 1,
            language=language,
            parent_scope=parent_scope,
            signature=get_signature(node, source),
            source_code=_entity_source(node, source),
            entity_id=create_entity_id(
                language,
                file_path,
                entity_type,
                qualified_name,
                line,
            ),
        )
    ]


def _generic_ast_entities(
    parsed: Any,
    file_path: str,
    language: str,
) -> list[CodeEntity]:
    root = parsed.tree.root_node
    entities = []

    for index, node in enumerate(root.named_children):
        source_code = get_node_text(node, parsed.source_bytes)
        if not source_code.strip():
            continue
        name = f"{node.type}[{index}]"
        start_line = node.start_point.row + 1
        entities.append(
            CodeEntity(
                entity_type="syntax_node",
                name=name,
                qualified_name=name,
                file_path=file_path,
                start_line=start_line,
                end_line=node.end_point.row + 1,
                language=language,
                signature=node.type,
                source_code=source_code,
                entity_id=create_entity_id(
                    language,
                    file_path,
                    "syntax_node",
                    name,
                    start_line,
                ),
            )
        )

    return entities


def _import_target(statement: str, language: str) -> str | None:
    patterns = {
        "python": (
            r"^\s*from\s+([.\w]+)\s+import\b",
            r"^\s*import\s+([\w.]+)",
        ),
        "javascript": (
            r"\bfrom\s+['\"]([^'\"]+)['\"]",
            r"^\s*import\s+['\"]([^'\"]+)['\"]",
        ),
        "typescript": (
            r"\bfrom\s+['\"]([^'\"]+)['\"]",
            r"^\s*import\s+['\"]([^'\"]+)['\"]",
        ),
        "tsx": (
            r"\bfrom\s+['\"]([^'\"]+)['\"]",
            r"^\s*import\s+['\"]([^'\"]+)['\"]",
        ),
        "java": (r"^\s*import\s+(?:static\s+)?([\w.*]+)",),
        "go": (r"^\s*import\s+(?:\w+\s+)?['\"]([^'\"]+)['\"]",),
        "rust": (r"^\s*use\s+([^;]+)",),
        "c": (r"^\s*#include\s*[<\"]([^>\"]+)",),
        "cpp": (r"^\s*#include\s*[<\"]([^>\"]+)",),
        "csharp": (r"^\s*using\s+(?:static\s+)?([\w.]+)",),
        "php": (r"^\s*use\s+([^;]+)",),
        "swift": (r"^\s*import\s+([\w.]+)",),
        "bash": (r"^\s*(?:source|\.)\s+([^\s;]+)",),
    }

    for pattern in patterns.get(language, ()):
        match = re.search(pattern, statement)
        if match:
            return match.group(1).strip()
    return None


def _import_resolution_status(
    target: str,
    statement: str,
    language: str,
) -> str:
    normalized_language = normalize_language(language)
    normalized_target = target.strip().strip("\"'")

    if normalized_language == "python":
        if normalized_target.startswith("."):
            return "unresolved_internal"
    elif normalized_language in {"javascript", "typescript", "tsx"}:
        if normalized_target.startswith((".", "/", "#")):
            return "unresolved_internal"
        if normalized_target.startswith("node:"):
            return "builtin"
        return "external_dependency"
    elif normalized_language in {"c", "cpp"}:
        if re.search(r"#\s*include\s*[\"']", statement):
            return "unresolved_internal"
        if re.search(r"#\s*include\s*<", statement):
            return "external_dependency"
    elif normalized_language == "go":
        if normalized_target.startswith((".", "/", "..")):
            return "unresolved_internal"
        if "." in normalized_target.split("/", 1)[0]:
            return "external_dependency"
    elif normalized_language == "rust":
        if normalized_target.startswith(("crate::", "self::", "super::")):
            return "unresolved_internal"
        if normalized_target.startswith(("std::", "core::", "alloc::")):
            return "builtin"
    elif normalized_language == "java":
        if normalized_target.startswith(("java.", "javax.", "jdk.")):
            return "builtin"
    elif normalized_language == "csharp":
        if normalized_target.startswith("System."):
            return "builtin"
    elif normalized_language == "ruby":
        if "require_relative" in statement or normalized_target.startswith(
            (".", "/", "..")
        ):
            return "unresolved_internal"
    elif normalized_language == "bash":
        return "unresolved_internal"

    return "unknown"


def _relationship(
    relationship_type: str,
    source_name: str,
    target: str,
    file_path: str,
    start_line: int,
    end_line: int,
    status: str,
    evidence: str,
) -> CodeRelationship:
    return CodeRelationship(
        relationship_type=relationship_type,
        source=source_name,
        target=target,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        resolution_status=status,
        evidence=evidence,
    )


def _source_entity_name(
    file_path: str,
    caller: str | None,
) -> str:
    return caller or file_path


def _resolve_local_name(
    name: str,
    entities: list[CodeEntity],
    *,
    include_values: bool = False,
) -> str | None:
    normalized_name = name.rsplit(".", 1)[-1].strip()
    symbol_types = {
        "class",
        "function",
        "method",
        "interface",
        "struct",
        "trait",
        "enum",
    }
    if include_values:
        symbol_types.update({"constant", "variable"})

    matches = [
        entity.qualified_name
        for entity in entities
        if entity.name == normalized_name
        and entity.entity_type in symbol_types
    ]
    return matches[0] if len(matches) == 1 else None


def _same_node(left, right) -> bool:
    return (
        left is not None
        and left.start_byte == right.start_byte
        and left.end_byte == right.end_byte
    )


def _is_declaration_name(node, rules: LanguageRules) -> bool:
    current = node.parent
    while current is not None:
        if current.type in rules.imports:
            return True
        if current.type in rules.definitions and _same_node(
            current.child_by_field_name("name"),
            node,
        ):
            return True
        if current.type in {
            "variable_declarator",
            "parameter",
            "typed_parameter",
            "required_parameter",
            "optional_parameter",
            "formal_parameter",
        } and _same_node(current.child_by_field_name("name"), node):
            return True
        current = current.parent
    return False


def _is_call_target(node, source: bytes, rules: LanguageRules) -> bool:
    current = node.parent
    while current is not None:
        if current.type in rules.calls:
            target = get_call_target(current, source)
            if target and target.rsplit(".", 1)[-1] == get_node_text(
                node,
                source,
            ):
                return True
        current = current.parent
    return False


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

    rules = get_language_profile(language)

    source = parsed.source_bytes

    file_path = (
        parsed.file_path.as_posix()
        if parsed.file_path
        else "<memory>"
    )

    entities = []
    imports = []
    calls = []
    relationships = []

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

            entity_type = infer_entity_type(node, rules)
            parent_scope = get_qualified_parent_scope(
                node,
                source,
                rules,
            )
            entity_start_line = node.start_point.row + 1
            entity_source = _entity_source(node, source)
            entity_bases = get_base_types(node, source)

            entities.append(
                CodeEntity(
                    entity_type=entity_type,

                    name=name,

                    qualified_name=qualified_name,

                    file_path=file_path,

                    start_line=entity_start_line,

                    end_line=node.end_point.row + 1,

                    parameters=get_parameters(
                        node,
                        source,
                    ),

                    return_type=get_return_type(
                        node,
                        source,
                    ),

                    bases=entity_bases,

                    docstring=get_docstring(
                        node,
                        source,
                    ),

                    language=language,
                    parent_scope=parent_scope,
                    signature=get_signature(node, source),
                    source_code=entity_source,
                    entity_id=create_entity_id(
                        language,
                        file_path,
                        entity_type,
                        qualified_name,
                        entity_start_line,
                    ),
                )
            )
            relationships.append(
                _relationship(
                    "DEFINES",
                    file_path,
                    qualified_name,
                    file_path,
                    entity_start_line,
                    node.end_point.row + 1,
                    "resolved",
                    entity_source,
                )
            )
            if parent_scope:
                relationships.append(
                    _relationship(
                        "CONTAINS",
                        parent_scope,
                        qualified_name,
                        file_path,
                        entity_start_line,
                        node.end_point.row + 1,
                        "resolved",
                        entity_source,
                    )
                )

            implementation_types = get_implementation_types(node, source)
            implemented_set = {
                name.rsplit(".", 1)[-1].strip()
                for name in implementation_types
            }
            for base in entity_bases:
                normalized_base = base.strip()
                relation_type = (
                    "IMPLEMENTS"
                    if normalized_base.rsplit(".", 1)[-1] in implemented_set
                    else "INHERITS"
                )
                relationships.append(
                    _relationship(
                        relation_type,
                        qualified_name,
                        normalized_base,
                        file_path,
                        entity_start_line,
                        node.end_point.row + 1,
                        "unresolved",
                        normalized_base,
                    )
                )

            for implementation in implementation_types:
                if implementation not in entity_bases:
                    relationships.append(
                        _relationship(
                            "IMPLEMENTS",
                            qualified_name,
                            implementation,
                            file_path,
                            entity_start_line,
                            node.end_point.row + 1,
                            "unresolved",
                            implementation,
                        )
                    )

        variable_entities = _extract_variables(
            node,
            source,
            language,
            file_path,
            rules,
        )
        entities.extend(variable_entities)
        for variable in variable_entities:
            relationships.append(
                _relationship(
                    "DEFINES",
                    variable.file_path,
                    variable.qualified_name,
                    file_path,
                    variable.start_line,
                    variable.end_line,
                    "resolved",
                    variable.source_code or variable.name,
                )
            )
            if variable.parent_scope:
                relationships.append(
                    _relationship(
                        "CONTAINS",
                        variable.parent_scope,
                        variable.qualified_name,
                        file_path,
                        variable.start_line,
                        variable.end_line,
                        "resolved",
                        variable.source_code or variable.name,
                    )
                )

        # ----------------------------------
        # IMPORT EXTRACTION
        # ----------------------------------

        if node.type in rules.imports:
            import_reference = extract_import(
                node,
                source,
                file_path,
                language,
            )
            import_name = _import_target(
                import_reference.statement,
                language,
            )
            if import_name:
                imports.append(import_reference)
                relationship_status = _import_resolution_status(
                    import_name,
                    import_reference.statement,
                    language,
                )
                relationships.append(
                    _relationship(
                        "IMPORTS",
                        file_path,
                        import_name,
                        file_path,
                        import_reference.start_line,
                        import_reference.end_line,
                        relationship_status,
                        import_reference.statement,
                    )
                )

        if language == "ruby" and node.type == "call":
            ruby_call_target = get_call_target(node, source)
            if ruby_call_target in {"require", "require_relative"}:
                import_reference = extract_import(
                    node,
                    source,
                    file_path,
                    language,
                )
                import_target = next(
                    (
                        get_node_text(grandchild, source).strip("'\"")
                        for child in node.named_children
                        if child.type == "argument_list"
                        for grandchild in child.named_children
                    ),
                    None,
                )
                if import_target:
                    imports.append(import_reference)
                    relationships.append(
                        _relationship(
                            "IMPORTS",
                            file_path,
                            import_target,
                            file_path,
                            import_reference.start_line,
                            import_reference.end_line,
                            _import_resolution_status(
                                import_target,
                                import_reference.statement,
                                language,
                            ),
                            import_reference.statement,
                        )
                    )

        # ----------------------------------
        # FUNCTION CALL EXTRACTION
        # ----------------------------------

        if node.type in rules.calls:
            if (
                language == "bash"
                and node.type == "command"
                and get_call_target(node, source) in {"source", "."}
            ):
                continue
            if (
                language == "ruby"
                and node.type == "call"
                and get_call_target(node, source)
                in {"require", "require_relative"}
            ):
                continue

            call = extract_call(
                node,
                source,
                file_path,
                language,
                rules,
            )

            if call is not None and not (
                language == "bash"
                and call.callee in {"source", "."}
            ):
                calls.append(call)
                target_entity = _resolve_local_name(
                    call.callee,
                    entities,
                )
                is_python_builtin = (
                    language == "python"
                    and call.callee in PYTHON_BUILTINS
                    and "." not in call.callee
                )
                relationships.append(
                    _relationship(
                        "CALLS",
                        _source_entity_name(file_path, call.caller),
                        target_entity or call.callee,
                        file_path,
                        call.start_line,
                        call.end_line,
                        (
                            "resolved"
                            if target_entity
                            else "builtin"
                            if is_python_builtin
                            else "unknown"
                        ),
                        get_node_text(node, source),
                    )
                )

    resolved_relationships = []
    for relationship in relationships:
        if (
            relationship.relationship_type
            not in {"CALLS", "IMPLEMENTS", "INHERITS"}
            or relationship.resolution_status
            not in {"unresolved", "unknown"}
        ):
            resolved_relationships.append(relationship)
            continue

        target_entity = _resolve_local_name(
            relationship.target,
            entities,
        )
        if target_entity is None:
            resolved_relationships.append(relationship)
        else:
            relationship_type = relationship.relationship_type
            source_entity = next(
                (
                    entity
                    for entity in entities
                    if entity.qualified_name == relationship.source
                ),
                None,
            )
            target_entity_data = next(
                (
                    entity
                    for entity in entities
                    if entity.qualified_name == target_entity
                ),
                None,
            )
            if (
                relationship_type == "INHERITS"
                and source_entity is not None
                and source_entity.entity_type == "class"
                and target_entity_data is not None
                and target_entity_data.entity_type in {
                    "interface",
                    "trait",
                }
            ):
                relationship_type = "IMPLEMENTS"
            resolved_relationships.append(
                replace(
                    relationship,
                    relationship_type=relationship_type,
                    target=target_entity,
                    resolution_status="resolved",
                )
            )
    relationships = resolved_relationships

    if not rules.generic_fallback:
        for node in walk_tree(root):
            if node.type not in IDENTIFIER_TYPES:
                continue
            if _is_declaration_name(node, rules) or _is_call_target(
                node,
                source,
                rules,
            ):
                continue
            if any(
                ancestor.type
                in {
                    "base_class_clause",
                    "base_clause",
                    "base_list",
                    "class_heritage",
                    "extends_clause",
                    "implements_clause",
                    "super_interfaces",
                }
                for ancestor in _ancestors(node)
            ):
                continue

            target = _resolve_local_name(
                get_node_text(node, source),
                entities,
                include_values=True,
            )
            if target is None:
                continue

            scope = ".".join(get_scopes(node, source, rules))
            relationships.append(
                _relationship(
                    "REFERENCES",
                    scope or file_path,
                    target,
                    file_path,
                    node.start_point.row + 1,
                    node.end_point.row + 1,
                    "resolved",
                    get_node_text(node, source),
                )
            )

    generic_fallback_used = rules.generic_fallback or not entities
    if rules.generic_fallback:
        entities = _generic_ast_entities(
            parsed,
            file_path,
            language,
        )
        for entity in entities:
            relationships.append(
                _relationship(
                    "DEFINES",
                    file_path,
                    entity.qualified_name,
                    file_path,
                    entity.start_line,
                    entity.end_line,
                    "resolved",
                    entity.source_code or entity.signature or "",
                )
            )

    return ExtractionResult(
        entities=entities,
        imports=imports,
        calls=calls,
        relationships=relationships,
        profile_name=rules.profile_name,
        generic_fallback_used=generic_fallback_used,
    )
