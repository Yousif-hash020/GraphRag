"""High-confidence, language-aware repository symbol resolution."""

from __future__ import annotations

import builtins
import copy
import json
import posixpath
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

_STATUS_MAP = {
    "resolved": "resolved_internal",
    "resolved_internal": "resolved_internal",
    "unresolved": "unknown",
    "unresolved_internal": "unresolved_internal",
    "external_dependency": "external",
    "external": "external",
    "builtin": "builtin",
    "ambiguous": "ambiguous",
    "unknown": "unknown",
}

_IMPORTABLE_LANGUAGES = {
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
    "php",
}


class SymbolResolver:
    """Resolve imports and references only when repository evidence is unique."""

    def __init__(
        self,
        repository_id: str,
        repository_path: str | None,
        manifest_files: dict[str, dict[str, Any]],
        entities: list[dict[str, Any]],
    ) -> None:
        self.repository_id = repository_id
        self.repository_path = repository_path
        self.file_paths = set(manifest_files)
        self.entities = entities
        self.entities_by_id = {
            entity["entity_id"]: entity
            for entity in entities
        }
        self.entities_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.entities_by_qualified_name: dict[
            tuple[str, str], list[dict[str, Any]]
        ] = defaultdict(list)
        for entity in entities:
            self.entities_by_file[entity["file_path"]].append(entity)
            self.entities_by_qualified_name[
                self._qualified_name_key(
                    entity.get("language", "unknown"),
                    entity.get("qualified_name", ""),
                )
            ].append(entity)
        self.go_module = self._read_go_module()
        self.python_import_roots = self._python_import_roots()
        self.c_include_roots = self._c_include_roots()
        self.bindings_by_file: dict[
            tuple[str, str], list[dict[str, Any]]
        ] = defaultdict(list)
        self.namespace_imports_by_file: dict[
            str, list[dict[str, str]]
        ] = defaultdict(list)
        self.python_stdlib = getattr(sys, "stdlib_module_names", frozenset())
        self.python_builtin_modules = frozenset(sys.builtin_module_names)
        self.python_builtin_types = frozenset(
            name
            for name, value in vars(builtins).items()
            if isinstance(value, type)
        )

    @staticmethod
    def _qualified_name_key(language: str, name: str) -> tuple[str, str]:
        normalized = name.lstrip("\\")
        if language == "php":
            normalized = normalized.casefold()
        return language, normalized

    @staticmethod
    def _binding_alias_key(language: str, alias: str) -> str:
        return alias.casefold() if language == "php" else alias

    def _python_import_roots(self) -> tuple[str, ...]:
        roots = {""}
        if any(path.startswith("src/") for path in self.file_paths):
            roots.add("src")

        if self.repository_path:
            root = Path(self.repository_path)
            pyproject = root / "pyproject.toml"
            setup_cfg = root / "setup.cfg"
            try:
                project_config = pyproject.read_text(encoding="utf-8")
            except OSError:
                project_config = ""
            try:
                setup_config = setup_cfg.read_text(encoding="utf-8")
            except OSError:
                setup_config = ""

            configured_roots = re.findall(
                r"""(?m)^\s*(?:where|from)\s*=\s*["']([^"']+)["']""",
                project_config + "\n" + setup_config,
            )
            configured_roots.extend(
                re.findall(
                    r"""(?m)^\s*package_dir\s*=\s*=\s*([^\s#]+)""",
                    setup_config,
                )
            )
            for configured_root in configured_roots:
                normalized = posixpath.normpath(
                    configured_root.replace("\\", "/").strip("'\"")
                )
                if (
                    normalized not in {".", ".."}
                    and not normalized.startswith("../")
                    and any(
                        path.startswith(f"{normalized}/")
                        for path in self.file_paths
                    )
                ):
                    roots.add(normalized)
        return tuple(sorted(roots))

    def _c_include_roots(self) -> tuple[str, ...]:
        roots = {"", "include", "src/include"}
        if not self.repository_path:
            return tuple(sorted(roots))

        compile_commands = Path(self.repository_path) / "compile_commands.json"
        try:
            commands = json.loads(compile_commands.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return tuple(sorted(roots))
        if not isinstance(commands, list):
            return tuple(sorted(roots))

        repository_root = Path(self.repository_path).resolve()
        for entry in commands:
            if not isinstance(entry, dict):
                continue
            directory = Path(entry.get("directory") or repository_root)
            arguments = entry.get("arguments")
            if isinstance(arguments, list):
                command = " ".join(str(argument) for argument in arguments)
            else:
                command = entry.get("command", "")
            include_values = re.findall(
                r"""(?:^|\s)(?:-I|/I)\s*"?([^\s"]+)""",
                command,
            )
            for include_value in include_values:
                include_path = Path(include_value)
                if not include_path.is_absolute():
                    include_path = directory / include_path
                try:
                    relative = include_path.resolve().relative_to(
                        repository_root
                    ).as_posix()
                except (OSError, ValueError):
                    continue
                if relative != ".":
                    roots.add(relative)
        return tuple(sorted(roots))

    def _read_go_module(self) -> str | None:
        if not self.repository_path:
            return None
        go_mod = Path(self.repository_path) / "go.mod"
        try:
            text = go_mod.read_text(encoding="utf-8")
        except OSError:
            return None
        match = re.search(r"(?m)^\s*module\s+(\S+)", text)
        return match.group(1) if match else None

    @staticmethod
    def _normalize_status(status: str) -> str:
        return _STATUS_MAP.get(status, "unknown")

    @staticmethod
    def _set_resolution_reason(
        relationship: dict[str, Any],
        reason: str | None,
    ) -> None:
        metadata = relationship.setdefault("metadata", {})
        if reason:
            metadata["resolution_reason"] = reason
        else:
            metadata.pop("resolution_reason", None)

    def _classify_unresolved_import(
        self,
        module: str,
        language: str,
        statement: str,
    ) -> str:
        if language == "python":
            if module.startswith("."):
                return "unresolved_internal"
            root_module = module.split(".", 1)[0]
            return (
                "builtin"
                if root_module in self.python_stdlib
                else "external"
            )
        if language in {"javascript", "typescript", "tsx"}:
            if module.startswith("#"):
                return "unresolved_internal"
            return (
                "unresolved_internal"
                if module.startswith((".", "/"))
                else "external"
            )
        if language == "java":
            return (
                "builtin"
                if module.startswith(("java.", "javax.", "jdk."))
                else "external"
            )
        if language == "go":
            if self.go_module and module.startswith(
                f"{self.go_module}/"
            ):
                return "unresolved_internal"
            if self.go_module == module:
                return "unresolved_internal"
            first_segment = module.split("/", 1)[0]
            return "external" if "." in first_segment else "unknown"
        if language == "rust":
            root = module.split("::", 1)[0]
            if root in {"std", "core", "alloc"}:
                return "builtin"
            if root in {"crate", "self", "super"}:
                return "unresolved_internal"
            return "external"
        if language in {"c", "cpp"}:
            if re.search(r'(?m)^\s*#\s*include\s*<[^>]+>', statement):
                return "external"
            if re.search(r'(?m)^\s*#\s*include\s*"[^"]+"', statement):
                return "unresolved_internal"
        if language == "csharp" and module.startswith("System"):
            return "builtin"
        return "unknown"

    @staticmethod
    def _split_python_import(statement: str) -> tuple[str | None, list[tuple[str, str]]]:
        from_match = re.search(
            r"^\s*from\s+([.\w]+)\s+import\s+(.+?)\s*$",
            statement,
            flags=re.DOTALL,
        )
        if from_match:
            module = from_match.group(1)
            imported_text = from_match.group(2).strip().strip("()")
            bindings = []
            for item in imported_text.split(","):
                item = item.strip()
                if not item or item == "*":
                    continue
                parts = re.split(r"\s+as\s+", item, maxsplit=1)
                imported_name = parts[0].strip()
                alias = parts[-1].strip()
                bindings.append((alias, imported_name))
            return module, bindings

        import_match = re.search(
            r"^\s*import\s+(.+?)\s*$",
            statement,
            flags=re.DOTALL,
        )
        if not import_match:
            return None, []
        bindings = []
        for item in import_match.group(1).split(","):
            parts = re.split(r"\s+as\s+", item.strip(), maxsplit=1)
            module_name = parts[0].strip()
            alias = (
                parts[-1].strip()
                if len(parts) > 1
                else module_name.split(".")[0]
            )
            bindings.append((alias, None))
        return (
            import_match.group(1).strip()
            if len(bindings) == 1
            else None,
            bindings,
        )

    @staticmethod
    def _split_js_import(
        statement: str,
    ) -> tuple[str | None, list[tuple[str, str | None]]]:
        module_match = re.search(r"\bfrom\s+['\"]([^'\"]+)['\"]", statement)
        if not module_match:
            side_effect = re.search(
                r"^\s*import\s+['\"]([^'\"]+)['\"]",
                statement,
            )
            return (
                side_effect.group(1) if side_effect else None,
                [],
            )
        prefix = statement[:module_match.start()].strip()
        prefix = re.sub(r"^\s*import\s+", "", prefix).strip()
        module = module_match.group(1)
        bindings: list[tuple[str, str | None]] = []

        namespace = re.search(r"\*\s+as\s+([\w$]+)", prefix)
        if namespace:
            bindings.append((namespace.group(1), None))

        named = re.search(r"\{([^}]+)\}", prefix)
        if named:
            for item in named.group(1).split(","):
                item = item.strip()
                if not item:
                    continue
                parts = re.split(r"\s+as\s+", item, maxsplit=1)
                bindings.append((parts[-1].strip(), parts[0].strip()))

        default_prefix = prefix.split("{", 1)[0].split("*", 1)[0].strip()
        if default_prefix:
            default_name = default_prefix.rstrip(",").strip()
            if default_name:
                bindings.append((default_name, "default"))
        return module, bindings

    @staticmethod
    def _parse_import_details(
        relationship: dict[str, Any],
    ) -> tuple[str | None, list[tuple[str, str | None]], str, bool]:
        metadata = relationship.get("metadata") or {}
        statement = metadata.get("import_statement") or relationship.get(
            "evidence", ""
        )
        language = relationship.get("language")
        if language == "python":
            module, bindings = SymbolResolver._split_python_import(statement)
            return module, bindings, "module", module is not None
        if language in {"javascript", "typescript", "tsx"}:
            module, bindings = SymbolResolver._split_js_import(statement)
            return module, bindings, "module", module is not None
        if language == "java":
            target = relationship.get("target_name", "")
            simple = target.rsplit(".", 1)[-1]
            return (
                target,
                [(simple, simple)] if simple != "*" else [],
                "module",
                bool(target),
            )
        if language == "csharp":
            alias = re.search(
                r"^\s*(?:global\s+)?using\s+"
                r"(?P<alias>[\w@]+)\s*=\s*(?P<target>[\w.]+)\s*;",
                statement,
            )
            if alias:
                target = alias.group("target")
                return (
                    target,
                    [(alias.group("alias").lstrip("@"), target)],
                    "alias",
                    True,
                )
            namespace = re.search(
                r"^\s*(?:global\s+)?using\s+"
                r"(?P<static>static\s+)?(?P<target>[\w.]+)\s*;",
                statement,
            )
            if namespace:
                if namespace.group("static"):
                    return (
                        namespace.group("target"),
                        [],
                        "unsupported",
                        False,
                    )
                return (
                    namespace.group("target"),
                    [("*", namespace.group("target"))],
                    "namespace",
                    True,
                )
            return relationship.get("target_name"), [], "unsupported", False
        if language == "go":
            import_match = re.search(
                r"\bimport\s+(?:(\w+)\s+)?['\"]([^'\"]+)['\"]",
                statement,
            )
            if import_match:
                target = import_match.group(2)
                alias = import_match.group(1) or target.rstrip("/").rsplit("/", 1)[-1]
                return target, [(alias, None)], "module", True
        if language == "rust":
            use_match = re.search(
                r"^\s*use\s+([^;]+)",
                statement,
            )
            if use_match:
                path = use_match.group(1).strip()
                alias_match = re.search(r"\s+as\s+(\w+)$", path)
                if alias_match:
                    imported = path[:alias_match.start()].strip()
                    alias = alias_match.group(1)
                else:
                    imported = path
                    alias = imported.rsplit("::", 1)[-1]
                module = (
                    imported.rsplit("::", 1)[0]
                    if "::" in imported
                    else imported
                )
                return (
                    module,
                    [(alias, imported.rsplit("::", 1)[-1])],
                    "module",
                    True,
                )
        if language in {"c", "cpp"}:
            include = re.search(
                r"""(?m)^\s*#\s*include\s*([<"])([^>"]+)[>"]""",
                statement,
            )
            target = (
                include.group(2)
                if include
                else relationship.get("target_name", "")
            )
            return target, [], "header", include is not None
        if language == "php":
            imported = re.search(
                r"""^\s*use\s+(?P<target>\\?[A-Za-z_][\w\\]*)"""
                r"""(?:\s+as\s+(?P<alias>[A-Za-z_]\w*))?\s*;""",
                statement,
            )
            if imported:
                target = imported.group("target").lstrip("\\")
                alias = imported.group("alias") or target.rsplit("\\", 1)[-1]
                return target, [(alias, target)], "alias", True
            return relationship.get("target_name"), [], "unsupported", False
        return relationship.get("target_name"), [], "module", False

    @staticmethod
    def _parse_import_bindings(
        relationship: dict[str, Any],
    ) -> tuple[str | None, list[tuple[str, str | None]]]:
        module, bindings, _, _ = SymbolResolver._parse_import_details(
            relationship
        )
        return module, bindings

    def _python_relative_candidates(
        self,
        source_file: str,
        module: str,
    ) -> list[str]:
        level = len(module) - len(module.lstrip("."))
        module_path = module[level:].replace(".", "/")
        base = PurePosixPath(source_file).parent
        for _ in range(max(0, level - 1)):
            base = base.parent
        stem = (base / module_path).as_posix() if module_path else base.as_posix()
        candidates = [
            f"{stem}.py",
            f"{stem}/__init__.py",
        ]
        return [path for path in candidates if path in self.file_paths]

    def _suffix_candidates(self, suffixes: tuple[str, ...]) -> list[str]:
        candidates = []
        for file_path in sorted(self.file_paths):
            if any(file_path == suffix or file_path.endswith(f"/{suffix}") for suffix in suffixes):
                candidates.append(file_path)
        return candidates

    def _resolve_module_files(
        self,
        source_file: str,
        module: str | None,
        language: str,
        statement: str = "",
    ) -> list[str]:
        if not module:
            return []
        module = module.strip().strip("\"'")

        if language == "python":
            if module.startswith("."):
                return self._python_relative_candidates(source_file, module)
            module_path = module.replace(".", "/")
            return sorted({
                f"{root}/{suffix}".lstrip("/")
                for root in self.python_import_roots
                for suffix in (
                    f"{module_path}.py",
                    f"{module_path}/__init__.py",
                )
                if f"{root}/{suffix}".lstrip("/") in self.file_paths
            })

        if language in {"javascript", "typescript", "tsx"}:
            if not module.startswith((".", "/")):
                return []
            base = (PurePosixPath(source_file).parent / module).as_posix()
            suffixes = (
                "",
                ".js",
                ".jsx",
                ".ts",
                ".tsx",
                ".mjs",
                ".cjs",
                "/index.js",
                "/index.jsx",
                "/index.ts",
                "/index.tsx",
            )
            return [
                f"{base}{suffix}"
                for suffix in suffixes
                if f"{base}{suffix}" in self.file_paths
            ]

        if language == "java":
            module_path = module.removesuffix(".*").replace(".", "/")
            return self._suffix_candidates((f"{module_path}.java",))

        if language == "go":
            if self.go_module and module.startswith(
                f"{self.go_module}/"
            ):
                package = module[len(self.go_module):].lstrip("/")
            elif self.go_module == module:
                package = ""
            else:
                return []
            prefix = f"{package}/" if package else ""
            return [
                path
                for path in sorted(self.file_paths)
                if path.endswith(".go")
                and path.startswith(prefix)
            ]

        if language == "rust":
            if module.startswith("crate::"):
                module_path = module.removeprefix("crate::").replace("::", "/")
                prefix = "src"
            elif module.startswith("self::"):
                module_path = module.removeprefix("self::").replace("::", "/")
                prefix = PurePosixPath(source_file).parent.as_posix()
            elif module.startswith("super::"):
                module_path = module.removeprefix("super::").replace("::", "/")
                prefix = PurePosixPath(source_file).parent.parent.as_posix()
            else:
                return []
            path_parts = module_path.split("/") if module_path else []
            while True:
                stem = "/".join([prefix, *path_parts]).strip("/")
                candidates = [
                    path
                    for path in (f"{stem}.rs", f"{stem}/mod.rs")
                    if path in self.file_paths
                ]
                if candidates or not path_parts:
                    return candidates
                path_parts.pop()

        if language in {"c", "cpp"}:
            include = re.search(
                r"""(?m)^\s*#\s*include\s*([<"])([^>"]+)[>"]""",
                statement,
            )
            if not include or include.group(1) != '"':
                return []
            include_path = include.group(2).replace("\\", "/")
            if include_path.startswith("/"):
                return []
            candidates = set()
            source_directory = PurePosixPath(source_file).parent.as_posix()
            search_paths = [
                posixpath.join(source_directory, include_path),
                include_path,
                *(
                    posixpath.join(root, include_path)
                    for root in self.c_include_roots
                ),
            ]
            for candidate in search_paths:
                normalized = posixpath.normpath(candidate)
                if (
                    normalized not in {".", ".."}
                    and not normalized.startswith("../")
                    and normalized in self.file_paths
                ):
                    candidates.add(normalized)
            return sorted(candidates)

        return []

    def _resolve_binding_entities(
        self,
        candidate_files: list[str],
        imported_name: str | None,
    ) -> list[dict[str, Any]]:
        candidates = [
            entity
            for file_path in candidate_files
            for entity in self.entities_by_file.get(file_path, ())
        ]
        if imported_name is None:
            return candidates
        exact = [
            entity
            for entity in candidates
            if entity["qualified_name"] == imported_name
        ]
        if exact:
            return exact
        simple = imported_name.rsplit(".", 1)[-1].rsplit("::", 1)[-1]
        return [
            entity
            for entity in candidates
            if entity["name"] == simple
        ]

    def _entities_with_qualified_name(
        self,
        language: str,
        qualified_name: str,
    ) -> list[dict[str, Any]]:
        return list(
            self.entities_by_qualified_name.get(
                self._qualified_name_key(language, qualified_name),
                (),
            )
        )

    def _entities_in_namespace(
        self,
        language: str,
        namespace: str,
    ) -> list[dict[str, Any]]:
        separator = "\\" if language == "php" else "."
        prefix = namespace.rstrip("\\.") + separator
        prefix_key = self._qualified_name_key(language, prefix)[1]
        return [
            entity
            for entity in self.entities
            if self._qualified_name_key(
                language,
                entity.get("qualified_name", ""),
            )[1].startswith(prefix_key)
            and entity.get("entity_type")
            in {"class", "interface", "struct", "enum", "trait"}
        ]

    @staticmethod
    def _is_builtin_module(module: str, language: str) -> bool:
        return (
            language == "csharp"
            and (module == "System" or module.startswith("System."))
        )

    def _class_members(
        self,
        class_entity: dict[str, Any],
        member_name: str,
    ) -> list[dict[str, Any]]:
        language = class_entity.get("language", "unknown")
        expected = self._binding_alias_key(language, member_name)
        class_name = self._qualified_name_key(
            language,
            class_entity.get("qualified_name", ""),
        )[1]
        return [
            entity
            for entity in self.entities
            if entity.get("language") == language
            and self._qualified_name_key(
                language,
                entity.get("parent_scope") or "",
            )[1] == class_name
            and self._binding_alias_key(
                language,
                entity.get("name", ""),
            ) == expected
        ]

    def _resolve_import_relationship(
        self,
        relationship: dict[str, Any],
    ) -> dict[str, Any]:
        result = copy.deepcopy(relationship)
        metadata = result.setdefault("metadata", {})
        metadata.setdefault(
            "extraction_resolution_status",
            result.get("resolution_status", "unknown"),
        )
        metadata.setdefault(
            "extraction_target_entity_id",
            result.get("target_entity_id"),
        )
        metadata.setdefault(
            "extraction_target_file",
            result.get("target_file"),
        )
        metadata.setdefault(
            "extraction_target_line",
            result.get("target_line"),
        )
        status = self._normalize_status(
            metadata.get(
                "extraction_resolution_status",
                result.get("resolution_status", "unknown"),
            )
        )
        result["resolution_status"] = status
        result["target_entity_id"] = metadata.get(
            "extraction_target_entity_id"
        )
        result["target_file"] = metadata.get("extraction_target_file")
        result["target_line"] = metadata.get("extraction_target_line")
        result.pop("target_files", None)
        for key in (
            "candidate_files",
            "candidate_entity_ids",
            "resolved_bindings",
            "resolved_files",
            "namespace_import",
        ):
            metadata.pop(key, None)
        self._set_resolution_reason(result, None)
        module, bindings, import_kind, parse_succeeded = (
            self._parse_import_details(result)
        )
        language = result.get("language", "unknown")
        source_file = result["source_file"]
        statement = metadata.get("import_statement") or result.get(
            "evidence", ""
        )
        candidate_files: list[str] = []
        binding_matches: dict[str, list[dict[str, Any]]] = {}
        namespace_import = False

        if language == "python" and module and not module.startswith("."):
            root_module = module.split(".", 1)[0]
            if root_module in self.python_builtin_modules:
                status = "builtin"
                reason = "standard_library"
                result["target_entity_id"] = None
                result["target_file"] = None
                result["target_line"] = None
            else:
                candidate_files = self._resolve_module_files(
                    source_file,
                    module,
                    language,
                    statement,
                )
                if candidate_files:
                    status = (
                        "resolved_internal"
                        if len(candidate_files) == 1
                        else "ambiguous"
                    )
                    if len(candidate_files) == 1:
                        result["target_file"] = candidate_files[0]
                    else:
                        metadata["candidate_files"] = candidate_files
                    reason = (
                        "ambiguous_module_candidates"
                        if len(candidate_files) > 1
                        else None
                    )
                elif root_module in self.python_stdlib:
                    status = "builtin"
                    reason = "standard_library"
                else:
                    status = self._classify_unresolved_import(
                        module,
                        language,
                        statement,
                    )
                    reason = (
                        "external_dependency"
                        if status == "external"
                        else "no_matching_internal_symbol"
                    )
                if not candidate_files:
                    result["target_entity_id"] = None
                    result["target_file"] = None
                    result["target_line"] = None
        elif (
            language in {"csharp", "php"}
            and import_kind == "alias"
            and module
        ):
            matches = self._entities_with_qualified_name(language, module)
            candidate_files = sorted({
                entity["file_path"] for entity in matches
            })
            binding_matches = {
                alias: matches for alias, _ in bindings
            }
            if len(matches) == 1:
                entity = matches[0]
                result["target_entity_id"] = entity["entity_id"]
                result["target_file"] = entity["file_path"]
                result["target_line"] = entity.get("start_line")
                status = "resolved_internal"
                reason = None
            elif len(matches) > 1:
                result["candidate_entity_ids"] = sorted(
                    entity["entity_id"] for entity in matches
                )
                status = "ambiguous"
                reason = "ambiguous_symbol_candidates"
            elif self._is_builtin_module(module, language):
                status = "builtin"
                reason = "standard_library"
            else:
                status = "unknown"
                reason = "no_matching_internal_symbol"
        elif (
            language == "csharp"
            and import_kind == "namespace"
            and module
        ):
            namespace_import = True
            namespace_entities = self._entities_in_namespace(
                language,
                module,
            )
            candidate_files = sorted({
                entity["file_path"] for entity in namespace_entities
            })
            if namespace_entities:
                result["target_files"] = candidate_files
                status = "resolved_internal"
                reason = None
            elif self._is_builtin_module(module, language):
                status = "builtin"
                reason = "standard_library"
            else:
                status = "unknown"
                reason = "no_matching_internal_symbol"
        else:
            candidate_files = self._resolve_module_files(
                source_file,
                module,
                language,
                statement,
            )
            status = self._normalize_status(
                metadata.get(
                    "extraction_resolution_status",
                    result.get("resolution_status", "unknown"),
                )
            )
            reason = None

        if language == "python" and module and module.startswith("."):
            for _, imported_name in bindings:
                if not imported_name or self._resolve_binding_entities(
                    candidate_files,
                    imported_name,
                ):
                    continue
                submodule_files = self._python_relative_candidates(
                    source_file,
                    f"{module}{imported_name}",
                )
                if submodule_files:
                    candidate_files = submodule_files
                    break

        if not (
            language == "python"
            and module
            and not module.startswith(".")
        ) and not (
            language in {"csharp", "php"}
            and import_kind == "alias"
        ) and not (
            language == "csharp"
            and import_kind == "namespace"
        ):
            if len(candidate_files) == 1:
                result["target_file"] = candidate_files[0]
                status = "resolved_internal"
                reason = None
            elif len(candidate_files) > 1 and language == "go":
                result["target_files"] = candidate_files
                status = "resolved_internal"
                reason = None
            elif len(candidate_files) > 1:
                status = "ambiguous"
                reason = "ambiguous_module_candidates"
                metadata["candidate_files"] = candidate_files
            elif status == "unknown" and module:
                status = self._classify_unresolved_import(
                    module,
                    language,
                    statement,
                )
                reason = (
                    "standard_library"
                    if status == "builtin" and language == "python"
                    else "external_dependency"
                    if status == "external"
                    else "no_matching_internal_symbol"
                )
            elif status == "unresolved_internal":
                reason = "no_matching_internal_symbol"

        if not parse_succeeded:
            reason = "unsupported_language_syntax"

        if namespace_import:
            metadata["namespace_import"] = True

        result["resolution_status"] = status
        self._set_resolution_reason(result, reason)
        if status == "ambiguous" and result.get("candidate_entity_ids"):
            metadata["candidate_entity_ids"] = result["candidate_entity_ids"]

        binding_records = []
        for alias, imported_name in bindings:
            binding_status = status
            matching_entities = binding_matches.get(alias)
            if matching_entities is None:
                matching_entities = (
                    self._resolve_binding_entities(
                        candidate_files,
                        imported_name,
                    )
                    if imported_name is not None
                    else []
                )
            entity_id = None
            entity_file = None
            entity_name = None
            candidates = []
            binding_reason = reason

            if status == "ambiguous":
                candidates = sorted({
                    entity["entity_id"] for entity in matching_entities
                })
                binding_status = "ambiguous"
                binding_reason = (
                    reason
                    or "ambiguous_module_candidates"
                )
            elif len(matching_entities) == 1:
                entity = matching_entities[0]
                entity_id = entity["entity_id"]
                entity_file = entity["file_path"]
                entity_name = entity["qualified_name"]
                binding_status = "resolved_internal"
                binding_reason = None
            elif len(matching_entities) > 1:
                candidates = sorted(
                    entity["entity_id"] for entity in matching_entities
                )
                binding_status = "ambiguous"
                binding_reason = "ambiguous_symbol_candidates"
            elif namespace_import:
                binding_status = "resolved_internal"
                binding_reason = None
            elif candidate_files and imported_name is not None:
                binding_status = "unresolved_internal"
                binding_reason = "no_matching_internal_symbol"
            elif candidate_files:
                binding_status = "resolved_internal"
                binding_reason = None

            binding = {
                "alias": alias,
                "imported_name": imported_name,
                "target_entity_id": entity_id,
                "target_file": entity_file,
                "target_name": entity_name,
                "resolution_status": binding_status,
                "resolution_reason": binding_reason,
                "candidate_entity_ids": candidates,
                "module_target": module,
                "module_files": candidate_files,
            }
            binding_records.append(binding)
            binding_key = (
                source_file,
                self._binding_alias_key(language, alias),
            )
            self.bindings_by_file[binding_key].append(binding)

        if namespace_import and module:
            self.namespace_imports_by_file[source_file].append({
                "language": language,
                "namespace": module,
            })

        if binding_records:
            metadata["resolved_bindings"] = binding_records
        if module:
            metadata["module_specifier"] = module
        if candidate_files:
            metadata["resolved_files"] = candidate_files
        return result

    def _resolve_reference(
        self,
        relationship: dict[str, Any],
    ) -> dict[str, Any]:
        result = copy.deepcopy(relationship)
        metadata = result.setdefault("metadata", {})
        metadata.setdefault(
            "extraction_resolution_status",
            result.get("resolution_status", "unknown"),
        )
        metadata.setdefault(
            "extraction_target_entity_id",
            result.get("target_entity_id"),
        )
        metadata.setdefault(
            "extraction_target_file",
            result.get("target_file"),
        )
        metadata.setdefault(
            "extraction_target_line",
            result.get("target_line"),
        )
        result["resolution_status"] = self._normalize_status(
            metadata.get(
                "extraction_resolution_status",
                result.get("resolution_status", "unknown"),
            )
        )
        result["target_entity_id"] = metadata.get(
            "extraction_target_entity_id",
            result.get("target_entity_id"),
        )
        result["target_file"] = metadata.get(
            "extraction_target_file",
            result.get("target_file"),
        )
        result["target_line"] = metadata.get(
            "extraction_target_line",
            result.get("target_line"),
        )
        for key in (
            "candidate_entity_ids",
            "external_dependency",
            "resolved_target_name",
        ):
            metadata.pop(key, None)
        self._set_resolution_reason(result, None)
        existing_target_id = result.get("target_entity_id")
        source_entity_id = result.get("source_entity_id")
        self_reference_guard = False
        if existing_target_id and existing_target_id == source_entity_id:
            target_name = result.get("target_name") or ""
            evidence = result.get("evidence") or ""
            call_match = re.match(
                r"^\s*(?:(?:return|yield)\s+)?"
                r"(?P<receiver>(?:[A-Za-z_$][\w$]*\.)*)"
                r"(?P<callee>[A-Za-z_$][\w$]*)\s*\(",
                evidence,
            )
            receiver = call_match.group("receiver") if call_match else ""
            callee_name = call_match.group("callee") if call_match else ""
            import_alias = (
                receiver.rstrip(".").split(".", 1)[0]
                if receiver
                else callee_name
            )
            imported_binding = (
                bool(import_alias)
                and import_alias not in {"self", "cls", "super"}
                and bool(
                    self.bindings_by_file.get(
                        (
                            result["source_file"],
                            self._binding_alias_key(
                                result.get("language", "unknown"),
                                import_alias,
                            ),
                        )
                    )
                )
            )
            if imported_binding:
                self_reference_guard = True
                result["target_entity_id"] = None
                result["target_file"] = None
                result["target_line"] = None
                result["target_name"] = (
                    f"{receiver}{callee_name}"
                    if receiver
                    else callee_name
                )
                existing_target_id = None
            else:
                source_entity = self.entities_by_id.get(source_entity_id)
                callee_name = target_name.rsplit(".", 1)[-1]
                recursive_call = (
                    result.get("relationship_type") == "CALLS"
                    and source_entity is not None
                    and callee_name == source_entity.get("name")
                    and bool(callee_name)
                    and re.match(
                        rf"^\s*(?:(?:return|yield)\s+)?"
                        rf"(?:{re.escape(callee_name)}|"
                        rf"(?:self|cls)\.{re.escape(callee_name)})\s*\(",
                        evidence,
                    )
                    is not None
                )
                if recursive_call:
                    metadata["confirmed_recursive_call"] = True
                    result["resolution_status"] = "resolved_internal"
                    return result
                metadata["rejected_self_target_entity_id"] = (
                    existing_target_id
                )
                result["target_entity_id"] = None
                result["target_file"] = None
                result["target_line"] = None
                result["resolution_status"] = "unresolved_internal"
                self._set_resolution_reason(
                    result,
                    "self_reference_guard",
                )
                return result
        if existing_target_id in self.entities_by_id:
            result["resolution_status"] = "resolved_internal"
            target = self.entities_by_id[existing_target_id]
            result["target_file"] = target["file_path"]
            result["target_line"] = target["start_line"]
            return result

        source_file = result["source_file"]
        target_name = result.get("target_name") or ""
        language = result.get("language", "unknown")
        possible_bindings: list[dict[str, Any]] = []
        alias = target_name.split(".", 1)[0] if "." in target_name else target_name
        binding_name = (
            target_name.split(".", 1)[1]
            if "." in target_name
            else None
        )
        possible_bindings.extend(
            self.bindings_by_file.get(
                (source_file, self._binding_alias_key(language, alias)),
                (),
            )
        )

        resolved_entities: dict[str, dict[str, Any]] = {}
        binding_statuses: set[str] = set()
        dependencies: set[str] = set()
        reasons: set[str] = set()
        for binding in possible_bindings:
            binding_statuses.add(binding["resolution_status"])
            if binding.get("resolution_reason"):
                reasons.add(binding["resolution_reason"])
            if binding["target_entity_id"]:
                entity = self.entities_by_id[binding["target_entity_id"]]
                expected_name = binding_name
                if expected_name is None or expected_name in {
                    binding["alias"],
                    binding["imported_name"],
                    entity["name"],
                    entity["qualified_name"],
                }:
                    resolved_entities[entity["entity_id"]] = entity
                elif entity.get("entity_type") in {
                    "class",
                    "interface",
                    "struct",
                    "enum",
                    "trait",
                } and expected_name and "." not in expected_name:
                    members = self._class_members(entity, expected_name)
                    resolved_entities.update({
                        member["entity_id"]: member
                        for member in members
                    })
            elif binding["resolution_status"] in {"external", "builtin"}:
                dependencies.add(binding["module_target"])

            if binding["imported_name"] is None and binding["module_files"]:
                expected_name = binding_name
                if expected_name:
                    module_entities = self._resolve_binding_entities(
                        binding["module_files"],
                        expected_name,
                    )
                    resolved_entities.update({
                        entity["entity_id"]: entity
                        for entity in module_entities
                    })

        for namespace_import in self.namespace_imports_by_file.get(
            source_file,
            (),
        ):
            namespace = namespace_import["namespace"]
            separator = "\\" if language == "php" else "."
            prefix = f"{namespace}{separator}{alias}"
            type_entities = self._entities_with_qualified_name(
                language,
                prefix,
            )
            if len(type_entities) == 1:
                type_entity = type_entities[0]
                if binding_name is None:
                    resolved_entities[type_entity["entity_id"]] = type_entity
                elif "." not in binding_name:
                    members = self._class_members(type_entity, binding_name)
                    resolved_entities.update({
                        member["entity_id"]: member for member in members
                    })
            elif len(type_entities) > 1:
                resolved_entities.update({
                    entity["entity_id"]: entity for entity in type_entities
                })

        if (
            not possible_bindings
            and result.get("relationship_type") in {"INHERITS", "IMPLEMENTS"}
        ):
            local_candidates = [
                entity
                for entity in self.entities_by_file.get(source_file, ())
                if entity.get("name") == target_name
                and entity.get("entity_type")
                in {"class", "interface", "struct", "trait"}
            ]
            if len(local_candidates) == 1:
                target = local_candidates[0]
                result["target_entity_id"] = target["entity_id"]
                result["target_file"] = target["file_path"]
                result["target_line"] = target.get("start_line")
                result["resolution_status"] = "resolved_internal"
                return result
            if len(local_candidates) > 1:
                metadata["candidate_entity_ids"] = sorted(
                    entity["entity_id"] for entity in local_candidates
                )
                result["resolution_status"] = "ambiguous"
                self._set_resolution_reason(
                    result,
                    "ambiguous_symbol_candidates",
                )
                return result
            if (
                language == "python"
                and target_name in self.python_builtin_types
            ):
                result["resolution_status"] = "builtin"
                metadata["external_dependency"] = target_name
                self._set_resolution_reason(result, "builtin_symbol")
                return result

        if not possible_bindings and not self.namespace_imports_by_file.get(
            source_file
        ):
            status = self._normalize_status(
                result.get("resolution_status", "unknown")
            )
            result["resolution_status"] = status
            if status == "builtin":
                reason = "builtin_symbol"
            elif status == "external":
                reason = "external_dependency"
            elif status == "unknown" and language not in _IMPORTABLE_LANGUAGES:
                reason = "unsupported_language_syntax"
            elif (
                status == "unknown"
                and source_entity_id not in self.entities_by_id
            ):
                reason = "missing_source_entity"
            elif status == "unknown" and self_reference_guard:
                reason = "self_reference_guard"
            elif (
                status == "unknown"
                and result.get("relationship_type") == "CALLS"
                and "." in target_name
            ):
                reason = "dynamic_receiver_unresolved"
            elif status in {"unknown", "unresolved_internal"}:
                reason = "no_matching_internal_symbol"
            else:
                reason = None
            self._set_resolution_reason(result, reason)
            return result

        unique_entities = resolved_entities
        if len(unique_entities) == 1:
            entity = next(iter(unique_entities.values()))
            result["target_entity_id"] = entity["entity_id"]
            result["target_file"] = entity["file_path"]
            result["target_line"] = entity["start_line"]
            metadata["resolved_target_name"] = entity[
                "qualified_name"
            ]
            result["resolution_status"] = "resolved_internal"
        elif len(unique_entities) > 1:
            metadata["candidate_entity_ids"] = sorted(unique_entities)
            result["resolution_status"] = "ambiguous"
        elif "ambiguous" in binding_statuses:
            result["resolution_status"] = "ambiguous"
        elif dependencies:
            metadata["external_dependency"] = min(dependencies)
            result["resolution_status"] = (
                "builtin"
                if "builtin" in binding_statuses
                else "external"
            )
        elif "unresolved_internal" in binding_statuses:
            result["resolution_status"] = "unresolved_internal"
        else:
            result["resolution_status"] = "unknown"

        if result["resolution_status"] == "ambiguous":
            self._set_resolution_reason(
                result,
                "ambiguous_symbol_candidates"
                if unique_entities
                else "ambiguous_module_candidates",
            )
        elif dependencies:
            self._set_resolution_reason(
                result,
                "standard_library"
                if "builtin" in binding_statuses
                else "external_dependency",
            )
        elif result["resolution_status"] == "unresolved_internal":
            self._set_resolution_reason(
                result,
                "no_matching_internal_symbol",
            )
        elif result["resolution_status"] == "unknown":
            if language not in _IMPORTABLE_LANGUAGES:
                reason = "unsupported_language_syntax"
            elif source_entity_id not in self.entities_by_id:
                reason = "missing_source_entity"
            elif self_reference_guard:
                reason = "self_reference_guard"
            elif (
                result.get("relationship_type") == "CALLS"
                and "." in target_name
            ):
                reason = "dynamic_receiver_unresolved"
            else:
                reason = "no_matching_internal_symbol"
            self._set_resolution_reason(result, reason)
        return result

    def resolve_relationships(
        self,
        relationships: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Resolve local and imported symbols without global-name guessing."""

        self.bindings_by_file.clear()
        self.namespace_imports_by_file.clear()
        results = []
        imports = [
            relationship
            for relationship in relationships
            if relationship.get("relationship_type") == "IMPORTS"
        ]
        other_relationships = [
            relationship
            for relationship in relationships
            if relationship.get("relationship_type") != "IMPORTS"
        ]
        results.extend(
            self._resolve_import_relationship(relationship)
            for relationship in imports
        )
        results.extend(
            self._resolve_reference(relationship)
            for relationship in other_relationships
        )
        results.sort(
            key=lambda relationship: (
                relationship.get("source_file", "").casefold(),
                relationship.get("source_line", 0),
                relationship.get("relationship_type", ""),
                relationship.get("source_name", ""),
                relationship.get("target_name", ""),
                relationship.get("relationship_id", ""),
            )
        )

        by_language: dict[str, Counter[str]] = defaultdict(Counter)
        for relationship in results:
            language = relationship.get("language") or "unknown"
            status = self._normalize_status(
                relationship.get("resolution_status", "unknown")
            )
            relationship["resolution_status"] = status
            by_language[language][status] += 1

        coverage = {}
        for language, counts in sorted(by_language.items()):
            total = sum(counts.values())
            internal = counts["resolved_internal"]
            coverage[language] = {
                "total_relationships": total,
                "resolved_internal": internal,
                "unresolved_internal": counts["unresolved_internal"],
                "external": counts["external"],
                "builtin": counts["builtin"],
                "ambiguous": counts["ambiguous"],
                "unknown": counts["unknown"],
                "internal_resolution_rate": (
                    round(internal / total, 6) if total else 0.0
                ),
            }
        return results, coverage

