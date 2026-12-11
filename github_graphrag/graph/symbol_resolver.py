"""High-confidence, language-aware repository symbol resolution."""

from __future__ import annotations

import copy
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
        for entity in entities:
            self.entities_by_file[entity["file_path"]].append(entity)
        self.go_module = self._read_go_module()
        self.bindings_by_file: dict[
            tuple[str, str], list[dict[str, Any]]
        ] = defaultdict(list)
        self.python_stdlib = getattr(sys, "stdlib_module_names", frozenset())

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
            first_segment = module.split("/", 1)[0]
            return "external" if "." in first_segment else "unknown"
        if language == "rust":
            root = module.split("::", 1)[0]
            if root in {"std", "core", "alloc"}:
                return "builtin"
            if root in {"crate", "self", "super"}:
                return "unresolved_internal"
            return "external"
        if language in {"c", "cpp"} and re.search(
            r"(?m)^\s*#\s*include\s*<[^>]+>",
            statement,
        ):
            return "external"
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
    def _parse_import_bindings(
        relationship: dict[str, Any],
    ) -> tuple[str | None, list[tuple[str, str | None]]]:
        metadata = relationship.get("metadata") or {}
        statement = metadata.get("import_statement") or relationship.get(
            "evidence", ""
        )
        language = relationship.get("language")
        if language == "python":
            return SymbolResolver._split_python_import(statement)
        if language in {"javascript", "typescript", "tsx"}:
            return SymbolResolver._split_js_import(statement)
        if language == "java":
            target = relationship.get("target_name", "")
            simple = target.rsplit(".", 1)[-1]
            return target, [(simple, simple)] if simple != "*" else []
        if language == "csharp":
            alias = re.search(r"^\s*using\s+([\w]+)\s*=", statement)
            target = relationship.get("target_name", "")
            name = alias.group(1) if alias else target.rsplit(".", 1)[-1]
            return target, [(name, target.rsplit(".", 1)[-1])]
        if language == "go":
            import_match = re.search(
                r"\bimport\s+(?:(\w+)\s+)?['\"]([^'\"]+)['\"]",
                statement,
            )
            if import_match:
                target = import_match.group(2)
                alias = import_match.group(1) or target.rstrip("/").rsplit("/", 1)[-1]
                return target, [(alias, None)]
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
                return module, [(alias, imported.rsplit("::", 1)[-1])]
        if language in {"c", "cpp"}:
            target = relationship.get("target_name", "")
            return target, []
        if language == "php":
            target = relationship.get("target_name", "")
            imported = target.rsplit("\\", 1)[-1]
            return target, [(imported, imported)]
        return relationship.get("target_name"), []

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
    ) -> list[str]:
        if not module:
            return []
        module = module.strip().strip("\"'")

        if language == "python":
            if module.startswith("."):
                return self._python_relative_candidates(source_file, module)
            module_path = module.replace(".", "/")
            return self._suffix_candidates((
                f"{module_path}.py",
                f"{module_path}/__init__.py",
            ))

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

        if language in {"c", "cpp"} and module.startswith((".", "/")):
            path = (
                PurePosixPath(source_file).parent / module
            ).as_posix()
            return [path] if path in self.file_paths else []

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
        for key in ("candidate_files", "resolved_bindings", "resolved_files"):
            metadata.pop(key, None)
        module, bindings = self._parse_import_bindings(result)
        language = result.get("language", "unknown")
        source_file = result["source_file"]
        candidate_files = self._resolve_module_files(
            source_file,
            module,
            language,
        )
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

        if language == "python" and module:
            root_module = module.lstrip(".").split(".", 1)[0]
            if not module.startswith(".") and root_module in self.python_stdlib:
                status = "builtin"
        result["resolution_status"] = status

        if len(candidate_files) == 1:
            result["target_file"] = candidate_files[0]
            result["resolution_status"] = "resolved_internal"
        elif len(candidate_files) > 1 and language == "go":
            result["target_files"] = candidate_files
            result["resolution_status"] = "resolved_internal"
        elif len(candidate_files) > 1:
            result["resolution_status"] = "ambiguous"
            metadata["candidate_files"] = candidate_files
        elif status == "unknown" and module:
            statement = (
                metadata.get("import_statement")
                or result.get("evidence", "")
            )
            status = self._classify_unresolved_import(
                module,
                language,
                statement,
            )
            result["resolution_status"] = status

        binding_records = []
        for alias, imported_name in bindings:
            binding_status = result["resolution_status"]
            matching_entities = self._resolve_binding_entities(
                candidate_files,
                imported_name,
            ) if imported_name is not None else []
            entity_id = None
            entity_file = None
            entity_name = None
            candidates = []
            if len(matching_entities) == 1:
                entity = matching_entities[0]
                entity_id = entity["entity_id"]
                entity_file = entity["file_path"]
                entity_name = entity["qualified_name"]
                binding_status = "resolved_internal"
            elif len(matching_entities) > 1:
                candidates = sorted(
                    entity["entity_id"] for entity in matching_entities
                )
                binding_status = "ambiguous"
            elif candidate_files and imported_name is not None:
                binding_status = "unresolved_internal"
            elif candidate_files:
                binding_status = "resolved_internal"

            binding = {
                "alias": alias,
                "imported_name": imported_name,
                "target_entity_id": entity_id,
                "target_file": entity_file,
                "target_name": entity_name,
                "resolution_status": binding_status,
                "candidate_entity_ids": candidates,
                "module_target": module,
                "module_files": candidate_files,
            }
            binding_records.append(binding)
            self.bindings_by_file[(source_file, alias)].append(binding)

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
        existing_target_id = result.get("target_entity_id")
        source_entity_id = result.get("source_entity_id")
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
                        (result["source_file"], import_alias)
                    )
                )
            )
            if imported_binding:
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
                return result
        if existing_target_id in self.entities_by_id:
            result["resolution_status"] = "resolved_internal"
            target = self.entities_by_id[existing_target_id]
            result["target_file"] = target["file_path"]
            result["target_line"] = target["start_line"]
            return result

        source_file = result["source_file"]
        target_name = result["target_name"]
        possible_bindings: list[dict[str, Any]] = []
        alias = target_name.split(".", 1)[0] if "." in target_name else target_name
        binding_name = (
            target_name.split(".", 1)[1]
            if "." in target_name
            else None
        )
        possible_bindings.extend(
            self.bindings_by_file.get((source_file, alias), ())
        )

        if not possible_bindings:
            result["resolution_status"] = self._normalize_status(
                result.get("resolution_status", "unknown")
            )
            return result

        resolved_entities = []
        binding_statuses = set()
        dependencies = set()
        for binding in possible_bindings:
            binding_statuses.add(binding["resolution_status"])
            if binding["target_entity_id"]:
                entity = self.entities_by_id[binding["target_entity_id"]]
                expected_name = binding_name or binding["imported_name"]
                if expected_name in {
                    None,
                    binding["alias"],
                    binding["imported_name"],
                } or entity["name"] == expected_name:
                    resolved_entities.append(entity)
            elif binding["resolution_status"] in {"external", "builtin"}:
                dependencies.add(binding["module_target"])

            if binding["imported_name"] is None and binding["module_files"]:
                expected_name = binding_name
                if expected_name:
                    resolved_entities.extend(
                        self._resolve_binding_entities(
                            binding["module_files"],
                            expected_name,
                        )
                    )

        unique_entities = {
            entity["entity_id"]: entity for entity in resolved_entities
        }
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
        return result

    def resolve_relationships(
        self,
        relationships: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Resolve local and imported symbols without global-name guessing."""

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

