"""tsconfig / jsconfig path aliases (roadmap Phase 4b.1).

Next.js and most TypeScript apps import their own code through aliases (`@/lib/tools`) that
`compilerOptions.paths` and `baseUrl` define. This module reads those settings the way the
TypeScript compiler does (module resolution, `tryLoadModuleUsingPaths`; checked against the
TypeScript handbook's `paths` / `baseUrl` / `extends` reference), so `source.JsProject` can map an
alias to a scanned file. It only reads configuration: nothing is executed, and an alias still
resolves only to a file of the scan (D2).

Rules followed:
  - the nearest `tsconfig.json` (else `jsconfig.json`) at or above the importing file's directory,
    searched no further than the first directory holding a `package.json` or `.git` (the project);
  - JSON with comments and trailing commas, as tsc accepts;
  - `extends` with a relative path (a string or, TypeScript 5, a list; later entries win), up to 5
    levels; an `extends` naming a package (`@tsconfig/next`) is not read;
  - `compilerOptions` merge shallowly: a child's `paths` replaces its base's, a child's `baseUrl`
    replaces its base's; `paths` targets are relative to `baseUrl` when one is set, else to the
    file that defines `paths`;
  - a pattern is either exact or has one `*`; the matching pattern with the longest prefix wins
    and each of its targets is tried in order; then `baseUrl` + the specifier. A pattern whose
    targets all lie in `node_modules` re-points a package and is not an alias for project code.

A config that cannot be read counts as absent; imports through `@/`, `~/` or `#` (which can never be
npm package names) are then still reported as unresolved by the caller.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CONFIG_NAMES = ("tsconfig.json", "jsconfig.json")
PROJECT_MARKERS = ("package.json", ".git")
_MAX_EXTENDS = 5


@dataclass(frozen=True)
class PathConfig:
    """The resolved `paths` / `baseUrl` of one config file."""

    file: Path
    base_url: Path | None
    paths: tuple[tuple[str, tuple[str, ...]], ...]  # (pattern, targets) in file order
    paths_base: Path

    def matches(self, specifier: str) -> bool:
        """Whether the specifier is an alias for project code: it matches a pattern with a target
        outside `node_modules` (`"react": ["./node_modules/@types/react"]` only re-points a
        package)."""
        found = self._pattern(specifier)
        return found is not None and any(
            "node_modules" not in Path(t).parts for t in found[0][1]
        )

    def targets(self, specifier: str) -> list[Path]:
        """Where the specifier may point, most specific first (paths, then baseUrl)."""
        out: list[Path] = []
        found = self._pattern(specifier)
        if found is not None:
            (_, targets), star = found
            out += [self.paths_base / t.replace("*", star, 1) for t in targets]
        if self.base_url is not None:
            out.append(self.base_url / specifier)
        return out

    def _pattern(self, specifier: str):
        best = None
        for pattern, targets in self.paths:
            if "*" not in pattern:
                if pattern == specifier:
                    return (pattern, targets), ""
                continue
            prefix, _, suffix = pattern.partition("*")
            if (
                specifier.startswith(prefix)
                and specifier.endswith(suffix)
                and len(specifier) >= len(prefix) + len(suffix)
                and (best is None or len(prefix) > len(best[0][0].partition("*")[0]))
            ):
                best = (pattern, targets), specifier[len(prefix):len(specifier) - len(suffix)]
        return best


def find_config(directory: Path, cache: dict[Path, PathConfig | None]) -> PathConfig | None:
    """The config that governs files in `directory`, or None. `cache` is keyed by directory."""
    visited: list[Path] = []
    found: PathConfig | None = None
    for current in (directory, *directory.parents):
        if current in cache:
            found = cache[current]
            break
        visited.append(current)
        config_file = next((current / n for n in CONFIG_NAMES if (current / n).is_file()), None)
        if config_file is not None:
            found = load(config_file)
            break
        if any((current / m).exists() for m in PROJECT_MARKERS):
            break
    for current in visited:
        cache[current] = found
    return found


def load(config_file: Path) -> PathConfig | None:
    options = _options(config_file, 0)
    if options is None:
        return None
    base_url, paths, paths_from = options
    if base_url is None and not paths:
        return None
    return PathConfig(
        file=config_file,
        base_url=base_url,
        paths=paths or (),
        paths_base=base_url if base_url is not None else paths_from,
    )


def _options(config_file: Path, depth: int):
    """(baseUrl, paths, directory of the file defining paths) after `extends`, or None."""
    try:
        data = parse_jsonc(config_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    base_url, paths, paths_from = None, None, config_file.parent
    extends = data.get("extends")
    for parent in [extends] if isinstance(extends, str) else extends or []:
        if not isinstance(parent, str) or not parent.startswith(".") or depth >= _MAX_EXTENDS:
            continue
        parent_file = (config_file.parent / parent)
        if parent_file.suffix != ".json":
            parent_file = parent_file.with_name(parent_file.name + ".json")
        inherited = _options(parent_file, depth + 1) if parent_file.is_file() else None
        if inherited is not None:
            base_url = inherited[0] or base_url
            if inherited[1] is not None:
                paths, paths_from = inherited[1], inherited[2]
    compiler = data.get("compilerOptions")
    if isinstance(compiler, dict):
        if isinstance(compiler.get("baseUrl"), str):
            base_url = config_file.parent / compiler["baseUrl"]
        if isinstance(compiler.get("paths"), dict):
            paths = tuple(
                (pattern, tuple(t for t in targets if isinstance(t, str)))
                for pattern, targets in compiler["paths"].items()
                if isinstance(pattern, str) and isinstance(targets, list)
            )
            paths_from = config_file.parent
    return base_url, paths, paths_from


def parse_jsonc(source: str):
    """JSON with `//` and `/* */` comments and trailing commas (what tsc accepts)."""
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        ch = source[i]
        if ch == '"':  # copy a string verbatim, escapes included
            j = i + 1
            while j < n and source[j] != '"':
                j += 2 if source[j] == "\\" else 1
            out.append(source[i:j + 1])
            i = j + 1
        elif source.startswith("//", i):
            while i < n and source[i] != "\n":
                i += 1
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            i = n if end < 0 else end + 2
        elif ch in "}]":
            # drop a trailing comma before the closing bracket
            k = len(out) - 1
            while k >= 0 and out[k].isspace():
                k -= 1
            if k >= 0 and out[k] == ",":
                del out[k]
            out.append(ch)
            i += 1
        else:
            out.append(ch)
            i += 1
    return json.loads("".join(out))
