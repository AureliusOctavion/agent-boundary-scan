"""tsconfig / jsconfig path aliases (roadmap Phase 4b.1).

Expected behavior is TypeScript's documented module resolution (`paths`, `baseUrl`, `extends`):
the longest matching prefix wins, `paths` targets are relative to `baseUrl` if set, else to the
config that defines them, and a child config's `paths` replace its base's.
"""

import json
from pathlib import Path

import pytest

from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.extraction.typescript.tsconfig import find_config, load, parse_jsonc
from agent_boundary_scan.pipeline import scan_path


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _config(paths=None, base_url=None, extends=None) -> str:
    options = {}
    if paths is not None:
        options["paths"] = paths
    if base_url is not None:
        options["baseUrl"] = base_url
    data = {"compilerOptions": options}
    if extends is not None:
        data["extends"] = extends
    return json.dumps(data)


# --------------------------------------------------------------------------- reading the config


def test_jsonc_comments_and_trailing_commas_are_accepted():
    source = ('{\n  // line\n  "a": "http://x/*y*/", /* block */\n'
              '  "b": [1, 2,],\n  "c": "q\\"//",\n}\n')
    assert parse_jsonc(source) == {"a": "http://x/*y*/", "b": [1, 2], "c": 'q"//'}


def test_the_longest_matching_prefix_wins(tmp_path):
    _write(tmp_path, {"tsconfig.json": _config(
        {"@/*": ["./src/*"], "@/lib/*": ["./shared/lib/*"], "@app": ["./src/app.ts"],
         "@mod/*/api": ["./modules/*/api.ts"]})})
    config = load(tmp_path / "tsconfig.json")
    assert config.targets("@/lib/tools") == [tmp_path / "shared/lib/tools"]
    assert config.targets("@/other") == [tmp_path / "src/other"]
    assert config.targets("@app") == [tmp_path / "src/app.ts"]
    assert not config.matches("zod") and config.targets("zod") == []
    # re-pointing a package at its types is not an alias for project code
    repoint = tmp_path / "r"
    _write(repoint, {"tsconfig.json": _config({"react": ["./node_modules/@types/react"]})})
    assert not load(repoint / "tsconfig.json").matches("react")
    # text after the `*` must match too
    assert config.targets("@mod/users/api") == [tmp_path / "modules/users/api.ts"]
    assert not config.matches("@mod/users/ui")


def test_targets_are_relative_to_base_url_when_set(tmp_path):
    _write(tmp_path, {"tsconfig.json": _config({"~/*": ["*"]}, base_url="./src")})
    config = load(tmp_path / "tsconfig.json")
    # paths first, then baseUrl + specifier
    assert config.targets("~/db") == [tmp_path / "src/db", tmp_path / "src/~/db"]
    assert config.targets("lib/x") == [tmp_path / "src/lib/x"]


def test_extends_is_followed_and_a_child_replaces_paths(tmp_path):
    _write(tmp_path, {
        "configs/base.json": _config({"@base/*": ["../base/*"]}),
        "app/tsconfig.json": _config(extends="../configs/base"),
        "child/tsconfig.json": _config({"@/*": ["./*"]}, extends=["../configs/base.json"]),
        "pkg/tsconfig.json": _config(extends="@tsconfig/next/tsconfig.json"),
        # a folder that merely looks like the package: tsc reads node_modules, never this
        "pkg/@tsconfig/next/tsconfig.json": _config({"@/*": ["./*"]}),
    })
    inherited = load(tmp_path / "app/tsconfig.json")
    # relative to the config that defines `paths`
    assert [t.resolve() for t in inherited.targets("@base/x")] == [(tmp_path / "base/x").resolve()]
    child = load(tmp_path / "child/tsconfig.json")
    assert child.matches("@/x") and not child.matches("@base/x")
    assert load(tmp_path / "pkg/tsconfig.json") is None  # a package base is not read


def test_the_nearest_config_governs_and_the_search_stops_at_the_project(tmp_path):
    _write(tmp_path, {
        "tsconfig.json": _config({"@outer/*": ["./*"]}),
        "repo/package.json": "{}",
        "repo/apps/web/tsconfig.json": _config({"@/*": ["./*"]}),
        "repo/apps/web/app/api/route.ts": "",
        "repo/packages/x/src/a.ts": "",
    })
    cache = {}
    found = find_config(tmp_path / "repo/apps/web/app/api", cache)
    assert found is not None and found.file == tmp_path / "repo/apps/web/tsconfig.json"
    # above repo/ (which has package.json) is another project: not used
    assert find_config(tmp_path / "repo/packages/x/src", cache) is None


@pytest.mark.parametrize("text", ["{ not json", "[1, 2]", '{"compilerOptions": {"strict": true}}'])
def test_a_config_without_usable_paths_counts_as_absent(tmp_path, text):
    _write(tmp_path, {"tsconfig.json": text})
    assert load(tmp_path / "tsconfig.json") is None


# --------------------------------------------------------------------------- resolution and gaps

ts = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")

_TOOLS = ('import { tool } from "ai";\nimport { execSync } from "node:child_process";\n'
          'import { z } from "zod";\n'
          "export const tools = { run: tool({ inputSchema: z.object({ c: z.string() }), "
          "execute: async ({ c }) => execSync(c) }) };\n")
_ROUTE = ('import { generateText } from "ai";\nimport { tools } from "{spec}";\n'
          "export async function POST() { return generateText({ model, tools }); }\n")


def _route(tmp_path, spec, config, layout="lib/tools.ts"):
    files = {"app/api/chat/route.ts": _ROUTE.replace("{spec}", spec), layout: _TOOLS}
    if config is not None:
        files["tsconfig.json"] = config
    _write(tmp_path, files)
    return scan_path(tmp_path)


@ts
@pytest.mark.parametrize("spec,config,layout", [
    ("@/lib/tools", _config({"@/*": ["./*"]}), "lib/tools.ts"),  # the create-next-app default
    ("@/lib/tools", _config({"@/*": ["./src/*"]}), "src/lib/tools.ts"),
    ("~/tools", _config({"~/*": ["./lib/*"]}), "lib/tools.ts"),
    ("lib/tools", _config(base_url="."), "lib/tools.ts"),
    ("@/lib/tools.js", _config({"@/*": ["./*"]}), "lib/tools.ts"),
    ("@/lib", _config({"@/*": ["./*"]}), "lib/index.ts"),
])
def test_an_alias_reaches_the_tool_behind_it(tmp_path, spec, config, layout):
    result = _route(tmp_path, spec, config, layout)
    assert any(f.rule_id == "tool-injection" and f.sink_id == "run" for f in result.findings)
    assert "unresolved_import" not in {u.kind for u in result.unresolved}


@ts
@pytest.mark.parametrize("spec,config", [
    ("@/lib/missing", _config({"@/*": ["./*"]})),  # matches a pattern, no file behind it
    ("@/lib/tools", None),  # no config: `@/` is never an npm package
    ("~/lib/tools", None),
    ("#tools", None),  # a Node `imports` map, not read
    ("@app/tools", _config({"@app/*": ["./missing/*"]})),
])
def test_an_alias_with_no_scanned_file_is_reported(tmp_path, spec, config):
    result = _route(tmp_path, spec, config, layout="elsewhere/tools.ts")
    gaps = [u for u in result.unresolved if u.kind == "unresolved_import"]
    assert [(u.detail.split(":")[0], u.line) for u in gaps] == [(spec, 2)]
    assert gaps[0].file.endswith("route.ts")


@ts
def test_an_unresolved_alias_is_not_taken_for_a_package(tmp_path):
    source = ('import { generateText } from "ai";\nimport { search } from "@/lib/search";\n'
              "export async function POST() {\n"
              "  return generateText({ model, tools: { search } });\n}\n")
    _write(tmp_path, {"route.ts": source})
    module = typescript.JsProject([tmp_path / "route.ts"]).module(tmp_path / "route.ts")
    binding = module.lookup("search")
    assert binding.kind == "param"  # unknown local code, not an "import" of package "@/lib"


@ts
def test_packages_still_resolve_as_packages_with_a_base_url(tmp_path):
    _write(tmp_path, {"tsconfig.json": _config(base_url="."), "a.ts": 'import { z } from "zod";\n'})
    module = typescript.JsProject([tmp_path / "a.ts"]).module(tmp_path / "a.ts")
    binding = module.lookup("z")
    assert binding.kind == "import" and binding.target == "zod.z"
    result = scan_path(tmp_path)
    assert "unresolved_import" not in {u.kind for u in result.unresolved}


@ts
def test_an_mcp_handler_behind_an_alias_is_scanned(tmp_path):
    _write(tmp_path, {
        "tsconfig.json": _config({"@/*": ["./src/*"]}),
        "src/handlers.ts": 'import { execSync } from "node:child_process";\n'
                           "export async function run({ c }) { return execSync(c); }\n",
        "src/server.ts": 'import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";\n'
                         'import { z } from "zod";\nimport { run } from "@/handlers";\n'
                         'const server = new McpServer({ name: "s", version: "1" });\n'
                         'server.tool("run", { c: z.string() }, run);\n',
    })
    findings = scan_path(tmp_path).findings
    assert any(f.rule_id == "tool-injection" and f.sink_id == "run" for f in findings)


@ts
def test_config_files_are_not_read_as_mcp_manifests(tmp_path):
    _write(tmp_path, {"tsconfig.json": '{ // comment\n "compilerOptions": {},\n}',
                      "jsconfig.json": "{}", "a.ts": ""})
    result = scan_path(tmp_path)
    assert not any("tsconfig" in n or "jsconfig" in n for n in result.notes)
    assert [Path(f).name for f in result.files_scanned] == ["a.ts"]


def test_a_jsconfig_is_read_when_there_is_no_tsconfig(tmp_path):
    _write(tmp_path, {"jsconfig.json": _config({"@/*": ["./*"]}), "app/page.js": ""})
    found = find_config(tmp_path / "app", {})
    assert found is not None and found.targets("@/lib/x") == [tmp_path / "lib/x"]


@ts
def test_the_same_relative_import_resolves_per_directory(tmp_path):
    _write(tmp_path, {"a/route.ts": "", "a/tools.ts": "", "b/route.ts": "", "b/tools.ts": ""})
    project = typescript.JsProject(sorted(tmp_path.rglob("*.ts")))
    assert project.resolve(tmp_path / "a/route.ts", "./tools").path == tmp_path / "a/tools.ts"
    assert project.resolve(tmp_path / "b/route.ts", "./tools").path == tmp_path / "b/tools.ts"


@ts
@pytest.mark.parametrize("spec", ["@/styles/Home.module.css", "@/data/cities.json", "react"])
def test_assets_and_repointed_packages_are_not_reported(tmp_path, spec):
    config = _config({"@/*": ["./*"], "react": ["./node_modules/@types/react"]})
    result = _route(tmp_path, spec, config, layout="lib/tools.ts")
    assert "unresolved_import" not in {u.kind for u in result.unresolved}
