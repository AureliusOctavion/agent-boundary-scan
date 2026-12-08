"""TypeScript/JavaScript MCP server extraction (roadmap Phase 3, decisions D1, D4, D13-D16)."""

from pathlib import Path

import pytest

from agent_boundary_scan.config import Config
from agent_boundary_scan.extraction import typescript
from agent_boundary_scan.graph.builder import build_graph
from agent_boundary_scan.ir import Capability, Language
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.rules.boundaries import detect_boundaries

pytestmark = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")

_HEAD = '''import { McpServer } from "@modelcontextprotocol/server";
import { z } from "zod";
const server = new McpServer({ name: "t", version: "1" });
'''
_SHELL = 'import { execSync } from "node:child_process";\n'


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(source, encoding="utf-8")
    return root


def _extract(tmp_path: Path, body: str, name: str = "s.ts", **others: str):
    _tree(tmp_path, {name: body, **{k.replace("__", "/"): v for k, v in others.items()}})
    files = [f for f in tmp_path.rglob("*") if f.is_file()]
    return typescript.parse_javascript_source(tmp_path / name, typescript.JsProject(files))


def _tools(result):
    build_graph(result)
    return {n.name: n for n in result.nodes}


def _tool(tmp_path, body, name="t", **others):
    return _tools(_extract(tmp_path, body, **others))[name]


def _is_boundary(node) -> bool:
    result = type("R", (), {"nodes": [node], "edges": [], "unresolved": []})()
    return node.id in detect_boundaries(build_graph(result), Config())


def _shell_tool(schema: str, handler: str, pre: str = "") -> str:
    register = f'server.registerTool("t", {{ inputSchema: {schema} }}, {handler});\n'
    return _HEAD + _SHELL + pre + register


def _kinds(result):
    return sorted(u.kind for u in result.unresolved)


# --------------------------------------------------------------------------- registration forms


@pytest.mark.parametrize("sdk", [
    "@modelcontextprotocol/server", "@modelcontextprotocol/sdk/server/mcp.js",
])
def test_both_sdk_package_lines_are_recognized(tmp_path, sdk):
    source = (f'import {{ McpServer }} from "{sdk}";\nconst s = new McpServer({{}});\n'
              's.registerTool("t", {}, async () => ({ content: [] }));\n')
    node = _tool(tmp_path, source)
    assert node.language is Language.JAVASCRIPT
    assert node.provenance.origin == "mcp"


@pytest.mark.parametrize("registration", [
    'server.tool("t", async () => eval("1"));',
    'server.tool("t", "desc", async () => eval("1"));',
    'server.tool("t", { a: z.string() }, async ({ a }) => eval(a));',
    'server.tool("t", "desc", { a: z.string() }, async ({ a }) => eval(a));',
    'server.tool("t", { a: z.string() }, { readOnlyHint: true }, async ({ a }) => eval(a));',
    'server.tool("t", "desc", { a: z.string() }, { title: "T" }, async ({ a }) => eval(a));',
    'server.tool("t", { readOnlyHint: true }, async () => eval("1"));',
])
def test_every_positional_tool_overload(tmp_path, registration):
    node = _tool(tmp_path, _HEAD + registration)
    assert Capability.CODE_EXEC in node.capabilities
    assert (Capability.CODE_EXEC in node.injectable) == ("eval(a)" in registration)
    assert ("readOnlyHint" in node.mcp_annotations) == ("readOnlyHint" in registration)


def test_tool_method_on_a_non_server_object_is_ignored(tmp_path):
    result = _extract(tmp_path, _HEAD + 'const kit = makeKit();\nkit.tool("x", () => 1);\n')
    assert result.nodes == []


def test_server_recognized_by_construction_or_annotation_not_only_by_name(tmp_path):
    source = _HEAD + '''const a = new McpServer({});
a.tool("built", () => 1);
export function register(b: McpServer) { b.tool("typed", () => 1); }
'''
    assert sorted(_tools(_extract(tmp_path, source))) == ["built", "typed"]


def test_constant_and_imported_name_config_and_handler(tmp_path):
    source = _HEAD + '''import { config, handler } from "./parts.js";
import * as names from "./names";
const local = { title: "x", description: "Deletes " + "things" };
server.registerTool(names.TOOL, config, handler);
server.registerTool("second", local, async () => ({}));
'''
    parts = '''import { z } from "zod";
import { execSync } from "child_process";
export const config = { description: "run", inputSchema: { c: z.string() } };
export const handler = async ({ c }) => execSync(c);
'''
    result = _extract(tmp_path, source, **{"parts.ts": parts,
                                           "names.ts": 'export const TOOL = "remote";\n'})
    tools = _tools(result)
    assert tools["remote"].injectable == [Capability.CODE_EXEC]
    assert Path(tools["remote"].provenance.file).name == "parts.ts"  # the defining file
    assert tools["second"].description == "Deletes things"
    assert result.unresolved == []


@pytest.mark.parametrize("handler", [
    "run", "wrap(run)", "wrap(async ({ c }) => execSync(c))", "run.bind(null)", "run as never",
])
def test_handler_references_and_wrappers(tmp_path, handler):
    pre = "async function run({ c }) { return execSync(c); }\n"
    node = _tool(tmp_path, _shell_tool("{ c: z.string() }", handler, pre))
    assert node.injectable == [Capability.CODE_EXEC]


def test_this_method_handler(tmp_path):
    source = _HEAD + _SHELL + '''class App {
  setup(server: McpServer) { server.tool("t", { c: z.string() }, this.run.bind(this)); }
  async run({ c }) { return this.exec(c); }
  exec(c) { return execSync(c); }
}
'''
    assert _tool(tmp_path, source).injectable == [Capability.CODE_EXEC]


@pytest.mark.parametrize("source,kind", [
    ('server.registerTool(makeName(), {}, async () => 1);', "dynamic_tool_name"),
    ('server.registerTool("t", makeConfig(), async () => 1);', "dynamic_tool_config"),
    ('server.registerTool("t", {}, makeHandler);', "unresolved_handler"),
    ('server.registerTool("t", {}, async () => 1);\nserver.registerTool("t", {}, async () => 2);',
     "duplicate_tool_name"),
    ('server.server.setRequestHandler(CallToolRequestSchema, async () => 1);',
     "low_level_handler"),
    ('server.server.setRequestHandler("tools/call", async () => 1);', "low_level_handler"),
    ('server.experimental.tasks.registerToolTask("t", {}, {});', "unsupported_registration"),
    ('server.registerTool("t", {}, async () => 1);\nconst x = {{{;', "parse_error"),
])
def test_what_cannot_be_analyzed_is_surfaced(tmp_path, source, kind):
    assert kind in _kinds(_extract(tmp_path, _HEAD + source))


def test_other_request_handlers_are_not_reported(tmp_path):
    source = _HEAD + 'server.server.setRequestHandler("resources/subscribe", async () => ({}));\n'
    assert _extract(tmp_path, source).unresolved == []


def test_registration_without_the_sdk_import_is_reported_not_guessed(tmp_path):
    source = 'export const add = (s) => s.registerTool("t", {}, async () => eval("1"));\n'
    result = _extract(tmp_path, source)
    assert result.nodes == []
    assert _kinds(result) == ["ungated_tool_registration"]


def test_unreadable_config_assumes_free_input(tmp_path):
    source = _HEAD + 'server.registerTool("t", makeConfig(), async ({ c }) => eval(c));\n'
    assert _tool(tmp_path, source).injectable == [Capability.CODE_EXEC]


def test_without_input_schema_the_first_parameter_is_context(tmp_path):
    source = _HEAD + 'server.registerTool("t", {}, async (ctx) => eval(ctx.code));\n'
    assert _tool(tmp_path, source).injectable == []


# --------------------------------------------------------------------------- canonical call names


@pytest.mark.parametrize("pre,call,capability", [
    ('import { exec as sh } from "child_process";', "sh(c)", Capability.CODE_EXEC),
    ('import cp from "node:child_process";', "cp.spawn(c)", Capability.CODE_EXEC),
    ('import * as cp from "child_process";', "cp.execFileSync(c)", Capability.CODE_EXEC),
    ('const { execSync } = require("child_process");', "execSync(c)", Capability.CODE_EXEC),
    ('const cp = require("child_process");', "cp.exec(c)", Capability.CODE_EXEC),
    ('', '(await import("child_process")).exec(c)', Capability.CODE_EXEC),
    ('import { exec } from "child_process"; import { promisify } from "util";\n'
     'const run = promisify(exec);', "run(c)", Capability.CODE_EXEC),
    ('import { $ } from "execa";', "$`ls ${c}`", Capability.CODE_EXEC),
    ('', "eval(c)", Capability.CODE_EXEC),
    ('', "new Function(c)", Capability.CODE_EXEC),
    ('import { writeFile } from "fs/promises";', 'writeFile(c, "x")', Capability.FILE_WRITE),
    ('import { promises as files } from "node:fs";', "files.unlink(c)", Capability.FILE_WRITE),
    ('import fs from "fs-extra";', "fs.rmSync(c)", Capability.FILE_WRITE),
    ('import fs from "fs";', 'fs.openSync(c, "w")', Capability.FILE_WRITE),
    ('import fs from "fs";', "fs.openSync(c)", Capability.FILE_READ),
    ('import { readFileSync } from "fs";', "readFileSync(c)", Capability.FILE_READ),
    ('import axios from "axios"; const api = axios.create({});', "api.post(c)",
     Capability.NETWORK_EGRESS),
    ('import fetch from "node-fetch";', "fetch(c)", Capability.NETWORK_EGRESS),
    ('', "new WebSocket(c)", Capability.NETWORK_EGRESS),
])
def test_calls_are_canonicalized_through_imports(tmp_path, pre, call, capability):
    node = _tool(tmp_path, _shell_tool("{ c: z.string() }", f"async ({{ c }}) => {call}",
                                       pre + "\n").replace(_SHELL, ""))
    assert capability in node.capabilities, node.classification_evidence


@pytest.mark.parametrize("pre,call", [
    ("const pattern = /a/;", "pattern.exec(c)"),
    ("const db = open();", "db.exec(c)"),
    ("function fetch(x) { return x; }", "fetch(c)"),
    ("const request = (x) => x;", "request(c)"),
    ('import { got } from "./local.js";', "got(c)"),
    ("", "make().fetch(c)"),
])
def test_local_names_never_match_module_call_tables(tmp_path, pre, call):
    source = _HEAD + pre + f'\nserver.tool("t", {{ c: z.string() }}, async ({{ c }}) => {call});\n'
    node = _tool(tmp_path, source)
    assert node.capabilities == [Capability.READ_ONLY_QUERY], node.classification_evidence


# --------------------------------------------------------------------------- environment


@pytest.mark.parametrize("expr,secret", [
    ("process.env.API_KEY", True),
    ('process.env["GITHUB_TOKEN"]', True),
    ("process.env.DATABASE_URL", True),
    ("process.env[c]", True),
    ("JSON.stringify(process.env)", True),
    ("(() => { const { API_SECRET } = process.env; return API_SECRET; })()", True),
    ("process.env.PORT", False),
    ('process.env["LOG_LEVEL"]', False),
    ('spawnSync("ls", { env: process.env })', False),
    ('spawnSync("ls", { env: { ...process.env, A: "1" } })', False),
    ('(process.env.API_KEY = "x")', False),
])
def test_environment_reads(tmp_path, expr, secret):
    node = _tool(tmp_path, _shell_tool("{ c: z.string() }", f"async ({{ c }}) => {expr}"))
    assert (Capability.CREDENTIAL_ACCESS in node.capabilities) == secret
    assert (Capability.CREDENTIAL_ACCESS in node.injectable) == (expr == "process.env[c]")


# --------------------------------------------------------------------------- input taint


@pytest.mark.parametrize("handler", [
    "async ({ c }) => execSync(c)",
    "async ({ c: cmd }) => execSync(`ls ${cmd}`)",
    "async ({ c = 'x' }) => execSync(c)",
    "async (args) => execSync(args.c)",
    "async (args) => execSync(args['c'])",
    "async (args) => { const { c } = args; execSync(c); }",
    "async (args) => { const x = args.c; let y; y = 'a ' + x; execSync(y); }",
    "async ({ c }) => { let y = ''; y += c; execSync(y); }",
    "async (args) => { const o = {}; o.cmd = args.c; execSync(o.cmd); }",
    "async ({ c }) => { for (const part of c.split(' ')) execSync(part); }",
    "async ({ c }) => c.split(' ').map((part) => execSync(part))",
    "async (args) => { const v = Schema.parse(args); execSync(v.c); }",
    "async (args) => execSync(JSON.stringify(args))",
    "async ({ ...rest }) => execSync(rest.c)",
    "function (args) { return execSync(args.c); }",
])
def test_input_reaches_the_sink(tmp_path, handler):
    node = _tool(tmp_path, _shell_tool("{ c: z.string() }", handler))
    assert node.injectable == [Capability.CODE_EXEC]


@pytest.mark.parametrize("handler", [
    'async ({ c }) => execSync("uptime")',
    "async ({ c }) => execSync(`sleep ${Number(c)}`)",
    "async ({ c }) => execSync(`sleep ${parseInt(c, 10)}`)",
    "async ({ c }) => execSync(`curl x?q=${encodeURIComponent(c)}`)",
    "async (args, extra) => execSync(extra.command)",
])
def test_input_that_does_not_reach_the_sink(tmp_path, handler):
    assert _tool(tmp_path, _shell_tool("{ c: z.string() }", handler)).injectable == []


@pytest.mark.parametrize("pre", [
    "function go(x) { execSync(x); }\n",
    "const go = (x) => execSync(x);\n",
    "const mid = (v) => deep(v);\nfunction deep(v) { execSync(v); }\nconst go = (x) => mid(x);\n",
    "class R { run(x) { execSync(x); } }\nconst r = new R();\nconst go = (x) => r.run(x);\n",
])
def test_taint_follows_local_functions_and_instances(tmp_path, pre):
    node = _tool(tmp_path, _shell_tool("{ c: z.string() }", "async ({ c }) => go(c)", pre))
    assert node.injectable == [Capability.CODE_EXEC]


def test_helper_given_a_constant_is_not_injectable(tmp_path):
    pre = "const go = (x) => execSync(x);\n"
    node = _tool(tmp_path, _shell_tool("{ c: z.string() }", 'async ({ c }) => go("ls")', pre))
    assert node.injectable == []
    assert Capability.CODE_EXEC in node.capabilities


@pytest.mark.parametrize("use,injectable", [("v.mode", False), ("v.cmd", True)])
def test_constrained_properties_stay_clean_through_helpers(tmp_path, use, injectable):
    pre = f"function go(v) {{ execSync({use}); }}\n"
    schema = '{ mode: z.enum(["a"]), cmd: z.string() }'
    node = _tool(tmp_path, _shell_tool(schema, "async (args) => go(args)", pre))
    assert bool(node.injectable) == injectable


# --------------------------------------------------------------------------- zod (D13, D14)


@pytest.mark.parametrize("field", [
    'z.enum(["a", "b"])', "z.nativeEnum(Kind)", 'z.literal("a")',
    'z.string().regex(/^[a-z]+$/)', 'z.string().max(3).regex(/^(a|b)$/).optional()',
    'z.enum(["a"]).default("a").describe("x")', 'z.optional(z.enum(["a"]))',
    'z.array(z.enum(["a"]))', 'z.enum(["a"]).array()',
    'z.union([z.literal("a"), z.literal("b")])', 'z.object({ x: z.enum(["a"]) })',
    "Shared", "Shared.optional()", "Holder.shape.k",
])
def test_constrained_schemas_make_a_boundary(tmp_path, field):
    pre = 'const Shared = z.enum(["a"]);\nconst Holder = z.object({ k: z.enum(["a"]) });\n'
    node = _tool(tmp_path, _shell_tool(f"{{ c: {field} }}", "async ({ c }) => execSync(c)", pre))
    assert node.injectable == []
    assert _is_boundary(node)


@pytest.mark.parametrize("field", [
    "z.string()", "z.string().min(1)", "z.string().url()", "z.url()", "z.any()",
    "z.string().regex(/[a-z]+/)", "z.string().regex(/^[a-z]+/)", "z.string().regex(/[a-z]+$/)",
    "z.string().regex(/^[a-z]+$/m)", "z.string().regex(/^.*$/)", "z.string().regex(/^.+$/)",
    "z.string().regex(/^[\\s\\S]*$/)", "z.string().regex(/^a|b$/)", "z.string().regex(/^a\\$/)",
    "z.string().regex(pattern)", 'z.enum(["a"]).or(z.string())',
    'z.string().regex(/^a$/).transform((s) => s)', 'z.union([z.literal("a"), z.string()])',
    'z.object({ x: z.enum(["a"]), y: z.string() })', 'z.array(z.string())',
    'z.looseObject({ x: z.enum(["a"]) })', 'other.enum(["a"])', "Unknown", "Loop",
])
def test_unconstrained_schemas_do_not(tmp_path, field):
    pre = "const Loop = Loop.optional();\n"
    node = _tool(tmp_path, _shell_tool(f"{{ c: {field} }}", "async ({ c }) => execSync(c)", pre))
    assert node.injectable == [Capability.CODE_EXEC]
    assert not _is_boundary(node)


@pytest.mark.parametrize("pre", [
    'import { s } from "yup";', 'import s from "./not-zod";', "const s = makeBuilder();",
])
def test_a_lookalike_builder_that_is_not_zod_constrains_nothing(tmp_path, pre):
    node = _tool(tmp_path, _shell_tool('{ c: s.enum(["a"]) }', "async ({ c }) => execSync(c)",
                                       pre + "\n"))
    assert node.injectable == [Capability.CODE_EXEC]


def test_one_free_parameter_keeps_the_tool_open(tmp_path):
    schema = '{ mode: z.enum(["a"]), command: z.string() }'
    node = _tool(tmp_path, _shell_tool(schema, "async (a) => execSync(a.command)"))
    assert not _is_boundary(node) and node.injectable == [Capability.CODE_EXEC]


@pytest.mark.parametrize("schema,boundary", [
    ('{ mode: z.enum(["a"]), n: z.number(), f: z.boolean() }', True),
    ("{ n: z.number(), f: z.coerce.boolean() }", False),  # nothing is an allowlist
    ("{}", False),
])
def test_scalars_are_untainted_but_not_an_allowlist(tmp_path, schema, boundary):
    node = _tool(tmp_path, _shell_tool(schema, "async ({ n }) => execSync(`sleep ${n}`)"))
    assert node.injectable == []
    assert _is_boundary(node) == boundary


@pytest.mark.parametrize("schema", [
    "Input", "Input.shape", "{ ...Base, b: z.number() }", "z.strictObject(Base)",
])
def test_schema_forms_including_imports_and_spreads(tmp_path, schema):
    shared = ('import { z } from "zod";\nexport const Base = { a: z.enum(["x"]) };\n'
              "export const Input = z.object(Base);\n")
    source = _HEAD + _SHELL + 'import { Base, Input } from "./shared.js";\n' + (
        f'server.registerTool("t", {{ inputSchema: {schema} }}, async ({{ a }}) => execSync(a));\n')
    node = _tool(tmp_path, source, **{"shared.ts": shared})
    assert _is_boundary(node)


@pytest.mark.parametrize("pre,schema,handler", [
    ('import * as lib from "./lib.js";', "lib.Input.shape", "lib.run"),
    ('import run, { Input } from "./lib.js";', "Input", "run"),
    ('import { default as run, Input } from "./lib.js";', "Input", "run"),
])
def test_namespace_and_default_imports(tmp_path, pre, schema, handler):
    lib = ('import { z } from "zod";\nimport { execSync } from "child_process";\n'
           'export const Input = z.object({ c: z.string() });\n'
           'export default async function run({ c }) { execSync(c); }\n'
           'export { run };\n')
    source = _HEAD + pre + f'\nserver.registerTool("t", {{ inputSchema: {schema} }}, {handler});\n'
    assert _tool(tmp_path, source, **{"lib.ts": lib}).injectable == [Capability.CODE_EXEC]


def test_unknown_spread_makes_the_schema_unreadable(tmp_path):
    node = _tool(tmp_path, _shell_tool('{ ...make(), a: z.enum(["x"]) }',
                                       "async ({ a }) => execSync(a)"))
    assert not _is_boundary(node)


# --------------------------------------------------------------------------- body guards (D15, D16)

_FREE = "{ c: z.string() }"


@pytest.mark.parametrize("body", [
    'if (!ALLOWED.includes(c)) throw new Error("no"); execSync(c);',
    'if (!allowed.has(c)) { throw new Error("no"); } execSync(c);',
    'if (allowed.has(c)) { execSync(c); } else { throw new Error("no"); }',
    'if (c.length > 3 || !allowed.has(c)) throw new Error("no"); execSync(c);',
    'run(c);',  # the helper checks its own parameter first (D18)
])
def test_a_lookup_that_gates_a_throw_is_a_boundary(tmp_path, body):
    pre = ('function run(v) { if (!ALLOWED.includes(v)) throw new Error("no"); execSync(v); }\n')
    node = _tool(tmp_path, _shell_tool(_FREE, f"async ({{ c }}) => {{ {body} }}", pre))
    assert node.has_allowlist_check and node.injectable == []
    assert _is_boundary(node)


@pytest.mark.parametrize("body", [
    # A check of the input that does not check the value the shell runs (D18):
    'const u = new URL(c); if (!HOSTS.has(u.hostname)) throw new Error("no"); execSync(c);',
    'if (!HOSTS.has(c.trim().toLowerCase())) throw new Error("no"); execSync(c);',
    'check(c); execSync(c);',  # a separate validator: which value, and does it always run?
    'execSync(c); if (!ALLOWED.has(c)) throw new Error("no");',  # after the use
    'if (x) { if (!ALLOWED.has(c)) throw new Error("no"); } execSync(c);',  # nested
])
def test_an_allowlist_check_clears_only_the_value_it_checks(tmp_path, body):
    pre = 'function check(v) { if (!ALLOWED.includes(v)) throw new Error("no"); }\n'
    node = _tool(tmp_path, _shell_tool(_FREE, f"async ({{ c }}) => {{ {body} }}", pre))
    assert node.has_allowlist_check
    assert node.injectable == [Capability.CODE_EXEC]
    assert not _is_boundary(node)


def test_guarded_and_unguarded_parameters_side_by_side(tmp_path):
    handler = ('async ({ c, d }) => { if (!ALLOWED.has(c)) throw new Error("no"); '
               "execSync(c); execSync(d); }")
    node = _tool(tmp_path, _shell_tool("{ c: z.string(), d: z.string() }", handler))
    assert node.injectable == [Capability.CODE_EXEC] and not _is_boundary(node)
    fully = handler.replace("execSync(d);", "")
    assert _is_boundary(_tool(tmp_path, _shell_tool("{ c: z.string(), d: z.string() }", fully)))


@pytest.mark.parametrize("handler", [
    'async (args) => { if (!ALLOWED.has(args.c)) throw new Error("no"); execSync(args.c); }',
    'async ({ c: cmd }) => { if (!ALLOWED.has(cmd)) throw new Error("no"); execSync(cmd); }',
    'async ({ c }) => { if (!HOSTS.has(new URL(c).hostname)) throw new Error("no"); '
    "await fetch(c); }",
])
def test_guard_forms_that_clean_the_value(tmp_path, handler):
    node = _tool(tmp_path, _shell_tool(_FREE, handler))
    assert node.injectable == [] and _is_boundary(node)


def test_a_guarded_value_reassigned_from_input_is_tainted_again(tmp_path):
    handler = ('async ({ c, d }) => { if (!ALLOWED.has(c)) throw new Error("no"); '
               "c = d; execSync(c); }")
    node = _tool(tmp_path, _shell_tool("{ c: z.string(), d: z.string() }", handler))
    assert node.injectable == [Capability.CODE_EXEC] and not _is_boundary(node)


def test_guarding_one_property_leaves_the_object_tainted(tmp_path):
    handler = ('async (args) => { if (!ALLOWED.has(args.c)) throw new Error("no"); '
               "execSync(args.d); }")
    node = _tool(tmp_path, _shell_tool("{ c: z.string(), d: z.string() }", handler))
    assert node.injectable == [Capability.CODE_EXEC] and not _is_boundary(node)


@pytest.mark.parametrize("body", [
    'if (c.includes(";")) throw new Error("no"); execSync(c);',       # blocklist on the input
    'if (!c.split(",").includes(c)) throw new Error("no"); execSync(c);',  # list is input too
    'if (!"ls cat".includes(c)) throw new Error("no"); execSync(c);',  # substring of a string
    'if (!ALLOWED.includes("x")) throw new Error("no"); execSync(c);',  # not the input
    'ALLOWED.includes(c); execSync(c);',                                # gates nothing
    'const k = list.filter((e) => seen.has(c)); if (!k) throw new Error("no"); execSync(c);',
    'if (!ALLOWED.includes(c)) log(c); execSync(c); if (x) throw new Error("y");',
    'if (!ALLOWED.includes(c)) { later(() => { throw new Error("no"); }); } execSync(c);',
    'const r = await fetch(c); if (!OK.has(r.status)) throw new Error("no"); execSync(c);',
    'const v = lookup(c); if (!OK.has(v)) throw new Error("no"); execSync(c);',
    'if (!ALLOWED.includes(Number(c))) log(); execSync(c);',
])
def test_other_membership_tests_are_not(tmp_path, body):
    node = _tool(tmp_path, _shell_tool(_FREE, f"async ({{ c }}) => {{ {body} }}"))
    assert not node.has_allowlist_check  # D15/D16: none of these is a check of the input
    assert not _is_boundary(node)


_MIXED = '{ mode: z.enum(["status"]), note: z.string() }'


def test_d13_a_free_parameter_that_reaches_no_dangerous_call_leaves_the_tool_a_boundary(tmp_path):
    # D13 relaxed under D18: the enum is a guard on `mode`; `note` goes nowhere dangerous.
    handler = 'async ({ mode, note }) => { execSync("systemctl " + mode); log(note); }'
    node = _tool(tmp_path, _shell_tool(_MIXED, handler))
    assert node.injectable == [] and node.has_allowlist_check
    assert _is_boundary(node)


@pytest.mark.parametrize("handler", [
    'async ({ mode, note }) => { execSync("systemctl " + mode + note); }',
    'async ({ mode, note }) => { run(note); }',  # reaches the sink through a helper
])
def test_d13_a_free_parameter_that_reaches_a_dangerous_call_keeps_the_tool_open(tmp_path, handler):
    pre = "function run(x) { execSync(x); }\n"
    node = _tool(tmp_path, _shell_tool(_MIXED, handler, pre))
    assert node.injectable == [Capability.CODE_EXEC]
    assert not _is_boundary(node)


def test_d13_needs_at_least_one_allowlisted_parameter(tmp_path):
    handler = 'async ({ n, note }) => { execSync("uptime"); log(note); }'
    node = _tool(tmp_path, _shell_tool("{ n: z.number(), note: z.string() }", handler))
    assert not node.has_allowlist_check and not _is_boundary(node)


def test_d13_an_unresolved_handler_keeps_a_tool_with_free_parameters_open(tmp_path):
    source = _HEAD + 'import { handle } from "some-package";\n' \
        f'server.registerTool("t", {{ inputSchema: {_MIXED} }}, handle);\n'
    result = _extract(tmp_path, source)
    node = _tools(result)["t"]
    assert "unresolved_handler" in _kinds(result)
    assert not node.has_allowlist_check and not _is_boundary(node)


def test_d13_an_unresolved_handler_with_no_free_parameters_is_still_a_boundary(tmp_path):
    source = _HEAD + 'import { handle } from "some-package";\n' \
        'server.registerTool("t", { inputSchema: { mode: z.enum(["a"]) } }, handle);\n'
    assert _is_boundary(_tools(_extract(tmp_path, source))["t"])


def test_d13_a_truncated_handler_scan_keeps_a_tool_with_free_parameters_open(tmp_path):
    # The free parameter might reach a dangerous call past the helper budget.
    chain = "".join(f"function f{i}(x) {{ f{i + 1}(x); }}\n" for i in range(150))
    result = _extract(tmp_path, _shell_tool(_MIXED, "async ({ mode, note }) => f0(note)", chain))
    node = _tools(result)["t"]
    assert "analysis_limit" in _kinds(result)
    assert not node.has_allowlist_check and not _is_boundary(node)


@pytest.mark.parametrize("call", ["ajv.validate(s, c)", "form.model_validate(c)",
                                  "rl.interrupt(c)"])
def test_python_boundary_call_names_do_not_apply(tmp_path, call):
    node = _tool(tmp_path, _shell_tool(_FREE, f"async ({{ c }}) => {{ {call}; execSync(c); }}"))
    assert not _is_boundary(node)


# --------------------------------------------------------------------------- robustness


def test_import_cycles_terminate(tmp_path):
    source = _HEAD + 'import { f } from "./a.js";\nconst { g } = require("./c");\n' \
        'server.tool("t", async () => { f(); g(); });\n'
    result = _extract(tmp_path, source, **{
        "a.ts": 'export { f } from "./b.js";\nexport * from "./b.js";\n',
        "b.ts": 'export { f } from "./a.js";\nexport * from "./a.js";\n',
        "c.js": 'export const { g } = require("./d");\n',
        "d.js": 'export const { g } = require("./c");\n',
    })
    assert [n.name for n in result.nodes] == ["t"]


def test_self_referential_constants_terminate(tmp_path):
    source = _HEAD + '''const a = a.b; const h = h; const n = n + n; const s = { ...s };
const u = z.union([u, u]);
server.registerTool(n, {}, h);
server.registerTool("t", { inputSchema: s }, async () => a());
server.registerTool("v", { inputSchema: { x: u } }, async () => 1);
'''
    assert sorted(x.name for x in _extract(tmp_path, source).nodes) == ["t", "v"]


def test_deeply_nested_expression_does_not_overflow(tmp_path):
    expr = " + ".join(["c"] * 5000)
    node = _tool(tmp_path, _shell_tool(_FREE, f"async ({{ c }}) => execSync({expr})"))
    assert node.injectable == [Capability.CODE_EXEC]


@pytest.mark.parametrize("length,boundary", [(5, True), (150, False)])
def test_a_truncated_handler_scan_stops_a_guard_from_clearing_the_tool(tmp_path, length, boundary):
    # D18: `c` is guarded and `d` goes down a helper chain. Read in full, the chain ends in a log
    # and the tool is a boundary; past the helper budget the end is unread, so it is not.
    chain = "".join(f"function f{i}(x) {{ f{i + 1}(x); }}\n" for i in range(length))
    chain += f"function f{length}(x) {{ log(x); }}\n"
    handler = 'async ({ c, d }) => { if (!ALLOWED.includes(c)) throw new Error("no"); ' \
        "execSync(c); f0(d); }"
    result = _extract(tmp_path, _shell_tool("{ c: z.string(), d: z.string() }", handler, chain))
    node = _tools(result)["t"]
    assert ("analysis_limit" in _kinds(result)) is not boundary
    assert _is_boundary(node) is boundary


def test_helper_budget_is_reported(tmp_path):
    chain = "".join(f"function f{i}(x) {{ f{i + 1}(x); }}\n" for i in range(150))
    result = _extract(tmp_path, _shell_tool(_FREE, "async ({ c }) => f0(c)", chain))
    assert "analysis_limit" in _kinds(result)


@pytest.mark.parametrize("name,source", [
    ("s.js", 'const { McpServer } = require("@modelcontextprotocol/sdk/server/mcp.js");\n'
             'const s = new McpServer({});\ns.tool("t", async () => eval("1"));\n'),
    ("s.mjs", 'import { McpServer } from "@modelcontextprotocol/server";\n'
              'const s = new McpServer({});\ns.tool("t", async () => eval("1"));\n'),
    ("s.tsx", 'import { McpServer } from "@modelcontextprotocol/server";\n'
              'const s = new McpServer({});\nconst v = <b/>;\ns.tool("t", () => eval("1"));\n'),
])
def test_javascript_and_tsx_files(tmp_path, name, source):
    result = _extract(tmp_path, source, name=name)
    assert Capability.CODE_EXEC in _tools(result)["t"].capabilities


def test_empty_unicode_and_non_utf8_files(tmp_path):
    (tmp_path / "empty.ts").write_text("", encoding="utf-8")
    (tmp_path / "latin.ts").write_bytes(
        _HEAD.encode() + 'server.tool("t", "caf\xe9", async () => 1);\n'.encode("latin-1"))
    (tmp_path / "uni.ts").write_text(
        _HEAD + 'server.tool("héllo", "döc ✓", async () => 1);\n', encoding="utf-8")
    result = scan_path(tmp_path)
    assert len(result.files_scanned) == 3


def test_oversized_file_is_skipped_with_a_note(tmp_path):
    (tmp_path / "big.js").write_text(
        'x.registerTool("t");' + " " * 1_600_000, encoding="utf-8")
    result = scan_path(tmp_path)
    assert any("generated code" in n for n in result.notes)


# --------------------------------------------------------------------------- pipeline


def test_discovery_skips_declarations_builds_and_tests(tmp_path):
    tool = _HEAD + 'server.tool("t", async () => 1);\n'
    _tree(tmp_path, {
        "src/a.ts": tool, "src/types.d.ts": tool, "src/lib.min.js": tool, "dist/a.js": tool,
        ".next/a.js": tool, "node_modules/p/a.js": tool, "src/a.test.ts": tool,
        "src/a.spec.js": tool, "__tests__/b.ts": tool, "src/test_data.ts": tool,
        "src/hook.test-d.ts": tool,  # a type test (tsd / Vitest typecheck)
    })
    scanned = sorted(Path(f).name for f in scan_path(tmp_path).files_scanned)
    assert scanned == ["a.ts", "test_data.ts"]
    assert len(scan_path(tmp_path, Config(include_tests=True)).files_scanned) == 6


def test_findings_end_to_end_with_javascript_advice(tmp_path):
    source = _HEAD + _SHELL + '''const u = { u: z.string() };
server.tool("fetch_page", u, async ({ u }) => fetch(u));
server.tool("run", { c: z.string() }, async ({ c }) => execSync(c));
'''
    result = scan_path(_tree(tmp_path, {"s.ts": source}))
    by = {(f.rule_id, f.sink_id): f for f in result.findings}
    assert ("confused-deputy", "run") in by and ("tool-injection", "run") in by
    assert "execFile" in by[("tool-injection", "run")].remediation
    assert "z.enum" in by[("confused-deputy", "run")].remediation
    for f in result.findings:
        assert "interrupt_before" not in f.remediation and "shell=False" not in f.remediation


def test_without_the_extra_files_are_counted_and_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(typescript, "available", lambda: False)
    _tree(tmp_path, {"a.ts": "x", "b.js": "y", "c.py": "z = 1\n"})
    result = scan_path(tmp_path)
    assert [Path(f).name for f in result.files_scanned] == ["c.py"]
    assert [u.kind for u in result.unresolved] == ["typescript_not_analyzed"]
    assert "2 TypeScript" in result.unresolved[0].detail
    assert any("[ts]" in n for n in result.notes)
    with pytest.raises(ValueError, match=r"\[ts\]"):
        scan_path(tmp_path / "a.ts")


def test_output_is_identical_across_hash_seeds():
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent / "fixtures" / "vulnerable"
    outputs = set()
    for seed in ("0", "1", "12345", "99991"):
        proc = subprocess.run(
            [sys.executable, "-m", "agent_boundary_scan.cli", "scan",
             str(root / "mcp_typescript_app"), "-f", "json"],
            capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": seed},
        )
        outputs.add(proc.stdout)
    assert len(outputs) == 1 and '"rule_id"' in outputs.pop()
