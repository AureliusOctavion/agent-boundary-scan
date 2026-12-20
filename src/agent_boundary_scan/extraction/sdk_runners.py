"""SDK tool runners, Python (roadmap Phase 5a; decisions D28, D29, D19, D21).

Verified against anthropic-sdk-python c7000d8 (source read, not executed). A tool runner is the
SDK's own agent loop: it sends the tools, runs the function the model asks for and loops. Which
function runs for each tool is declared in the code, so it is modeled like an agent framework
(no D3 confidence cap).

Resolved, in a file importing `anthropic`:
  - agents: every `<client>.tool_runner(tools=[...])` call (`client.beta.messages.tool_runner`,
    `client.beta.sessions.events.tool_runner`) -> an AGENT node with a DELEGATION edge to each
    tool. Named per D21 by the function around the call (a name that only locates it), else
    `tool_runner@<line>`; a name already taken in the file gets `@<line>`;
  - `tools` (literal lists, `*splat`, `a + b`, list variables):
      - a function, decorated with `@beta_tool` / `@beta_async_tool` or wrapped as `beta_tool(fn)`:
        its body is scanned; the tool is named by the `name=` literal, else the function. No schema
        credit (D28): pydantic `validate_call` checks the type hints, and the scanner gives no
        credit for Python type hints;
      - SDK tools, classified by name (D28): `beta_bash_tool(ctx)`, `beta_read_tool`,
        `beta_write_tool`, `beta_edit_tool`, `beta_glob_tool`, `beta_grep_tool`, and
        `beta_agent_toolset_20260401(ctx)`, which is those six;
      - an instance of a class deriving from `BetaBuiltinFunctionTool` or `BetaRunnableToolset`
        (or the async forms): its `call` method, own or inherited from a class of the scanned
        code, is the tool body;
      - an instance (inline, or a variable assigned in the runner's own function or at module
        level) of an SDK tool class (`BetaLocalFilesystemMemoryTool()`), or of a class of the
        scanned code deriving from an SDK memory, browser or computer toolset -> a node named by
        the SDK class (classified by it), with the instance's class as its id. A `confirm=`
        callback is reported as `conditional_approval` (D19);
      - `mcp_tool(...)` / `async_mcp_tool(...)` -> `external_toolset`;
      - a dict with a literal built-in `type` -> a node `api:<type>` (D29); `mcp_toolset` is
        `external_toolset`; a dict without one is a schema with no function: reported as
        `client_implemented_tool`.

Reported as Unresolved: tool lists that cannot be read, a variable assigned several different
values in one scope, a call to a function of the scanned code (no Python D23 yet), a class of the
scanned code that is not an SDK tool.
"""

from __future__ import annotations

import ast
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    PyModule,
    _as_module,
    _const_str,
    _definition,
    _dotted_name,
    _ensure_tool_node,
    _flatten_tool_exprs,
    _imports_any,
    _kwarg,
    _last_name,
    _scan_body,
    _str_kwarg,
    module_symbols,
)
from agent_boundary_scan.extraction.sdk_base import SdkParser
from agent_boundary_scan.ir import (
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
)

_ORIGIN = "sdk_runner"
_RUNNER = "tool_runner"
_DECORATORS = frozenset({"beta_tool", "beta_async_tool"})
_FACTORY_TOOLS = (
    "beta_bash_tool", "beta_read_tool", "beta_write_tool", "beta_edit_tool", "beta_glob_tool",
    "beta_grep_tool",
)
_TOOLSETS = {"beta_agent_toolset_20260401": _FACTORY_TOOLS}
_MCP_HELPERS = frozenset({"mcp_tool", "async_mcp_tool"})
# SDK classes a tool object can be, or derive from; the node is named (and classified) by it.
_SDK_TOOL_CLASSES = frozenset({
    "BetaLocalFilesystemMemoryTool", "BetaAsyncLocalFilesystemMemoryTool",
    "BetaAbstractMemoryTool", "BetaAsyncAbstractMemoryTool",
    "BetaAbstractBrowserToolset20260801", "BetaAsyncAbstractBrowserToolset20260801",
    "BetaAbstractComputerToolset20260801", "BetaAsyncAbstractComputerToolset20260801",
})
# Bases whose `call` method is the tool body: a single tool, or a toolset of several (`call` gets
# the member's name and input).
_FUNCTION_TOOL_BASES = frozenset({
    "BetaBuiltinFunctionTool", "BetaAsyncBuiltinFunctionTool",
    "BetaRunnableToolset", "BetaAsyncRunnableToolset",
})
# Every SDK callable `_call_tool` tells apart by name, matched through the module's imports.
_SDK_CALLABLES = _DECORATORS | frozenset(_FACTORY_TOOLS) | frozenset(_TOOLSETS) | _MCP_HELPERS
_MAX_HOPS = 4
_FuncDef = ast.FunctionDef | ast.AsyncFunctionDef


def parse_sdk_runners_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse the Anthropic tool runners of one file. Empty if it has none."""
    module = _as_module(path)
    if not imports_anthropic(module.tree):
        return ExtractionResult()
    runners = [
        node for node in ast.walk(module.tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == _RUNNER
    ]
    if not runners:
        return ExtractionResult()
    parser = _Parser(module)
    for call in sorted(runners, key=lambda c: (c.lineno, c.col_offset)):
        parser.runner(call)
    for node in parser.result.nodes:
        node.provenance.origin = _ORIGIN  # the shared linker stamps a langgraph origin
    return parser.result


def imports_anthropic(tree: ast.AST) -> bool:
    return _imports_any(tree, ("anthropic",))


class _Parser(SdkParser):
    origin = _ORIGIN

    # ----------------------------------------------------------------- agents

    def runner(self, call: ast.Call) -> None:
        tools = _kwarg(call, "tools")
        if tools is None:
            if any(kw.arg is None for kw in call.keywords):  # `**options` may carry the tools
                self._gap("dynamic_tool_list", "runner options spread from elsewhere", call)
            return  # no tools (e.g. a thread's runner): nothing to delegate to
        elements, dynamic = _flatten_tool_exprs(
            tools, self.lists, keep=lambda e: self._kept_whole(e, call)
        )
        for detail in dynamic:
            self._gap("dynamic_tool_list", detail, call)
        tool_ids = [tool_id for element in elements for tool_id in self._tools(element, call)]
        # The agent is named after its tools exist, so it never takes a tool's id (a runner in a
        # function called `run` with a tool `run` is `run@<line>`, not a self-delegation).
        agent_id = self._agent_name(call)
        self.node_ids.add(agent_id)
        self.agent_ids.add(agent_id)
        self.result.nodes.append(Node(
            id=agent_id, kind=NodeKind.AGENT, name=agent_id, name_is_locator=True,
            provenance=Provenance(origin=_ORIGIN, file=str(self.path), line=call.lineno),
        ))
        for tool_id in tool_ids:
            self.result.edges.append(
                Edge(source=agent_id, target=tool_id, kind=EdgeKind.DELEGATION)
            )

    def _agent_name(self, call: ast.Call) -> str:
        """D21: the function around the call, else `tool_runner@<line>`; `@<line>` if taken."""
        scope = self._enclosing(call)
        name = scope[0].name if scope else f"{_RUNNER}@{call.lineno}"
        if name in self.node_ids:
            name = f"{name}@{call.lineno}"
        return name

    # ----------------------------------------------------------------- tools

    def _kept_whole(self, expr: ast.expr, at: ast.Call) -> bool:
        """Parts of a tool list standing for several tools, read whole: the agent toolset
        (`*beta_agent_toolset_20260401(ctx)`) and MCP tools (`[mcp_tool(t, s) for t in ...]`,
        also through a variable)."""
        if isinstance(expr, ast.Name):
            bound = self._bound(expr.id, at)
            expr = bound if isinstance(bound, ast.expr) else expr
        if isinstance(expr, ast.Call):
            return self._sdk_name(expr.func, _SDK_CALLABLES) in _TOOLSETS
        return _mcp_comprehension(expr)

    def _tools(self, element: ast.expr, at: ast.Call) -> list[str]:
        """The tool ids one element of `tools` stands for (several for a toolset)."""
        hint = element.id if isinstance(element, ast.Name) else None
        value = element
        if isinstance(element, ast.Name):
            bound = self._bound(element.id, at)
            if bound == "ambiguous":
                self._gap("dynamic_tool_ref", f"{element.id}: assigned several values", at)
                return []
            if bound is not None:
                value = bound
        if isinstance(value, ast.Dict):
            return self._typed(value, at)
        if _mcp_comprehension(value):
            self._gap("external_toolset", ast.unparse(value)[:120], at)
            return []
        if isinstance(value, ast.Call):
            return self._call_tool(value, hint, at)
        return self._function_ref(value, at)

    def _bindable(self, value: ast.expr) -> bool:
        """Also an MCP comprehension, read whole as an external toolset."""
        return super()._bindable(value) or _mcp_comprehension(value)

    def _call_tool(self, call: ast.Call, hint: str | None, at: ast.Call) -> list[str]:
        name = self._sdk_name(call.func, _SDK_CALLABLES)
        if name in _DECORATORS:  # beta_tool(fn, name=...)
            inner = (call.args[0] if call.args else None) or _kwarg(call, "func")
            if inner is None:
                self._gap("dynamic_tool_ref", ast.unparse(call)[:120], at)
                return []
            return self._function_ref(inner, at, _str_kwarg(call, "name"))
        if name in _FACTORY_TOOLS:
            return [self._named(name, name, call)]
        if name in _TOOLSETS:
            return [self._named(tool, tool, call) for tool in _TOOLSETS[name]]
        if name in _MCP_HELPERS:
            self._gap("external_toolset", ast.unparse(call)[:120], at)
            return []
        found = self._sdk_class(self.module, name, 0)
        if found is not None:
            kind, module, classdef = found
            tool_id = classdef.name if classdef is not None else name
            self._confirm(call, tool_id, at)
            if kind in _FUNCTION_TOOL_BASES:
                if classdef is None:  # the abstract base itself: nothing to scan
                    self._gap("dynamic_tool_ref", ast.unparse(call)[:120], at)
                    return []
                return [self._class_function_tool(module, classdef, call)]
            return [self._named(tool_id, kind, call)]
        if name is not None and self._is_external(call.func):
            return [self._named(hint or name, hint or name, call)]  # a package's tool object
        self._gap("dynamic_tool_ref", ast.unparse(call)[:120], at)
        return []

    def _function_ref(self, expr: ast.expr, at: ast.Call, name: str | None = None) -> list[str]:
        """A function given as a tool: its body is scanned."""
        ref = _dotted_name(expr)
        funcdef = _definition(self.funcdefs, ref) if ref else None
        if funcdef is None:
            if ref is not None and self._is_external(expr):
                return [self._named(name or ref.rsplit(".", 1)[-1], None, expr)]
            self._gap("dynamic_tool_ref", ast.unparse(expr)[:120], at)
            return []
        decorators = self._names(_DECORATORS, self.funcdefs.scope_of(funcdef))
        tool_id = name or _decorated_name(funcdef, decorators) or funcdef.name
        if tool_id in self.agent_ids:  # an earlier runner's agent took the name
            tool_id = f"{tool_id}@{funcdef.lineno}"
        _ensure_tool_node(tool_id, self.funcdefs, self.result, self.node_ids, self.path,
                          getattr(expr, "lineno", at.lineno), ref)
        return [tool_id]

    def _typed(self, value: ast.Dict, at: ast.Call) -> list[str]:
        """D29: a tool given as a dict, e.g. `{"type": "web_search_20250305", "name": ...}`."""
        entries = {_const_str(k): v for k, v in zip(value.keys, value.values, strict=True)
                   if k is not None}
        kind = _const_str(entries["type"]) if "type" in entries else None
        label = _const_str(entries["name"]) if "name" in entries else None
        if kind in (None, "custom", "function"):
            self._gap("client_implemented_tool",
                      f"{label or ast.unparse(value)[:80]}: a schema with no function", at)
            return []
        if kind == "mcp_toolset":
            self._gap("external_toolset", ast.unparse(value)[:120], at)
            return []
        name = f"api:{kind}"
        return [self._named(name, name, value)]

    # ----------------------------------------------------------------- classes

    def _sdk_class(self, module: PyModule, name: str | None, hops: int):
        """(SDK class, module, class def) when `name` is an SDK tool class (class def None) or a
        class of the scanned code deriving from one; else None."""
        if name is None or hops > _MAX_HOPS:
            return None
        if name in _SDK_TOOL_CLASSES or name in _FUNCTION_TOOL_BASES:
            return (name, module, None) if hops == 0 else (name, None, None)
        found = self._class_def(module, name)
        if found is None:
            return None
        owner, classdef = found
        for base in classdef.bases:
            hit = self._sdk_class(owner, _last_name(base), hops + 1)
            if hit is not None:
                return hit[0], owner, classdef
        return None

    def _class_function_tool(self, module: PyModule, classdef: ast.ClassDef,
                             call: ast.Call) -> str:
        """A class deriving from `BetaBuiltinFunctionTool`: its `call` method is the tool body."""
        tool_id = classdef.name
        if tool_id in self.node_ids:
            return tool_id
        module, method = self._method(module, classdef, "call", 0)
        if method is None:
            self._gap("unresolved_handler", f"{tool_id}: no call method", call)
        symbols = module_symbols(module)
        calls, rejection, allowlist = _scan_body(
            method, symbols, gaps=self.result.unresolved, file=str(module.path)
        )
        self.node_ids.add(tool_id)
        self.result.nodes.append(Node(
            id=tool_id, kind=NodeKind.TOOL, name=tool_id,
            provenance=Provenance(origin=_ORIGIN, file=str(module.path),
                                  line=(method or classdef).lineno),
            detected_calls=calls, has_rejection=rejection, has_allowlist_check=allowlist,
        ))
        return tool_id

    def _confirm(self, call: ast.Call, tool_id: str, at: ast.Call) -> None:
        """A toolset's `confirm` callback asks (or not) at run time (D19)."""
        if _kwarg(call, "confirm") is not None:
            self._gap("conditional_approval", f"{tool_id}: confirm decided at run time", at)

def _mcp_comprehension(expr: ast.expr) -> bool:
    """`[mcp_tool(t, session) for t in listed.tools]`: one tool per MCP server tool."""
    return (isinstance(expr, ast.ListComp) and isinstance(expr.elt, ast.Call)
            and _last_name(expr.elt.func) in _MCP_HELPERS)


def _decorated_name(funcdef: _FuncDef, decorators) -> str | None:
    """`@beta_tool(name="x")` -> "x" (`decorators`: how the defining module names them)."""
    for deco in funcdef.decorator_list:
        if isinstance(deco, ast.Call) and decorators.match(deco.func):
            return _str_kwarg(deco, "name")
    return None
