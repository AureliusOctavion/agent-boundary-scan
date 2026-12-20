"""Hand-rolled agent loops, Python (roadmap Phase 5b; decisions D30, D3, D21, D29).

A hand-rolled loop calls the model API directly with a list of tool schemas, reads the tool calls
in the reply and runs a function for each one. Nothing in the code declares which function runs
for which tool: the scanner infers it from a dispatch in the same file, keyed by the tool names the
`tools=` list declares. Every node made here is marked `wiring_inferred`, so a finding whose every
open route passes one is capped at MEDIUM confidence (D3).

Resolved, in a file importing `openai` or `anthropic`:
  - agents: every `<client>.chat.completions.create` / `.responses.create` / `.messages.create`
    call (also `.stream` / `.parse`, through `beta.` / `with_raw_response.` /
    `with_streaming_response.`) with a readable `tools=` list -> an AGENT node with a DELEGATION
    edge to each tool. Named per D21 by the function around the call, else
    `<resource>.<method>@<line>`; a name already taken in the file gets `@<line>`;
  - the tool list (literal lists, `*splat`, `a + b`, list variables, dict variables):
      - a schema the code runs itself, named by a literal: OpenAI chat
        `{"type": "function", "function": {"name": ...}}`, OpenAI responses
        `{"type": "function", "name": ...}`, Anthropic `{"name": ..., "input_schema": ...}`, and
        `openai.pydantic_function_tool` / `pydantic_responses_function_tool(Model, name=...)`
        (else the model class's name);
      - a dict with a literal built-in `type` -> a node `api:<type>` (D29), `mcp` /
        `mcp_toolset` -> `external_toolset`;
  - the dispatch, anywhere in the file, matched only through a declared tool name (so an unrelated
    dict or comparison is never read as a dispatch):
      - a dict literal `{"name": fn}`, or a comprehension `{f.__name__: f for f in [...]}` /
        `{t.name: t for t in [Tool(), ...]}` (the class's literal `name` attribute) over a
        readable list;
      - `if <x> == "name":` (also `elif`) or `match <x>: case "name":`. A branch calling exactly
        one function of the scanned code takes that function as its body (its parameters are the
        tool input, for the tool-injection rule), plus the branch's own calls; otherwise the
        branch's statements are the body;
      - a value that is a function (also `self.method`, a lambda) is the tool body; a class
        instance runs its `execute` / `run` / `__call__` method (own or inherited); a function
        imported from a package is recorded as that call, with the tool input flowing into it.
    No schema credit: the arguments reach the function through `json.loads`, which checks syntax
    only (as D28 for a raw `runTools`), whatever the schema says (`strict` included).
  - approval (D30): a tool all of whose dispatch sites sit behind an `input()` confirmation is a
    human-in-the-loop boundary. Only the literal shape counts: the reply (`input(...)`, directly or
    through a variable, `.strip()` / `.lower()` / `.casefold()` / `.upper()` allowed) compared
    with a string literal or a literal collection of strings, either
      - `if reply != "y": continue / break / return / raise` before the dispatch, in the same
        statement list or an enclosing one of the same function, or
      - the dispatch inside the body of `if reply == "y":` (also `in (...)`).

Reported as Unresolved: a declared tool with no dispatch found (`client_implemented_tool`), a name
dispatched to several functions (`ambiguous_dispatch`, every one is linked), `getattr(x, name)(...)`
or `globals()[name](...)` in a file with such a call (`dynamic_dispatch`), unreadable parts of a
tool list (`dynamic_tool_list`), tool names that are not literals (`dynamic_tool_ref`). A tool list
that cannot be read at all (a parameter, `**params`, a computed value) is a pass-through, often a
framework's model adapter forwarding its caller's tools: reported as `dynamic_tool_list` only when
the same file also dispatches tool calls by a computed name, otherwise not modeled.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

from agent_boundary_scan.extraction.common import (
    PyModule,
    _as_module,
    _const_str,
    _definition,
    _dotted_name,
    _flatten_tool_exprs,
    _imports_any,
    _kwarg,
    _last_name,
    _own_walk,
    _scan_body,
    _str_kwarg,
    module_symbols,
)
from agent_boundary_scan.extraction.sdk_base import SdkParser
from agent_boundary_scan.ir import (
    CallEvidence,
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
)

_ORIGIN = "raw_loop"
_RESOURCES = (("chat", "completions"), ("responses",), ("messages",))
_METHODS = frozenset({"create", "stream", "parse"})
# Segments between the resource and the method that change nothing about the call (a `beta.`
# before the resource is skipped by the suffix match itself).
_TRANSPARENT = frozenset({"with_raw_response", "with_streaming_response"})
_CLASS_ENTRIES = ("execute", "run", "__call__")
# openai-python helpers naming a tool `name=` else the model class (lib/_tools.py, 2441cae).
_PYDANTIC_TOOLS = frozenset({"pydantic_function_tool", "pydantic_responses_function_tool"})
_REPLY_METHODS = frozenset({"strip", "lower", "casefold", "upper", "lstrip", "rstrip"})
_EXITS = (ast.Continue, ast.Break, ast.Return, ast.Raise)
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_FuncDef = ast.FunctionDef | ast.AsyncFunctionDef


def parse_raw_loops_source(path: str | Path | PyModule) -> ExtractionResult:
    """Parse the hand-rolled agent loops of one file. Empty if it has none."""
    module = _as_module(path)
    if not imports_model_sdk(module.tree):
        return ExtractionResult()
    calls = [
        node for node in ast.walk(module.tree)
        if isinstance(node, ast.Call) and raw_call_name(node) is not None
        and (_kwarg(node, "tools") is not None or any(k.arg is None for k in node.keywords))
    ]
    if not calls:
        return ExtractionResult()
    parser = _Parser(module)
    parser.run(sorted(calls, key=lambda c: (c.lineno, c.col_offset)))
    for node in parser.result.nodes:  # every node is made here, with the raw_loop origin
        node.wiring_inferred = True
    return parser.result


def imports_model_sdk(tree: ast.AST) -> bool:
    return _imports_any(tree, ("openai", "anthropic"))


def raw_call_name(call: ast.Call) -> str | None:
    """`client.beta.chat.completions.create` -> "chat.completions.create"; None if not one."""
    dotted = _dotted_name(call.func)
    if dotted is None:
        return None
    parts = [p for p in dotted.split(".") if p not in _TRANSPARENT]
    if len(parts) < 2 or parts[-1] not in _METHODS:
        return None
    for resource in _RESOURCES:
        if tuple(parts[-1 - len(resource):-1]) == resource:
            return ".".join((*resource, parts[-1]))
    return None


@dataclass
class _Target:
    """What runs for one tool name, and where it is dispatched (for the approval check)."""

    kind: str  # function | instance | external | branch | lambda
    expr: ast.AST  # the dict value, or the If / match_case of a branch
    at: ast.AST  # where it is defined (for the node's line)
    sites: list[ast.AST] = field(default_factory=list)


class _Parser(SdkParser):
    origin = _ORIGIN

    def run(self, calls: list[ast.Call]) -> None:
        loops = []  # (call, declared client tool names, api tool ids)
        passthrough = []
        for call in calls:
            read = self._declared(call)
            if read is None:
                passthrough.append(call)
            else:
                loops.append((call, *read))
        declared = sorted({name for _, names, _ in loops for name in names})
        table = self._dispatch_table(set(declared))
        tool_ids: dict[str, list[str]] = {}
        for name in declared:
            tool_ids[name] = self._tool_nodes(name, table.get(name, []))
        for call, names, api_ids in loops:
            agent_id = self._agent_name(call)
            self.node_ids.add(agent_id)
            self.agent_ids.add(agent_id)
            self.result.nodes.append(Node(
                id=agent_id, kind=NodeKind.AGENT, name=agent_id, name_is_locator=True,
                provenance=Provenance(origin=_ORIGIN, file=str(self.path), line=call.lineno),
            ))
            for name in names:
                if not tool_ids[name]:
                    self._gap("client_implemented_tool",
                              f"{name}: declared in tools=, no dispatch found in this file", call)
                for tool_id in tool_ids[name]:
                    self.result.edges.append(
                        Edge(source=agent_id, target=tool_id, kind=EdgeKind.DELEGATION))
            for tool_id in api_ids:
                self.result.edges.append(
                    Edge(source=agent_id, target=tool_id, kind=EdgeKind.DELEGATION))
        dynamic = self._dynamic_dispatches()
        for site in dynamic:
            self._gap("dynamic_dispatch", ast.unparse(site)[:120], site)
        if passthrough and (dynamic or self._computed_dispatch()):
            for call in passthrough:
                self._gap("dynamic_tool_list",
                          f"{raw_call_name(call)}: tools passed through, and this file "
                          f"dispatches tool calls by a computed name", call)

    # ----------------------------------------------------------------- the tool list

    def _declared(self, call: ast.Call) -> tuple[list[str], list[str]] | None:
        """(client tool names, api tool ids) of a call; None for a pass-through."""
        tools = _kwarg(call, "tools")
        if tools is None:
            return None  # only `**params`
        scope = self._enclosing(call)
        if isinstance(tools, ast.Name) and scope and tools.id in _params(scope[0]):
            return None
        elements, dynamic = _flatten_tool_exprs(tools, self.lists)
        if isinstance(tools, ast.Name) and not elements:
            bound = self._bound(tools.id, call)  # e.g. a single schema dict
            if isinstance(bound, ast.Dict):
                elements, dynamic = [bound], []
        if not elements:
            return None  # nothing readable: forwarded from elsewhere
        for detail in dynamic:
            self._gap("dynamic_tool_list", detail, call)
        names: list[str] = []
        api_ids: list[str] = []
        for element in elements:
            value = element
            if isinstance(element, ast.Name):
                bound = self._bound(element.id, call)
                if bound == "ambiguous":
                    self._gap("dynamic_tool_ref", f"{element.id}: assigned several values", call)
                    continue
                if isinstance(bound, ast.expr):
                    value = bound
            kind, label = self._schema(value)
            if kind == "client" and label is not None:
                names.append(label)
            elif kind == "api":
                api_ids.append(self._named(label, label, value))
            elif kind == "mcp":
                self._gap("external_toolset", ast.unparse(value)[:120], call)
            else:
                self._gap("dynamic_tool_ref", ast.unparse(value)[:120], call)
        return list(dict.fromkeys(names)), list(dict.fromkeys(api_ids))

    def _schema(self, value: ast.expr) -> tuple[str, str | None]:
        """("client", name) | ("api", "api:<type>") | ("mcp", None) | ("unknown", None)."""
        if isinstance(value, ast.Call) and self._names(_PYDANTIC_TOOLS).match(value.func):
            name = _str_kwarg(value, "name")
            if name is None and value.args:
                name = _last_name(value.args[0])
            return ("client", name) if name else ("unknown", None)
        if not isinstance(value, ast.Dict):
            return "unknown", None
        entries = _entries(value)
        kind = _const_str(entries["type"]) if "type" in entries else None
        if kind in ("mcp", "mcp_toolset"):
            return "mcp", None
        if kind not in (None, "function", "custom"):
            return "api", f"api:{kind}"
        if "type" in entries and kind is None:
            return "unknown", None  # a computed type
        inner = entries.get("function")
        if isinstance(inner, ast.Dict):  # OpenAI chat: the name is in "function"
            entries = _entries(inner)
        name = _const_str(entries["name"]) if "name" in entries else None
        return ("client", name) if name else ("unknown", None)

    def _agent_name(self, call: ast.Call) -> str:
        """D21: the function around the call, else `<resource>.<method>@<line>`."""
        scope = self._enclosing(call)
        name = scope[0].name if scope else f"{raw_call_name(call)}@{call.lineno}"
        if name in self.node_ids:
            name = f"{name}@{call.lineno}"
        return name

    # ----------------------------------------------------------------- the dispatch

    def _dispatch_table(self, declared: set[str]) -> dict[str, list[_Target]]:
        table: dict[str, list[_Target]] = {}
        if not declared:
            return table

        def add(name: str, target: _Target) -> None:
            table.setdefault(name, []).append(target)

        for node in ast.walk(self.module.tree):
            if isinstance(node, ast.Dict):
                sites = self._sites(node)
                for key, value in zip(node.keys, node.values, strict=True):
                    name = _const_str(key) if key is not None else None
                    if name in declared:
                        target = self._value_target(value, node)
                        if target is not None:
                            target.sites = sites
                            add(name, target)
            elif isinstance(node, ast.DictComp):
                for name, value in self._registry(node, declared):
                    target = self._value_target(value, node)
                    if target is not None:
                        target.sites = self._sites(node)
                        add(name, target)
            elif isinstance(node, ast.If):
                for name in _compared_names(node.test, declared):
                    add(name, _Target("branch", node, node, [node]))
            elif isinstance(node, ast.match_case):
                for name in _case_names(node.pattern, declared):
                    add(name, _Target("branch", node, node, [node]))
        return table

    def _registry(self, comp: ast.DictComp, declared: set[str]):
        """`{f.__name__: f for f in [...]}` / `{t.name: t for t in [...]}`: (name, element)."""
        if len(comp.generators) != 1:
            return
        gen = comp.generators[0]
        if gen.ifs or not isinstance(gen.target, ast.Name):
            return
        var = gen.target.id
        key, value = comp.key, comp.value
        if not (isinstance(value, ast.Name) and value.id == var
                and isinstance(key, ast.Attribute) and isinstance(key.value, ast.Name)
                and key.value.id == var and key.attr in ("__name__", "name")):
            return
        elements, _ = _flatten_tool_exprs(gen.iter, self.lists)
        for element in elements:
            name = self._element_name(element, key.attr, comp)
            if name in declared:
                yield name, element

    def _element_name(self, element: ast.expr, attr: str, at: ast.AST) -> str | None:
        """The registry key an element gets: a function's name, or a class's `name` literal."""
        if attr == "__name__":
            ref = _dotted_name(element)
            return ref.rsplit(".", 1)[-1] if ref else None
        call = element
        if isinstance(element, ast.Name):
            bound = self._bound(element.id, at)
            call = bound if isinstance(bound, ast.Call) else element
        if not isinstance(call, ast.Call):
            return None
        found = self._class_def(self.module, _last_name(call.func) or "")
        if found is None:
            return None
        for stmt in found[1].body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)) and stmt.value is not None:
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                if any(isinstance(t, ast.Name) and t.id == "name" for t in targets):
                    return _const_str(stmt.value)
        return None

    def _value_target(self, value: ast.expr, at: ast.AST) -> _Target | None:
        if isinstance(value, ast.Lambda):
            return _Target("lambda", value, value)
        if isinstance(value, ast.Name):
            bound = self._bound(value.id, at)
            if isinstance(bound, ast.Call):
                return _Target("instance", bound, value)
        if isinstance(value, ast.Call):
            return _Target("instance", value, value)
        if isinstance(value, (ast.Name, ast.Attribute)):
            ref = _dotted_name(value)
            if ref is None:
                return None
            if ref.startswith("self.") or _definition(self.funcdefs, ref) is not None:
                return _Target("function", value, value)
            if self._is_external(value):
                return _Target("external", value, value)
        return None  # a constant or another value: not something that runs

    def _sites(self, table: ast.expr) -> list[ast.AST]:
        """Where a dispatch dict is looked up by a computed key: `t[k]`, `t.get(k)`."""
        holder = self.parents.get(table)
        if isinstance(holder, ast.Subscript) and holder.value is table:
            return [holder]  # used inline: `{...}[name](...)`
        key = None
        if isinstance(holder, (ast.Assign, ast.AnnAssign)):
            targets = holder.targets if isinstance(holder, ast.Assign) else [holder.target]
            key = next((ast.dump(t) for t in targets if isinstance(t, (ast.Name, ast.Attribute))),
                       None)
        if key is None:
            return []
        sites: list[ast.AST] = []
        for node in ast.walk(self.module.tree):
            looked_up = (
                isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                and _name_key(node.slice) and ast.dump(_rename_ctx(node.value)) == key
            ) or (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and node.args and _name_key(node.args[0])
                and ast.dump(_rename_ctx(node.func.value)) == key
            )
            if looked_up:
                sites.append(node)
        return sites

    # ----------------------------------------------------------------- tool nodes

    def _tool_nodes(self, name: str, targets: list[_Target]) -> list[str]:
        """One node per function a declared name is dispatched to (several: all, and a gap)."""
        ids: list[str] = []
        seen: set[str] = set()
        for target in targets:
            signature = ast.dump(target.expr) if target.kind != "branch" else str(id(target.expr))
            if signature in seen:
                continue  # the same function in two tables
            seen.add(signature)
            tool_id = name if not ids else f"{name}@{getattr(target.at, 'lineno', 0)}"
            if tool_id in self.node_ids:
                tool_id = f"{tool_id}@{getattr(target.at, 'lineno', 0)}"
            node = self._tool_node(tool_id, target)
            if node is None:
                continue
            node.confirmed_by_input = bool(target.sites) and all(
                self._confirmed(site) for site in target.sites)
            self.node_ids.add(tool_id)
            self.result.nodes.append(node)
            ids.append(tool_id)
        if len(ids) > 1:
            self._gap("ambiguous_dispatch",
                      f"{name}: dispatched to {len(ids)} functions in this file; all are linked",
                      targets[0].at)
        return ids

    def _tool_node(self, tool_id: str, target: _Target) -> Node | None:
        line = getattr(target.at, "lineno", None)
        if target.kind == "external":
            ref = _dotted_name(target.expr) or tool_id
            return self._node(tool_id, line, [CallEvidence(qualified_name=ref, line=line,
                                                           tainted=True)], False, False)
        if target.kind == "lambda":
            lam = target.expr
            return self._scanned(tool_id, _synthetic(tool_id, lam.args, [ast.Return(lam.body)],
                                                     lam.lineno), line)
        if target.kind == "branch":
            return self._branch(tool_id, target.expr)
        if target.kind == "instance":
            return self._instance(tool_id, target.expr, line)
        ref = _dotted_name(target.expr)
        if ref.startswith("self."):
            funcdef = self._self_method(target.expr, ref[len("self."):])
        else:
            funcdef = _definition(self.funcdefs, ref)
        if funcdef is None:
            self._gap("unresolved_handler", f"{tool_id}: {ref} not found", target.at)
            return self._node(tool_id, line, [], False, False)
        return self._scanned(tool_id, funcdef, line)

    def _instance(self, tool_id: str, call: ast.Call, line: int | None) -> Node | None:
        name = _last_name(call.func) or tool_id
        found = self._class_def(self.module, name)
        if found is None:
            if self._is_external(call.func):  # a package's tool object: classified by its class
                node = self._node(tool_id, line, [], False, False)
                node.name = name
                return node
            self._gap("dynamic_tool_ref", f"{tool_id}: {ast.unparse(call)[:100]}", call)
            return None
        module, classdef = found
        for entry in _CLASS_ENTRIES:
            owner, method = self._method(module, classdef, entry, 0)
            if method is not None:
                return self._scanned(tool_id, method, line, owner)
        self._gap("unresolved_handler", f"{tool_id}: {name} has no execute/run/__call__", call)
        return self._node(tool_id, line, [], False, False)

    def _branch(self, tool_id: str, branch: ast.If | ast.match_case) -> Node:
        """A branch of an `if` / `match` on the tool name: its statements are the body, and a
        single function of the scanned code it calls lends its parameters as the tool input."""
        line = getattr(branch, "lineno", None) or branch.pattern.lineno
        synthetic = _synthetic(tool_id, ast.arguments(posonlyargs=[], args=[], kwonlyargs=[],
                                                      kw_defaults=[], defaults=[]),
                               branch.body, line)
        calls, rejection, _ = _scan_body(synthetic, self.funcdefs, gaps=self.result.unresolved,
                                         file=str(self.path))
        helpers = {
            id(found): found
            for node in _own_walk(branch.body) if isinstance(node, ast.Call)
            for found in [self._local_function(node)] if found is not None
        }
        allowlist = False
        if len(helpers) == 1:
            helper = next(iter(helpers.values()))
            own, own_rejection, allowlist = _scan_body(
                helper, self.funcdefs, gaps=self.result.unresolved, file=str(self.path))
            seen = {(c.qualified_name, c.line) for c in own}
            calls = own + [c for c in calls if (c.qualified_name, c.line) not in seen]
            rejection = rejection or own_rejection
        return self._node(tool_id, line, calls, rejection, allowlist)

    def _local_function(self, call: ast.Call) -> _FuncDef | None:
        ref = _dotted_name(call.func)
        if ref is None or "." in ref:
            return None
        found = self.funcdefs.get(ref)
        return found if isinstance(found, (ast.FunctionDef, ast.AsyncFunctionDef)) else None

    def _self_method(self, at: ast.AST, name: str) -> _FuncDef | None:
        parent = self.parents.get(at)
        while parent is not None and not isinstance(parent, ast.ClassDef):
            parent = self.parents.get(parent)
        if parent is None:
            return None
        return self._method(self.module, parent, name, 0)[1]

    def _scanned(self, tool_id: str, funcdef: _FuncDef, line: int | None,
                 module: PyModule | None = None) -> Node:
        symbols = self.funcdefs
        if module is not None and module is not self.module:
            symbols = module_symbols(module)
        owner = symbols.scope_of(funcdef).path or (module.path if module else None)
        file = str(self.path)
        if owner is not None and owner != self.path:  # defined in another file of the scan
            file, line = str(owner), funcdef.lineno
        calls, rejection, allowlist = _scan_body(funcdef, symbols, gaps=self.result.unresolved,
                                                 file=file)
        node = self._node(tool_id, line, calls, rejection, allowlist)
        node.provenance.file = file
        return node

    def _node(self, tool_id: str, line: int | None, calls: list[CallEvidence], rejection: bool,
              allowlist: bool) -> Node:
        return Node(
            id=tool_id, kind=NodeKind.TOOL, name=tool_id,
            provenance=Provenance(origin=_ORIGIN, file=str(self.path), line=line),
            detected_calls=calls, has_rejection=rejection, has_allowlist_check=allowlist,
        )

    # ----------------------------------------------------------------- approval

    def _confirmed(self, site: ast.AST) -> bool:
        """Is this dispatch site behind an `input()` confirmation (D30, literal shape only)?"""
        scope = self._enclosing(site)
        replies = _reply_names(scope[0]) if scope else set()
        if isinstance(site, (ast.If, ast.match_case)) and _gated_body(site.body, replies):
            return True  # the check is inside the tool's own branch
        node = site
        while True:
            parent = self.parents.get(node)
            if parent is None:
                return False
            for _, value in ast.iter_fields(parent):
                if isinstance(value, list) and node in value:
                    for earlier in value[: value.index(node)]:
                        if _refusal_exit(earlier, replies):
                            return True
            if (isinstance(parent, ast.If) and node in parent.body
                    and _reply_test(parent.test, replies, positive=True)):
                return True
            if isinstance(parent, _SCOPES):
                return False
            node = parent

    # ----------------------------------------------------------------- dynamic dispatch

    def _dynamic_dispatches(self) -> list[ast.AST]:
        """`getattr(x, name)(...)`, `globals()[name](...)`: a function picked by a computed name."""
        out = []
        for node in ast.walk(self.module.tree):
            picked = _picked_by_name(node)
            if picked is None:
                continue
            parent = self.parents.get(node)
            called = isinstance(parent, ast.Call) and parent.func is node
            if called or (isinstance(parent, ast.Assign)
                          and _called_later(parent, self._enclosing(node))):
                out.append(node)
        return sorted(out, key=lambda n: (n.lineno, n.col_offset))

    def _computed_dispatch(self) -> bool:
        """Does the file run something looked up by a computed key (`t[name](...)`,
        `t.get(name)(...)`, `t[name].execute(...)`, or the same through a variable)?"""
        for node in ast.walk(self.module.tree):
            if not _computed_lookup(node):
                continue
            parent = self.parents.get(node)
            if isinstance(parent, ast.Call) and parent.func is node:
                return True
            if (isinstance(parent, ast.Attribute) and parent.attr in _CLASS_ENTRIES
                    and isinstance(self.parents.get(parent), ast.Call)
                    and self.parents[parent].func is parent):
                return True  # `t[name].execute(**args)`
            if isinstance(parent, ast.Assign) and _called_later(parent, self._enclosing(node)):
                return True
        return False


# --------------------------------------------------------------------------- helpers


def _entries(value: ast.Dict) -> dict[str, ast.expr]:
    return {_const_str(k): v for k, v in zip(value.keys, value.values, strict=True)
            if k is not None and _const_str(k) is not None}


def _params(funcdef: _FuncDef) -> set[str]:
    a = funcdef.args
    every = (*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg)
    return {arg.arg for arg in every if arg is not None}


def _synthetic(name: str, args: ast.arguments, body: list[ast.stmt], line: int) -> ast.FunctionDef:
    funcdef = ast.FunctionDef(name=name, args=args, body=body, decorator_list=[], returns=None)
    funcdef.lineno = line
    funcdef.col_offset = 0
    return funcdef


def _rename_ctx(expr: ast.expr) -> ast.expr:
    """A copy of a Name / Attribute with Store context, to compare a use with its assignment."""
    if isinstance(expr, ast.Name):
        return ast.Name(id=expr.id, ctx=ast.Store())
    if isinstance(expr, ast.Attribute):
        return ast.Attribute(value=expr.value, attr=expr.attr, ctx=ast.Store())
    return expr


def _compared_names(test: ast.expr, declared: set[str]) -> list[str]:
    """`x == "name"` / `"name" == x` -> ["name"] when "name" is a declared tool."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)):
        return []
    out = []
    for side in (test.left, test.comparators[0]):
        literal = _const_str(side)
        if literal in declared:
            out.append(literal)
    return out


def _case_names(pattern: ast.pattern, declared: set[str]) -> list[str]:
    if isinstance(pattern, ast.MatchValue):
        literal = _const_str(pattern.value)
        return [literal] if literal in declared else []
    if isinstance(pattern, ast.MatchOr):
        return [n for p in pattern.patterns for n in _case_names(p, declared)]
    return []


def _reply_names(funcdef: _FuncDef) -> set[str]:
    """Variables assigned the reply to `input(...)` in a function."""
    out = set()
    for node in _own_walk(funcdef.body):
        if isinstance(node, ast.Assign) and _is_reply(node.value, set()):
            out |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return out


def _is_reply(expr: ast.expr, replies: set[str]) -> bool:
    while (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
           and expr.func.attr in _REPLY_METHODS and not expr.args):
        expr = expr.func.value
    if isinstance(expr, ast.Name):
        return expr.id in replies
    return (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name)
            and expr.func.id == "input")


def _string_literals(expr: ast.expr) -> bool:
    if _const_str(expr) is not None:
        return True
    return (isinstance(expr, (ast.Tuple, ast.List, ast.Set)) and bool(expr.elts)
            and all(_const_str(e) is not None for e in expr.elts))


def _reply_test(test: ast.expr, replies: set[str], positive: bool) -> bool:
    """`reply == "y"` / `reply in ("y", "yes")` (positive) or `!=` / `not in` (refusal)."""
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
        return False
    op = test.ops[0]
    wanted = (ast.Eq, ast.In) if positive else (ast.NotEq, ast.NotIn)
    if not isinstance(op, wanted):
        return False
    left, right = test.left, test.comparators[0]
    if _is_reply(left, replies) and _string_literals(right):
        return True
    return isinstance(op, (ast.Eq, ast.NotEq)) and _is_reply(right, replies) and \
        _const_str(left) is not None


def _refusal_exit(stmt: ast.stmt, replies: set[str]) -> bool:
    """`if reply != "y": ...; continue` (the last statement leaves the dispatch)."""
    return (isinstance(stmt, ast.If) and bool(stmt.body) and isinstance(stmt.body[-1], _EXITS)
            and _reply_test(stmt.test, replies, positive=False))


def _gated_body(body: list[ast.stmt], replies: set[str]) -> bool:
    """A branch whose statements start with the check: a refusal exit before anything else runs,
    or (after the reply is read) one `if reply == "y":` holding the rest."""
    rest = [s for s in body if not (isinstance(s, ast.Assign) and _is_reply(s.value, set()))]
    if rest and isinstance(rest[0], ast.If) and len(rest) == 1 and \
            _reply_test(rest[0].test, replies, positive=True):
        return True
    for stmt in body:
        if _refusal_exit(stmt, replies):
            return True
        if not (isinstance(stmt, ast.Assign) and _is_reply(stmt.value, set())):
            return False  # something ran before the check
    return False


def _picked_by_name(node: ast.AST) -> ast.AST | None:
    """`getattr(x, <computed>)` or `globals()[<computed>]` / `locals()` / `vars(x)`."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id == "getattr" and len(node.args) >= 2
            and not isinstance(node.args[1], ast.Constant)):
        return node
    if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
            and not isinstance(node.slice, ast.Constant)
            and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
            and node.value.func.id in ("globals", "locals", "vars")):
        return node
    return None


def _name_key(key: ast.expr) -> bool:
    """A key that can hold a tool name: `name`, `tc.function.name`, `call["name"]`. Not a
    constant, a negative index or arithmetic (`parts[-1]`, `xs[i + 1]`)."""
    return isinstance(key, (ast.Name, ast.Attribute, ast.Subscript))


def _computed_lookup(node: ast.AST) -> bool:
    """`t[name]` or `t.get(name)`, the key being one that can hold a tool name."""
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        return _name_key(node.slice)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get" and node.args and _name_key(node.args[0])):
        return True
    return _picked_by_name(node) is not None


def _called_later(assign: ast.Assign, scope: list[_FuncDef]) -> bool:
    """`f = <lookup>` followed by a call of `f(...)` in the same function."""
    names = {t.id for t in assign.targets if isinstance(t, ast.Name)}
    if not names or not scope:
        return False
    return any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names
        for node in _own_walk(scope[0].body)
    )
