"""SDK tool runners, TypeScript (roadmap Phase 5a; decisions D28, D29, D19-D21, D23).

Verified against @anthropic-ai/sdk e737745 and openai-node 92a854a (source read, not executed). A
tool runner is the SDK's own agent loop: it sends the tools, runs the function the model asks for
and loops. Which function runs for each tool is declared in the code, so it is modeled like an
agent framework (no D3 confidence cap).

Resolved:
  - agents: in a file importing `@anthropic-ai/sdk`, every `<client>.toolRunner({tools})` call
    (`client.beta.messages.toolRunner`, `client.beta.sessions.events.toolRunner`); in a file
    importing `openai`, every `<client>.runTools({tools})` (`client.chat.completions.runTools`).
    The options are the first argument holding `tools` (the session id comes first for
    `sessions.events.toolRunner`). Each is an AGENT node with a DELEGATION edge to each tool,
    named per D21 by the function around the call (a name that only locates it), else
    `toolRunner@<line>` / `runTools@<line>`;
  - `tools` (arrays, spreads, constants across files, D23 factories):
      - `betaZodTool({name, inputSchema, run})` and `betaStandardSchemaTool(...)`: `run` is
        scanned; the schema is validated before `run` (`parse: inputSchema.parse`), so a zod
        schema counts as for MCP tools (D20). `betaTool({...})` gets no credit: its `parse` is a
        type cast (D28);
      - OpenAI `zodFunction({name, parameters, function})`: `function` is scanned, with credit
        (`parseZodObject` runs first); `{type: "function", function: {name, function}}` and
        `new ParsingToolFunction({name, function, parse})`: scanned, no credit (the `parse` is
        the application's, `JSON.parse` in the SDK's examples);
      - an object with `run` (a runnable tool written by hand) is scanned without credit;
      - SDK tools classified by name (D28): `betaBashTool(ctx)`, `betaReadTool`, `betaWriteTool`,
        `betaEditTool`, `betaGlobTool`, `betaGrepTool`, `betaMemoryTool(handlers)`, and
        `betaAgentToolset20260401(ctx)`, which is the first six;
      - an instance (`new C(...)`, `await C.launch(...)`) of a class of the scanned code
        extending an SDK browser or computer toolset -> a node named by the SDK class, with the
        instance's class as its id. A `confirm` option is reported as `conditional_approval`;
      - `mcpTool(...)` / `mcpTools(...)` -> `external_toolset`;
      - an object with a literal built-in `type` -> a node `api:<type>` (D29); `mcp_toolset` /
        `mcp` are `external_toolset`; an object with neither `run` nor a built-in type is a
        schema with no function: reported as `client_implemented_tool`;
      - a tool imported from a package: a named node without a body.

Reported as Unresolved: tool lists that cannot be read, runner options that are not a literal, a
tool value this parser cannot read.
"""

from __future__ import annotations

from agent_boundary_scan.extraction.typescript.agents import (
    api,
    callee,
    external,
    first,
    object_value,
    returned_values,
    scan_tool,
    variable_name,
)
from agent_boundary_scan.extraction.typescript.ai_sdk import _enclosing_function
from agent_boundary_scan.extraction.typescript.mcp_server import _gap, _gap_site, _string, _value
from agent_boundary_scan.extraction.typescript.source import (
    JsModule,
    arguments,
    line_of,
    object_entries,
    text,
    unwrap,
    walk,
)
from agent_boundary_scan.ir import (
    Edge,
    EdgeKind,
    ExtractionResult,
    Language,
    Node,
    NodeKind,
    Provenance,
)

MARKERS = (b"@anthropic-ai/sdk", b'"openai', b"'openai")
_ORIGIN = "sdk_runner"
_ANTHROPIC = "@anthropic-ai/sdk"
_OPENAI = "openai"
_RUNNERS = {"toolRunner": _ANTHROPIC, "runTools": _OPENAI}
_VALIDATING = frozenset({"betaZodTool", "betaStandardSchemaTool"})
_FACTORY_TOOLS = (
    "betaBashTool", "betaReadTool", "betaWriteTool", "betaEditTool", "betaGlobTool",
    "betaGrepTool",
)
_NAMED_TOOLS = frozenset({*_FACTORY_TOOLS, "betaMemoryTool"})
_TOOLSETS = {"betaAgentToolset20260401": _FACTORY_TOOLS}
_MCP_HELPERS = frozenset({"mcpTool", "mcpTools"})
# Calls (or, for `ParsingToolFunction`, a class) taking {name, function or run, schema}.
_HELPERS = frozenset({
    "betaZodTool", "betaStandardSchemaTool", "betaTool", "zodFunction", "ParsingToolFunction",
})
_TOOLSET_CLASSES = frozenset({
    "BetaAbstractBrowserToolset20260801", "BetaAbstractComputerToolset20260801",
})
_EXTERNAL_TYPES = frozenset({"mcp_toolset", "mcp"})
_MAX_DEPTH = 8


def _of(package: str, sdk: str) -> bool:
    return package == sdk or package.startswith(sdk + "/") or package.startswith(sdk + ".")


def parse_sdk_runners(module: JsModule, result: ExtractionResult) -> bool:
    """Add the tool runners one file defines. Returns whether it has one: importing either SDK
    is far too common (any app calling a model) to claim a file for syntax and alias reports."""
    sdks = {sdk for sdk in (_ANTHROPIC, _OPENAI) if any(_of(s, sdk) for s in module.sources)}
    if not sdks:
        return False
    return _Parser(module, result, sdks).run()


class _Parser:
    def __init__(self, module: JsModule, result: ExtractionResult, sdks: set[str]) -> None:
        self.module = module
        self.result = result
        self.path = module.path
        self.sdks = sdks
        self.taken = {n.id for n in result.nodes}  # ids other parsers already used in this file
        self.tools: dict[tuple[str, int, str], str] = {}  # (file, definition start, name) -> id

    def run(self) -> bool:
        found = False
        for node in walk(self.module.root):
            method = _runner_method(node)
            if method is not None and _RUNNERS[method] in self.sdks:
                self._runner(node, method)
                found = True
        return found

    # ----------------------------------------------------------------- agents

    def _runner(self, call, method: str) -> None:
        # The options object: the first argument, or after the session id for
        # `sessions.events.toolRunner(sessionID, opts)`.
        configs = [c for c in (object_value(self.module, a) for a in arguments(call)) if c]
        config = next((c for c in configs if "tools" in object_entries(c[1])[0]), None)
        if config is None:
            if not configs or any(object_entries(c[1])[1] for c in configs):
                detail = ("runner options spread from elsewhere" if configs
                          else "runner options are not a literal object")
                self.result.unresolved.append(_gap("dynamic_tool_list", call, self.module, detail))
            return  # no tools: nothing to delegate to
        owner, value = config
        entries = object_entries(value)[0]
        name = _enclosing_function(call) or f"{method}@{line_of(call)}"
        agent_id = name if name not in self.taken else f"{name}@{line_of(call)}"
        self.taken.add(agent_id)
        self.result.nodes.append(Node(
            id=agent_id, kind=NodeKind.AGENT, name=agent_id, name_is_locator=True,
            provenance=Provenance(origin=_ORIGIN, file=str(self.path), line=line_of(call)),
            language=Language.JAVASCRIPT,
        ))
        for element_module, element in self._elements(owner, entries["tools"], call):
            for tool_id in self._tool(element_module, element):
                self.result.edges.append(
                    Edge(source=agent_id, target=tool_id, kind=EdgeKind.DELEGATION)
                )

    # ----------------------------------------------------------------- tools

    def _elements(self, module: JsModule, expr, at, depth: int = 0) -> list:
        """(module, element) of a tool list: arrays, spreads, constants across files, what a
        function of the scanned code returns (D23); a toolset call is kept whole."""
        owner, value = _value(module, expr)
        if value is not None and _kept_whole(owner, value):
            return [(owner, value)]
        returned = returned_values(owner, value) if value is not None else None
        if returned and depth <= _MAX_DEPTH:
            out = []
            for m, e in returned:
                out += self._elements(m, e, at, depth + 1)
            return out
        if value is None or value.type != "array" or depth > _MAX_DEPTH:
            detail = " ".join(text(expr).split())[:120]
            site = _gap_site(self.module, at, expr)
            self.result.unresolved.append(_gap("dynamic_tool_list", site, self.module, detail))
            return []
        out = []
        for element in value.named_children:
            if element.type == "comment":
                continue
            if element.type == "spread_element":
                out += self._elements(owner, element.named_children[0], at, depth + 1)
            else:
                out.append((owner, element))
        return out

    def _tool(self, module: JsModule, element) -> list[str]:
        """The tool ids one element of `tools` stands for (several for a toolset)."""
        hint = text(unwrap(element)) if unwrap(element).type == "identifier" else None
        owner, value = _value(module, element)
        if value is None:
            owner, value = module, unwrap(element)
        returned = returned_values(owner, value)
        if returned is not None and _sdk_call(owner, value) is None and (
            _class_of(owner, value) is None
        ):  # D23: a function of the scanned code returning the tool
            if len(returned) != 1:
                detail = f"{text(element)[:80]}: {len(returned)} possible return values"
                self.result.unresolved.append(
                    _gap("dynamic_tool_ref", element, self.module, detail)
                )
                return []
            owner, value = _value(*returned[0])
            if value is None:
                owner, value = returned[0]
        hint = hint or variable_name(value)
        if value.type == "object":
            return self._object_tool(owner, value, hint)
        if value.type in ("call_expression", "new_expression"):
            return self._call_tool(owner, value, hint, element)
        if value.type in ("identifier", "shorthand_property_identifier", "member_expression"):
            root = value
            while root.type == "member_expression":
                root = root.child_by_field_name("object")
            binding = owner.lookup(text(root), root) if root.type == "identifier" else None
            if binding is None or binding.kind in ("import", "param"):
                return [self._named(owner, value, text(value))]
        detail = " ".join(text(element).split())[:120]
        self.result.unresolved.append(_gap("dynamic_tool_ref", element, self.module, detail))
        return []

    def _call_tool(self, module: JsModule, value, hint: str | None, element) -> list[str]:
        sdk_call = _sdk_call(module, value)
        if sdk_call is not None:
            sdk, attr = sdk_call
            if attr in _HELPERS:
                return self._helper_tool(module, value, attr, hint)
            if attr in _NAMED_TOOLS:
                return [self._named(module, value, attr)]
            if attr in _TOOLSETS:
                return [self._named(module, value, tool, key=tool) for tool in _TOOLSETS[attr]]
            if attr in _MCP_HELPERS:
                self._external(value)
                return []
        found = _class_of(module, value)
        if found is not None:
            class_name, base = found
            if base is not None:
                self._confirm(module, value, class_name)
                return [self._named(module, value, base, tool_id=class_name)]
        package = api(module, callee(value))[0]
        if external(package) and sdk_call is None:  # a tool from another package: no body
            return [self._named(module, value, hint or api(module, callee(value))[1])]
        detail = " ".join(text(element).split())[:120]
        self.result.unresolved.append(_gap("dynamic_tool_ref", element, self.module, detail))
        return []

    def _helper_tool(self, module: JsModule, call, attr: str, hint: str | None) -> list[str]:
        """`betaZodTool` / `betaStandardSchemaTool` / `betaTool` / `zodFunction` options."""
        options = object_value(module, first(call))
        if options is None:
            detail = " ".join(text(call).split())[:120]
            self.result.unresolved.append(_gap("dynamic_tool_ref", call, self.module, detail))
            return []
        owner, value = options
        entries = object_entries(value)[0]
        body_key = "function" if attr in ("zodFunction", "ParsingToolFunction") else "run"
        schema_key = "parameters" if attr == "zodFunction" else "inputSchema"
        validated = attr in _VALIDATING or attr == "zodFunction"
        return self._scanned(module, call, owner, entries, hint, body_key,
                             schema_key if validated else None)

    def _object_tool(self, module: JsModule, value, hint: str | None) -> list[str]:
        """A tool written as an object: OpenAI `{type: "function", function: {...}}`, a runnable
        tool with `run`, or a built-in API tool type (D29)."""
        entries, spreads = object_entries(value)
        kind = _string(module, entries["type"]) if "type" in entries else None
        if kind == "function" and "function" in entries:
            inner = object_value(module, entries["function"])
            if inner is not None:
                fields = object_entries(inner[1])[0]
                return self._scanned(module, value, inner[0], fields, hint, "function", None)
        if "run" in entries:
            return self._scanned(module, value, module, entries, hint, "run", None)
        if kind in _EXTERNAL_TYPES:
            self._external(value)
            return []
        if kind not in (None, "custom", "function"):
            name = f"api:{kind}"
            return [self._named(module, value, name)]
        label = _string(module, entries["name"]) if "name" in entries else None
        if spreads:  # the function may come in through the spread
            detail = f"{label or hint or 'tool'}: built from a spread"
            self.result.unresolved.append(_gap("dynamic_tool_ref", value, module, detail))
            return []
        self.result.unresolved.append(_gap(
            "client_implemented_tool", value, module,
            f"{label or hint or 'tool'}: a schema with no function",
        ))
        return []

    def _scanned(self, module: JsModule, at, owner: JsModule, entries: dict, hint: str | None,
                 body_key: str, schema_key: str | None) -> list[str]:
        """A tool whose function is in the scanned code: its body is scanned."""
        name = (_string(owner, entries["name"]) if "name" in entries else None) or (
            text(unwrap(entries[body_key])) if body_key in entries
            and unwrap(entries[body_key]).type == "identifier" else None
        ) or hint or f"tool@{line_of(at)}"
        tool_id, created = self._new_id(module, at, name)
        if not created:
            return [tool_id]
        body = entries.get(body_key)
        if body is None:
            self.result.unresolved.append(_gap("unresolved_handler", at, module, tool_id))
        schema = None
        if schema_key is not None and schema_key in entries:
            schema = _value(owner, entries[schema_key])
            if schema[1] is None:
                schema = None
        node, _, _ = scan_tool(
            self.result, name=tool_id, origin=_ORIGIN, module=module, at=at,
            body_module=owner, body=body, schema=schema,
        )
        self.result.nodes.append(node)
        return [tool_id]

    def _new_id(self, module: JsModule, at, name: str) -> tuple[str, bool]:
        """(id, created) for the tool `name` defined at `at`: one definition is one node."""
        key = (str(module.path), at.start_byte, name)
        if key in self.tools:
            return self.tools[key], False
        tool_id = name if name not in self.taken else f"{name}@{line_of(at)}"
        self.taken.add(tool_id)
        self.tools[key] = tool_id
        return tool_id, True

    def _named(self, module: JsModule, at, name: str, key: str | None = None,
               tool_id: str | None = None) -> str:
        """A tool without a body in the scanned code; `name` is what classification reads."""
        node_id, created = self._new_id(module, at, key or tool_id or name)
        if created:
            self.result.nodes.append(Node(
                id=node_id, kind=NodeKind.TOOL, name=name,
                provenance=Provenance(origin=_ORIGIN, file=str(module.path), line=line_of(at)),
                language=Language.JAVASCRIPT,
            ))
        return node_id

    def _external(self, at) -> None:
        detail = " ".join(text(at).split())[:120]
        self.result.unresolved.append(_gap("external_toolset", at, self.module, detail))

    def _confirm(self, module: JsModule, call, tool_id: str) -> None:
        """A toolset's `confirm` callback asks (or not) at run time (D19)."""
        options = object_value(module, first(call)) if first(call) is not None else None
        if options is not None and "confirm" in object_entries(options[1])[0]:
            self.result.unresolved.append(_gap(
                "conditional_approval", call, module, f"{tool_id}: confirm decided at run time"
            ))


# --------------------------------------------------------------------------- helpers


def _runner_method(node) -> str | None:
    """`toolRunner` / `runTools` for a call `<anything>.toolRunner(...)`."""
    if node.type != "call_expression":
        return None
    function = unwrap(node.child_by_field_name("function"))
    if function is None or function.type != "member_expression":
        return None
    method = text(function.child_by_field_name("property"))
    return method if method in _RUNNERS else None


def _sdk_call(module: JsModule, value) -> tuple[str, str] | None:
    """(SDK, export) for a call of an Anthropic or OpenAI SDK helper, or `new` of its class."""
    if value.type not in ("call_expression", "new_expression"):
        return None
    package, attr = api(module, callee(value))
    for sdk in (_ANTHROPIC, _OPENAI):
        if _of(package, sdk):
            return sdk, attr
    return None


def _kept_whole(module: JsModule, value) -> bool:
    """A spread SDK call standing for several tools: a toolset, or MCP tools."""
    found = _sdk_call(module, value)
    return found is not None and (found[1] in _TOOLSETS or found[1] in _MCP_HELPERS)


def _class_of(module: JsModule, value) -> tuple[str, str | None] | None:
    """(class name, SDK toolset class it extends or None) for `new C(...)` / `C.make(...)` where
    `C` is a class of the scanned code; None otherwise."""
    function = unwrap(callee(value))
    if function is None:
        return None
    if value.type == "call_expression":
        if function.type != "member_expression":
            return None
        function = unwrap(function.child_by_field_name("object"))
    if function is None or function.type != "identifier":
        return None
    binding = module.lookup(text(function), function)
    if binding is None or binding.kind != "class":
        return None
    return text(function), _toolset_base(binding.module, binding.node, 0)


def _toolset_base(module: JsModule, classdef, depth: int) -> str | None:
    """The SDK toolset class a class extends, directly or through classes of the scanned code."""
    if classdef is None or depth > _MAX_DEPTH:
        return None
    heritage = next((c for c in classdef.named_children if c.type == "class_heritage"), None)
    clause = next((c for c in heritage.named_children if c.type == "extends_clause"), None) \
        if heritage is not None else None
    parent = clause.named_children[0] if clause is not None and clause.named_children else None
    if parent is None:
        return None
    package, attr = api(module, parent)
    if _of(package, _ANTHROPIC) and attr in _TOOLSET_CLASSES:
        return attr
    if parent.type == "identifier":
        binding = module.lookup(text(parent), parent)
        if binding is not None and binding.kind == "class":
            return _toolset_base(binding.module, binding.node, depth + 1)
    return None
