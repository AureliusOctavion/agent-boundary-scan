"""OpenAI Agents JS parser (roadmap Phase 4c; decisions D19-D21, D23, D25-D27).

Verified against the published packages (source read, not executed): @openai/agents 0.23.1, with
@openai/agents-core and @openai/agents-openai 0.23.1. Emits the same IR as the Python OpenAI
Agents parser, so the rules do not change.

Resolved, in a file importing `@openai/agents` (or `@openai/agents-*`, `@openai/agents/realtime`,
`@openai/agents/sandbox`; names are matched through the imports):
  - agents: `new Agent({...})`, `Agent.create({...})`, `new RealtimeAgent({...})` and
    `new SandboxAgent({...})` -> an AGENT node, named by its variable (D21), else
    `<class>@<line>`; its display name is the `name` option when it is a literal;
  - `tools: [...]` (constants, spreads, imports, D23 factories) -> DELEGATION to each tool:
      - `tool({name, parameters, execute})`: `execute` is scanned like an MCP handler. A zod
        `parameters` is validated before `execute` runs (`getSchemaAndParserFromInputType`), so it
        counts as for MCP tools (D13 relaxed, D20); a plain JSON-schema object is only
        `JSON.parse`d and gets no credit. Without `name` the tool takes its variable's name;
      - `other.asTool({toolName})` -> a TOOL node (`toolName`, else `<agent>.asTool`) that
        delegates to that agent, so the sub-agent's tools are reachable (D27);
      - built-in tools (`webSearchTool()`, `codeInterpreterTool()`, `shellTool({...})`, ...) ->
        a TOOL node named after the factory, classified by tool class (D25);
      - `hostedMcpTool(...)` -> `external_toolset`: its tools are not analyzed (D25);
      - a tool imported from a package -> a named node without a body;
  - `handoffs: [b, handoff(c, {...})]`, `x.handoffs = [...]` and `x.handoffs.push(...)` -> CALL
    edges, as in Python; an agent in another file is followed there;
  - `mcpServers: [...]` -> `external_toolset`;
  - SandboxAgent `capabilities: [shell(), filesystem()]` -> TOOL nodes `sandboxShell` /
    `sandboxFilesystem` (D25); other capabilities add no tools. `Capabilities.default()`, and an
    agent without `capabilities`, get the SDK's default set (filesystem, shell, compaction);
  - human approval (D19): `needsApproval: true` on a tool, `asTool`, `shellTool`,
    `applyPatchTool` or `computerTool`; a function is reported as `conditional_approval`;
  - tool guardrails (`inputGuardrails` / `outputGuardrails` on `tool()`) make the tool a
    boundary. Agent-level guardrails do not (D26): they run on the first agent's user input and
    on the final answer, never on a tool result.

Not followed, reported as Unresolved: tool lists and handoffs that are not literals, agent options
passed as a variable that cannot be read. Not modeled: `agent.clone({...})`, run-level
`Runner({inputGuardrails})`, tools added at run time.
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
from agent_boundary_scan.extraction.typescript.mcp_server import _gap, _gap_site, _string, _value
from agent_boundary_scan.extraction.typescript.source import (
    JsModule,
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

MARKERS = (b"@openai/agents",)
_ORIGIN = "openai_agents"
_AGENT_CLASSES = frozenset({"Agent", "RealtimeAgent", "SandboxAgent"})
_HOSTED_TOOLS = frozenset({
    "webSearchTool", "fileSearchTool", "codeInterpreterTool", "imageGenerationTool",
    "computerTool", "shellTool", "applyPatchTool",
})
_SANDBOX_CAPABILITIES = {"shell": "sandboxShell", "filesystem": "sandboxFilesystem"}
_MAX_DEPTH = 8


def _ours(package: str) -> bool:
    return package.startswith("@openai/agents")


def parse_openai_agents(module: JsModule, result: ExtractionResult) -> bool:
    """Add the agents and tools one file defines. Returns whether it imports the SDK."""
    if not any(_ours(source) for source in module.sources):
        return False
    _Parser(module, result).run()
    return True


class _Parser:
    def __init__(self, module: JsModule, result: ExtractionResult) -> None:
        self.module = module
        self.result = result
        self.path = module.path
        self.taken = {n.id for n in result.nodes}  # ids other parsers already used in this file
        self.agents: dict[tuple[str, int], str] = {}  # (file, definition start) -> id
        self.tools: dict[tuple[str, int], str] = {}

    def run(self) -> None:
        for node in walk(self.module.root):
            if _is_agent(self.module, node):
                self._agent(self.module, node)
        for node in walk(self.module.root):
            self._handoff_update(node)

    # ----------------------------------------------------------------- agents

    def _agent(self, module: JsModule, expr) -> str:
        key = (str(module.path), expr.start_byte)
        if key in self.agents:
            return self.agents[key]
        variable = variable_name(expr)
        agent_id = variable or f"{_agent_class(module, expr)}@{line_of(expr)}"
        if agent_id in self.taken:
            agent_id = f"{agent_id}@{line_of(expr)}"
        self.taken.add(agent_id)
        self.agents[key] = agent_id  # before following handoffs: agents may hand off in a cycle

        config = object_value(module, first(expr))
        entries, spreads = object_entries(config[1]) if config is not None else ({}, [])
        display = _string(config[0], entries["name"]) if "name" in entries else None
        self.result.nodes.append(Node(
            id=agent_id, kind=NodeKind.AGENT, name=display or agent_id,
            name_is_locator=display is None and variable is None,
            provenance=Provenance(origin=_ORIGIN, file=str(module.path), line=line_of(expr)),
            language=Language.JAVASCRIPT,
        ))
        if config is None or spreads:
            detail = ("agent options are not a literal object" if config is None
                      else "agent options spread from elsewhere")
            self.result.unresolved.append(_gap("dynamic_tool_list", expr, module, detail))
            if config is None:
                return agent_id
        owner = config[0]
        if "tools" in entries:
            for element_module, element in self._elements(owner, entries["tools"], expr):
                tool_id = self._tool(element_module, element)
                if tool_id is not None:
                    self._delegate(agent_id, tool_id)
        if "handoffs" in entries:
            self._handoffs(agent_id, owner, entries["handoffs"], expr)
        if "mcpServers" in entries:
            self._external(owner, entries["mcpServers"], expr)
        if "capabilities" in entries:
            self._capabilities(agent_id, owner, entries["capabilities"], expr)
        elif _agent_class(module, expr) == "SandboxAgent" and not spreads:
            self._default_capabilities(agent_id, module, expr)  # the SDK's default set
        return agent_id

    def _agent_ref(self, module: JsModule, expr) -> str | None:
        """The agent an expression names (a variable, an import, a D23 factory), or None."""
        owner, value = _value(module, expr)
        if value is None:
            return None
        returned = returned_values(owner, value)
        if returned is not None:
            if len(returned) != 1:
                return None
            owner, value = _value(*returned[0])
            if value is None:
                return None
        if _is_agent(owner, value):
            return self._agent(owner, value)
        return None

    def _handoffs(self, agent_id: str, module: JsModule, expr, at) -> None:
        for element_module, element in self._elements(module, expr, at, kind="dynamic_handoffs"):
            self._handoff(agent_id, element_module, element)

    def _handoff(self, agent_id: str, module: JsModule, element) -> None:
        owner, value = _value(module, element)
        target = value if value is not None else unwrap(element)
        if target.type == "call_expression":  # handoff(agent, {...})
            package, attr = api(owner, callee(target))
            if _ours(package) and attr == "handoff" and first(target) is not None:
                owner, target = owner, first(target)
        target_id = self._agent_ref(owner, target)
        if target_id is None:
            detail = " ".join(text(element).split())[:120]
            self.result.unresolved.append(_gap("dynamic_handoff", element, self.module, detail))
            return
        self.result.edges.append(Edge(source=agent_id, target=target_id, kind=EdgeKind.CALL))

    def _handoff_update(self, node) -> None:
        """`x.handoffs = [...]` and `x.handoffs.push(a, b)`: handoffs set after construction (the
        usual way to close a cycle between two agents)."""
        if node.type == "assignment_expression":
            left = unwrap(node.child_by_field_name("left"))
            if left is None or left.type != "member_expression":
                return
            if text(left.child_by_field_name("property")) != "handoffs":
                return
            agent_id = self._agent_ref(self.module, left.child_by_field_name("object"))
            if agent_id is not None:
                self._handoffs(agent_id, self.module, node.child_by_field_name("right"), node)
        elif node.type == "call_expression":
            function = unwrap(node.child_by_field_name("function"))
            if function is None or function.type != "member_expression":
                return
            if text(function.child_by_field_name("property")) != "push":
                return
            holder = unwrap(function.child_by_field_name("object"))
            if holder.type != "member_expression" or (
                text(holder.child_by_field_name("property")) != "handoffs"
            ):
                return
            agent_id = self._agent_ref(self.module, holder.child_by_field_name("object"))
            if agent_id is not None:
                arguments = node.child_by_field_name("arguments")
                for argument in arguments.named_children if arguments is not None else []:
                    if argument.type != "comment":
                        self._handoff(agent_id, self.module, argument)

    def _external(self, module: JsModule, expr, at) -> None:
        """MCP servers supply tools this scan cannot see (D25)."""
        owner, value = _value(module, expr)
        elements = ([e for e in value.named_children if e.type != "comment"]
                    if value is not None and value.type == "array" else [expr])
        for element in elements:
            detail = " ".join(text(element).split())[:120]
            self.result.unresolved.append(_gap("external_toolset", at, self.module, detail))

    def _capabilities(self, agent_id: str, module: JsModule, expr, at, depth: int = 0) -> None:
        """SandboxAgent `capabilities`: `shell()` and `filesystem()` are tools (D25), and so is
        `Capabilities.default()`, which is `[filesystem(), shell(), compaction()]` (also what an
        agent without `capabilities` gets)."""
        owner, value = _value(module, expr)
        if value is not None and _is_default_capabilities(owner, value):
            self._default_capabilities(agent_id, owner, value)
            return
        if value is None or value.type != "array" or depth > _MAX_DEPTH:
            detail = " ".join(text(expr).split())[:120]
            site = _gap_site(self.module, at, expr)
            self.result.unresolved.append(_gap("dynamic_tool_list", site, self.module, detail))
            return
        for element in value.named_children:
            if element.type == "spread_element":
                self._capabilities(agent_id, owner, element.named_children[0], at, depth + 1)
                continue
            element_owner, element_value = _value(owner, element)
            if element_value is None or element_value.type != "call_expression":
                continue
            package, attr = api(element_owner, callee(element_value))
            if _ours(package) and attr in _SANDBOX_CAPABILITIES:
                tool_id = self._named_tool(element_owner, element_value,
                                           _SANDBOX_CAPABILITIES[attr])
                self._delegate(agent_id, tool_id)

    def _default_capabilities(self, agent_id: str, module: JsModule, at) -> None:
        for name in ("sandboxFilesystem", "sandboxShell"):
            key = (f"{module.path}#{name}", at.start_byte)  # one node per capability and site
            if key not in self.tools:
                tool_id = name if name not in self.taken else f"{name}@{line_of(at)}"
                self.taken.add(tool_id)
                self.tools[key] = tool_id
                self.result.nodes.append(Node(
                    id=tool_id, kind=NodeKind.TOOL, name=name,
                    provenance=Provenance(origin=_ORIGIN, file=str(module.path),
                                          line=line_of(at)),
                    language=Language.JAVASCRIPT,
                ))
            self._delegate(agent_id, self.tools[key])

    def _delegate(self, source: str, target: str) -> None:
        self.result.edges.append(Edge(source=source, target=target, kind=EdgeKind.DELEGATION))

    # ----------------------------------------------------------------- tools

    def _elements(self, module: JsModule, expr, at, depth: int = 0,
                  kind: str = "dynamic_tool_list") -> list:
        """(module, element) of a list: literal arrays, spreads and constants across files, and
        what a function of the scanned code returns (D23)."""
        owner, value = _value(module, expr)
        returned = returned_values(owner, value) if value is not None else None
        if returned and depth <= _MAX_DEPTH:
            out = []
            for m, e in returned:
                out += self._elements(m, e, at, depth + 1, kind)
            return out
        if value is None or value.type != "array" or depth > _MAX_DEPTH:
            detail = " ".join(text(expr).split())[:120]
            site = _gap_site(self.module, at, expr)
            self.result.unresolved.append(_gap(kind, site, self.module, detail))
            return []
        out = []
        for element in value.named_children:
            if element.type == "comment":
                continue
            if element.type == "spread_element":
                out += self._elements(owner, element.named_children[0], at, depth + 1, kind)
            else:
                out.append((owner, element))
        return out

    def _tool(self, module: JsModule, element) -> str | None:
        hint = text(unwrap(element)) if unwrap(element).type == "identifier" else None
        owner, value = _value(module, element)
        if value is None:
            owner, value = module, unwrap(element)
        returned = returned_values(owner, value)
        if returned is not None:  # D23: a function of the scanned code returning the tool
            if len(returned) != 1:
                detail = f"{text(element)[:80]}: {len(returned)} possible return values"
                self.result.unresolved.append(
                    _gap("dynamic_tool_ref", element, self.module, detail)
                )
                return None
            owner, value = _value(*returned[0])
            if value is None:
                owner, value = returned[0]
        hint = hint or variable_name(value)
        if value.type == "call_expression":
            package, attr = api(owner, callee(value))
            if _ours(package):
                if attr == "tool":
                    return self._function_tool(owner, value, hint)
                if attr in _HOSTED_TOOLS:
                    return self._named_tool(owner, value, attr)
                if attr == "hostedMcpTool":
                    self._external(owner, value, value)
                    return None
            if attr == "asTool":
                return self._as_tool(owner, value)
            if external(package):  # a tool from another package: named, no body
                return self._named_tool(owner, value, hint or attr)
        elif value.type in ("identifier", "shorthand_property_identifier", "member_expression"):
            root = value
            while root.type == "member_expression":
                root = root.child_by_field_name("object")
            binding = owner.lookup(text(root), root) if root.type == "identifier" else None
            if binding is None or binding.kind in ("import", "param"):
                return self._named_tool(owner, value, text(value))
        detail = " ".join(text(element).split())[:120]
        self.result.unresolved.append(_gap("dynamic_tool_ref", element, self.module, detail))
        return None

    def _new_tool_id(self, module: JsModule, at, name: str) -> tuple[str, bool]:
        """(id, created) for the tool defined at `at`: the same definition is one node."""
        key = (str(module.path), at.start_byte)
        if key in self.tools:
            return self.tools[key], False
        tool_id = name if name not in self.taken else f"{name}@{line_of(at)}"
        self.taken.add(tool_id)
        self.tools[key] = tool_id
        return tool_id, True

    def _named_tool(self, module: JsModule, at, name: str) -> str:
        """A tool without a body in the scanned code: a built-in, a sandbox capability, a
        package's tool. Its name is what classification reads (D25)."""
        tool_id, created = self._new_tool_id(module, at, name)
        if created:
            self.result.nodes.append(Node(
                id=tool_id, kind=NodeKind.TOOL, name=name,
                provenance=Provenance(origin=_ORIGIN, file=str(module.path), line=line_of(at)),
                language=Language.JAVASCRIPT,
                is_interrupt_point=self._approval(module, at, tool_id),
            ))
        return tool_id

    def _function_tool(self, module: JsModule, call, hint: str | None) -> str | None:
        options = object_value(module, first(call))
        if options is None:
            detail = " ".join(text(call).split())[:120]
            self.result.unresolved.append(_gap("dynamic_tool_ref", call, self.module, detail))
            return None
        owner, value = options
        entries = object_entries(value)[0]
        name = (_string(owner, entries["name"]) if "name" in entries else None) or hint
        tool_id, created = self._new_tool_id(module, call, name or f"tool@{line_of(call)}")
        if not created:
            return tool_id
        body = entries.get("execute")
        if body is None:
            self.result.unresolved.append(_gap("unresolved_handler", call, module, tool_id))
        schema = None
        if "parameters" in entries:  # D20: only a zod schema is validated before `execute` runs
            schema_owner, schema_value = _value(owner, entries["parameters"])
            if schema_value is not None and schema_value.type != "object":
                schema = (schema_owner, schema_value)
        node, _, _ = scan_tool(
            self.result, name=tool_id, origin=_ORIGIN, module=module, at=call,
            body_module=owner, body=body, schema=schema,
        )
        node.has_sdk_guardrail = any(
            _non_empty_array(owner, entries.get(k)) for k in ("inputGuardrails", "outputGuardrails")
        )
        node.is_interrupt_point = self._approval(module, call, tool_id)
        self.result.nodes.append(node)
        return tool_id

    def _as_tool(self, module: JsModule, call) -> str | None:
        """D27: `agent.asTool({toolName})` -> a tool that runs the agent."""
        function = unwrap(call.child_by_field_name("function"))
        agent_id = self._agent_ref(module, function.child_by_field_name("object"))
        if agent_id is None:
            detail = " ".join(text(call).split())[:120]
            self.result.unresolved.append(_gap("dynamic_tool_ref", call, self.module, detail))
            return None
        options = object_value(module, first(call))
        entries = object_entries(options[1])[0] if options is not None else {}
        name = _string(options[0], entries["toolName"]) if "toolName" in entries else None
        tool_id = self._named_tool(module, call, name or f"{agent_id}.asTool")
        self._delegate(tool_id, agent_id)
        return tool_id

    def _approval(self, module: JsModule, call, tool_id: str) -> bool:
        """D19: True only for a literal `needsApproval: true` in the call's options; a function
        (or anything else not a literal) is reported as `conditional_approval`."""
        if call.type != "call_expression" or first(call) is None:
            return False
        options = object_value(module, first(call))
        setting = object_entries(options[1])[0].get("needsApproval") if options else None
        if setting is None:
            return False
        _, value = _value(options[0], setting)
        if value is not None and value.type in ("true", "false"):
            return value.type == "true"
        self.result.unresolved.append(_gap(
            "conditional_approval", setting, module,
            f"{tool_id}: needsApproval decided at run time",
        ))
        return False


# --------------------------------------------------------------------------- helpers


def _is_agent(module: JsModule, node) -> bool:
    return _agent_class(module, node) is not None


def _agent_class(module: JsModule, node) -> str | None:
    """`Agent` / `RealtimeAgent` / `SandboxAgent` for `new X({...})` and `Agent.create({...})`."""
    if node.type == "new_expression":
        package, attr = api(module, callee(node))
        return attr if _ours(package) and attr in _AGENT_CLASSES else None
    if node.type == "call_expression":
        package, attr = api(module, callee(node))
        owner, _, cls = package.rpartition(".")
        if attr == "create" and _ours(owner) and cls in _AGENT_CLASSES:
            return cls
    return None


def _is_default_capabilities(module: JsModule, node) -> bool:
    if node.type != "call_expression":
        return False
    package, attr = api(module, callee(node))
    owner, _, holder = package.rpartition(".")
    return attr == "default" and holder == "Capabilities" and _ours(owner)


def _non_empty_array(module: JsModule, expr) -> bool:
    if expr is None:
        return False
    _, value = _value(module, expr)
    return value is not None and value.type == "array" and any(
        c.type != "comment" for c in value.named_children
    )
