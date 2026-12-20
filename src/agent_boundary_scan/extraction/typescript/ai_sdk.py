"""Vercel AI SDK parser (roadmap Phase 4b; decisions D19, D20, D21).

Verified against the published packages (source read, not executed): ai 7.1.1 (with
@ai-sdk/provider-utils 5.0.88), and ai 5.0.296 / 4.3.19 for the older spellings. Emits the same IR
as the other agent parsers, so the rules do not change.

Resolved, in a file importing `ai` (or `@ai-sdk/*`; names are matched through the imports):
  - agents: every `generateText({tools})` / `streamText({tools})` call and every
    `new ToolLoopAgent({tools})` / `new Experimental_Agent({tools})` -> an AGENT node with a
    DELEGATION edge to each tool. Named per D21: an agent object by its variable; a call by the
    nearest named function around it (a route's `POST`); otherwise `<factory>@<line>`. A second
    agent with the same name in one file gets `@<line>` appended rather than merging the two. A
    name taken from the surroundings only locates the agent (`name_is_locator`): it is not read
    for capability keywords;
  - tools: the keys of the `tools` object (followed through constants, spreads and imports) name
    them; each value is `tool({...})` / `dynamicTool({...})`, a plain `{inputSchema, execute}`
    object, a provider tool (`anthropic.tools.bash_20250124({execute})`; its `execute` is scanned,
    its schema is the provider's and not read) or an imported tool (named, no body). `execute` is
    scanned like an MCP handler; `inputSchema` (v5+) or `parameters` (v4) counts as for MCP tools
    (D13 relaxed, D20): the SDK validates input before `execute` runs (`doParseToolCall`, which
    throws `InvalidToolInputError`). A tool without `execute` runs in the client (`onToolCall`):
    reported as `client_implemented_tool`;
  - D20: a tool named in `experimental_refineToolInput` gets no schema credit (the input is
    rewritten after validation); a refinement table that cannot be read voids the credit of every
    tool in the file;
  - human approval (D19), resolved per agent as the SDK does at run time (`resolveToolApproval`):
    the call's `toolApproval` entry for the tool wins, else the tool's own `needsApproval`. Only
    `"user-approval"` / `{type: "user-approval"}` / `needsApproval: true` count; a function at
    either level (or a `toolApproval` function, which decides for every tool) does not, and is
    reported as `conditional_approval`. A tool shared by several agents in the file counts as
    approved only if every one of them approves it;
  - an agent call inside a tool's `execute` (a tool that runs a sub-agent) -> DELEGATION from the
    tool to that agent;
  - D23: a tool or `tools` object given as a call to a function of the scanned code
    (`createDocument({session})`, `buildTools(ctx)`) is read through what the function returns;
    a tool needs exactly one returned definition. D24: a provider made in code
    (`const anthropic = createAnthropic(...)`) is still that package's provider.

Not followed, reported as Unresolved: tool lists computed at run time (`await mcp.tools()`), agent
options passed as a variable that cannot be read, a factory with several possible returns. Not
modeled:
`ai/rsc` `streamUI`, `useChat` client tools, schemas wrapped in `jsonSchema(...)` / `zodSchema(...)`
(no schema credit).
"""

from __future__ import annotations

from agent_boundary_scan.extraction.typescript.agents import (
    ALL,
    api,
    apply_tool_approvals,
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
    FUNCTION_TYPES,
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

MARKERS = (b'"ai"', b"'ai'", b"@ai-sdk/")
_ORIGIN = "ai_sdk"
_PACKAGES = frozenset({"ai", "@ai-sdk/provider-utils"})
_TOOL_FACTORIES = frozenset({"tool", "dynamicTool"})
_CALL_AGENTS = frozenset({"generateText", "streamText"})
_CLASS_AGENTS = frozenset({"ToolLoopAgent", "Experimental_Agent"})
_MAX_DEPTH = 8


def parse_ai_sdk(module: JsModule, result: ExtractionResult) -> bool:
    """Add the agents and tools one file defines. Returns whether it imports the AI SDK."""
    if not any(source == "ai" or source.startswith("@ai-sdk/") for source in module.sources):
        return False
    _Parser(module, result).run()
    return True


class _Parser:
    def __init__(self, module: JsModule, result: ExtractionResult) -> None:
        self.module = module
        self.result = result
        self.path = module.path
        self.taken = {n.id for n in result.nodes}  # ids other parsers already used in this file
        self.tools: dict[tuple, str] = {}  # (tool name, definition start, file) -> id
        self.tool_bodies: list[tuple[str, JsModule, object]] = []  # (tool id, module, function)
        self.needs: dict[str, bool | None] = {}  # tool id -> its own needsApproval verdict
        self.refined: set[str] = set()
        self.approvals: dict[tuple[str | None, str], set[str]] = {}

    def run(self) -> None:
        agents = [node for node in walk(self.module.root) if self._is_agent(node)]
        configs = [(call, object_value(self.module, first(call))) for call in agents]
        for _, config in configs:
            if config is not None:
                self._refinements(*config)
        agent_ids: list[tuple[str, object]] = []
        for call, config in configs:
            agent_id = self._agent(call, config)
            if agent_id is not None:
                agent_ids.append((agent_id, call))
        self._sub_agents(agent_ids)
        apply_tool_approvals(self.result, _ORIGIN, self.approvals)

    def _is_agent(self, node) -> bool:
        if node.type == "call_expression":
            names = _CALL_AGENTS
        elif node.type == "new_expression":
            names = _CLASS_AGENTS
        else:
            return False
        package, attr = api(self.module, callee(node))
        return package == "ai" and attr in names

    # ----------------------------------------------------------------- agents

    def _agent(self, call, config) -> str | None:
        if config is None:
            self.result.unresolved.append(_gap(
                "dynamic_tool_list", call, self.module, "agent options are not a literal object"
            ))
            return None
        owner, value = config
        entries, spreads = object_entries(value)
        tools = entries.get("tools")
        if tools is None:
            if spreads:  # the tools may come in through the spread
                self.result.unresolved.append(_gap(
                    "dynamic_tool_list", call, self.module, "agent options spread from elsewhere"
                ))
            return None  # a plain completion: no tools, nothing to delegate to
        agent_id = self._agent_name(call)
        self.taken.add(agent_id)
        self.result.nodes.append(Node(
            id=agent_id, kind=NodeKind.AGENT, name=agent_id,
            name_is_locator=call.type == "call_expression" or variable_name(call) is None,
            provenance=Provenance(origin=_ORIGIN, file=str(self.path), line=line_of(call)),
            language=Language.JAVASCRIPT,
        ))
        linked = self._link_tools(agent_id, owner, tools, call)
        approved = self._approved(owner, entries.get("toolApproval"), linked)
        self.approvals[(None, agent_id)] = approved
        return agent_id

    def _agent_name(self, call) -> str:
        """D21: the variable for an agent object; the nearest named enclosing function for a
        call; else `<factory>@<line>`. A name already taken in this file gets `@<line>`."""
        attr = api(self.module, callee(call))[1]
        name = variable_name(call) if call.type == "new_expression" else _enclosing_function(call)
        name = name or f"{attr}@{line_of(call)}"
        if name in self.taken:
            name = f"{name}@{line_of(call)}"
        return name

    def _refinements(self, module: JsModule, config) -> None:
        """D20: tools whose validated input `experimental_refineToolInput` rewrites."""
        refine = object_entries(config)[0].get("experimental_refineToolInput")
        if refine is None:
            return
        table = object_value(module, refine)
        entries, spreads = object_entries(table[1]) if table else ({}, [True])
        if spreads:
            self.refined.add(ALL)
        self.refined.update(entries)

    def _approved(self, module: JsModule, setting, tools: list[tuple[str, str]]) -> set[str]:
        """D19, as `resolveToolApproval` decides at run time: the call's `toolApproval` entry for a
        tool wins, else the tool's own `needsApproval`. Returns the tool ids that always ask."""
        table: dict[str, object] = {}
        if setting is not None:
            owner, value = _value(module, setting)
            entries, spreads = object_entries(value) if value is not None and (
                value.type == "object") else ({}, [True])
            if spreads:
                self.result.unresolved.append(_gap(
                    "conditional_approval", setting, self.module,
                    "toolApproval decided at run time or not a literal object",
                ))
                return set()
            table = {key: (owner, status) for key, status in entries.items()}
        approved: set[str] = set()
        for key, tool_id in tools:
            if key in table:
                verdict = _status(*table[key])
                if verdict is None:
                    self.result.unresolved.append(_gap(
                        "conditional_approval", table[key][1], self.module,
                        f"{key}: approval decided at run time",
                    ))
            else:
                verdict = self.needs.get(tool_id)
            if verdict is True:
                approved.add(tool_id)
        return approved

    def _sub_agents(self, agents: list[tuple[str, object]]) -> None:
        """A tool whose `execute` runs an agent delegates to it."""
        for agent_id, call in agents:
            owners = [
                (tool_id, function) for tool_id, module, function in self.tool_bodies
                if module.path == self.path
                and function.start_byte <= call.start_byte < function.end_byte
            ]
            if owners:  # the innermost tool body around the call
                tool_id = min(owners, key=lambda o: o[1].end_byte - o[1].start_byte)[0]
                self.result.edges.append(
                    Edge(source=tool_id, target=agent_id, kind=EdgeKind.DELEGATION)
                )

    # ----------------------------------------------------------------- tools

    def _link_tools(self, agent_id: str, module: JsModule, expr, at) -> list[tuple[str, str]]:
        linked = []
        for key, owner, element in self._entries(module, expr, at):
            tool_id = self._tool(key, owner, element)
            if tool_id is not None:
                linked.append((key, tool_id))
                self.result.edges.append(
                    Edge(source=agent_id, target=tool_id, kind=EdgeKind.DELEGATION)
                )
        return linked

    def _entries(self, module: JsModule, expr, at, depth: int = 0) -> list:
        """(tool name, module, value expression) of a `tools` object: literal keys, spreads and
        constants, across files."""
        owner, value = _value(module, expr)
        returned = returned_values(owner, value) if value is not None else None
        if returned and depth <= _MAX_DEPTH:  # D23: `tools: buildTools(ctx)`
            out = []
            for m, e in returned:
                out.extend(self._entries(m, e, at, depth + 1))
            return out
        if value is None or value.type != "object" or depth > _MAX_DEPTH:
            self.result.unresolved.append(_gap(
                "dynamic_tool_list", _gap_site(self.module, at, expr), self.module,
                " ".join(text(expr).split())[:120],
            ))
            return []
        entries, spreads = object_entries(value)
        out = []
        for spread in spreads:
            out.extend(self._entries(owner, spread, at, depth + 1))
        out.extend((key, owner, element) for key, element in entries.items())
        return out

    def _tool(self, key: str, module: JsModule, element) -> str | None:
        owner, value = _value(module, element)
        if value is None:
            value = unwrap(element)
        returned = returned_values(owner, value)
        if returned is not None and len(returned) != 1:  # D23: one tool needs one definition
            detail = f"{key}: {len(returned)} possible return values"
            self.result.unresolved.append(_gap("dynamic_tool_ref", element, self.module, detail))
            return None
        if returned:  # `createDocument({session})` returning `tool({...})`
            ret_owner, ret = returned[0]
            owner, value = _value(ret_owner, ret)
            if value is None:
                owner, value = ret_owner, ret
        spec = _tool_spec(owner, value)
        if spec is None:
            detail = f"{key}: {' '.join(text(element).split())}"[:120]
            self.result.unresolved.append(_gap("dynamic_tool_ref", element, self.module, detail))
            return None
        fields, kind = spec
        identity = (key, value.start_byte, str(owner.path))
        if identity in self.tools:
            return self.tools[identity]
        tool_id = key if key not in self.taken else f"{key}@{line_of(value)}"
        self.taken.add(tool_id)
        self.tools[identity] = tool_id

        entries = object_entries(fields[1])[0] if fields else {}
        body = entries.get("execute")
        if body is None and kind != "opaque":
            self.result.unresolved.append(_gap(
                "client_implemented_tool", value, owner,
                f"{key}: no execute; the application handles the call, not analyzed",
            ))
        schema_node = entries.get("inputSchema") or entries.get("parameters")
        schema = (fields[0], schema_node) if kind == "tool" and schema_node is not None else None
        node, fn_owner, function = scan_tool(
            self.result, name=key, origin=_ORIGIN, module=owner, at=value,
            body_module=fields[0] if fields else owner, body=body, schema=schema,
            schema_credit=ALL not in self.refined and key not in self.refined,
        )
        node.id = tool_id
        self.result.nodes.append(node)
        if function is not None:
            self.tool_bodies.append((tool_id, fn_owner, function))
        needs = entries.get("needsApproval")
        verdict = False if needs is None else _status(fields[0], needs, tool_level=True)
        if verdict is None:
            self.result.unresolved.append(_gap(
                "conditional_approval", needs, owner,
                f"{key}: needsApproval decided at run time",
            ))
        self.needs[tool_id] = verdict
        return tool_id


# --------------------------------------------------------------------------- helpers


def _tool_spec(module: JsModule, value):
    """((module, options object) or None, kind) of a tool value, kind being "tool" (an AI SDK tool
    definition: its schema counts), "provider" (a provider tool: only `execute` is ours) or "opaque"
    (defined elsewhere, no body); None when it is not a tool this parser can read."""
    if value.type == "object":  # a tool written without the tool() helper
        return (module, value), "tool"
    if value.type == "call_expression":
        package, attr = api(module, callee(value))
        package = _created_by_package(module, callee(value)) or package  # D24
        options = object_value(module, first(value))
        if package in _PACKAGES and attr in _TOOL_FACTORIES:
            return (options, "tool") if options is not None else None
        if external(package):
            if options is not None and "execute" in object_entries(options[1])[0]:
                return options, "provider"
            return None, "opaque"
        return None
    if value.type in ("identifier", "shorthand_property_identifier", "member_expression"):
        root = value
        while root.type == "member_expression":
            root = root.child_by_field_name("object")
        binding = module.lookup(text(root), root) if root.type != "member_expression" else None
        if binding is None or binding.kind in ("import", "param"):
            return None, "opaque"
    return None


def _created_by_package(module: JsModule, function) -> str | None:
    """D24: the package that made the object a method is called on, when it was made in code:
    `const anthropic = createAnthropic(...)` -> `anthropic.tools.x()` is "@ai-sdk/anthropic"."""
    root = unwrap(function)
    while root is not None and root.type == "member_expression":
        root = root.child_by_field_name("object")
    if root is None or root is unwrap(function) or root.type != "identifier":
        return None
    binding = module.lookup(text(root), root)
    if binding is None or binding.kind != "value" or binding.node is None:
        return None
    made = unwrap(binding.node)
    if made.type not in ("call_expression", "new_expression"):
        return None
    package = api(binding.module, callee(made))[0]
    return package if external(package) else None


def _status(module: JsModule, setting, tool_level: bool = False) -> bool | None:
    """D19 for one approval setting: True (always asks a person), False (never), None (decided at
    run time, or not statically known)."""
    owner, value = _value(module, setting)
    if value is None:
        return None
    if tool_level and value.type in ("true", "false"):  # needsApproval
        return value.type == "true"
    word = _string(owner, value)
    if word is not None:
        return word == "user-approval"
    if value.type == "object":
        entries, spreads = object_entries(value)
        kind = _string(owner, entries["type"]) if "type" in entries else None
        return None if spreads or kind is None else kind == "user-approval"
    return None


def _enclosing_function(node) -> str | None:
    """The name of the nearest named function around a node: a declaration, a method, or a
    function assigned to a variable (`export const POST = async () => ...`)."""
    parent = node.parent
    while parent is not None:
        if parent.type in FUNCTION_TYPES:
            name = parent.child_by_field_name("name")
            if name is not None:
                return text(name)
            assigned = variable_name(parent)
            if assigned is not None:
                return assigned
        parent = parent.parent
    return None
