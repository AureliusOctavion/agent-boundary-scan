"""LangGraph.js and LangChain JS parser (roadmap Phase 4a; decisions D19, D20).

Verified against the published packages (source read, not executed): @langchain/langgraph 1.7.7,
@langchain/core 1.5.2 and langchain 1.6.10. The TypeScript counterpart of `extraction.langgraph`,
emitting the same IR so the rules do not change.

Resolved, in a file importing `@langchain/langgraph` or `langchain` (names are matched through the
imports, so `tool` from another package is never taken for LangChain's):
  - `new StateGraph(...)` builders, on a variable or chained: `.addNode(name, action, {ends})`,
    `.addNode({a: fa, b: fb})`, `.addNode([[name, action], ...])`, `.addSequence(...)` (nodes and
    the edges between them), `.addEdge(start | [starts], end)`, `.addConditionalEdges(source,
    path, pathMap)` (object or array path map, or the `{source, path, pathMap}` form) and
    `.compile({interruptBefore, interruptAfter})`, `"*"` included -> AGENT nodes and CALL edges;
  - a node's function body: calls (helpers included, as for tools), `.bindTools([...])`,
    `new Command({goto})`, `new Send(node, ...)` and `interrupt()` (a human-in-the-loop pause);
  - tool wiring, AGENT -> TOOL DELEGATION edges: `new ToolNode([...])`, `createReactAgent({tools})`
    (@langchain/langgraph/prebuilt, deprecated but common) and `createAgent({tools, middleware})`
    (langchain), as a node action, on a variable, or standing alone as the whole app;
  - tools: `tool(fn, {name, schema})`, `new DynamicStructuredTool({name, func, schema})` /
    `new DynamicTool(...)`, a scanned class with a `_call` method, and third-party tools (named by
    their `name` option or class, no body). LangChain's headless `tool({name, schema})` has no
    server-side body (the client supplies it with `.implement()`): reported as
    `client_implemented_tool`. Tool bodies are scanned like MCP handlers, and a zod
    schema counts as for MCP tools (D13 relaxed, D20): LangChain validates input before the tool
    runs (`ToolInputParsingException`);
  - human approval (D19): `compile({interruptBefore|interruptAfter})`, `interrupt()`,
    `createReactAgent({interruptBefore: ["tools"]})`, and `humanInTheLoopMiddleware({interruptOn:
    {name: true | {allowedDecisions}}})`. A `when:` predicate decides at run time, so it does not
    count and is reported (`conditional_approval`). Middleware approves per agent: a tool counts as
    approved only if every agent in the file that uses it approves it.

Not followed, reported as Unresolved: computed node names, edges and tool lists, conditional edges
without a path map (as in Python), node actions that cannot be found. Not modeled: the swarm and
supervisor packages, functional API (`entrypoint` / `task`).
"""

from __future__ import annotations

from collections import defaultdict

from agent_boundary_scan.extraction.common import _add_node
from agent_boundary_scan.extraction.typescript.handler import scan_handler
from agent_boundary_scan.extraction.typescript.mcp_server import _gap, _handler, _string, _value
from agent_boundary_scan.extraction.typescript.source import (
    FUNCTION_TYPES,
    JsModule,
    arguments,
    canonical_name,
    line_of,
    object_entries,
    text,
    unwrap,
    walk,
)
from agent_boundary_scan.extraction.typescript.zod import schema_clears, schema_params
from agent_boundary_scan.ir import (
    END_ID,
    START_ID,
    Edge,
    EdgeKind,
    ExtractionResult,
    Language,
    Node,
    NodeKind,
    Provenance,
)

MARKERS = (b"@langchain/langgraph", b"langchain")
_GRAPH_PACKAGES = frozenset({"@langchain/langgraph", "@langchain/langgraph/web",
                             "@langchain/langgraph/prebuilt"})
_TOOL_PACKAGES = frozenset({"@langchain/core/tools", "langchain"})
_BUILDERS = frozenset({"StateGraph", "MessageGraph"})
_BUILDER_METHODS = frozenset({"addNode", "addEdge", "addConditionalEdges", "addSequence"})
_SENTINELS = {"START": START_ID, "END": END_ID}
_TOOL_CLASSES = frozenset({"DynamicStructuredTool", "DynamicTool"})
_ALL = "*"  # every node / every tool
_MAX_DEPTH = 8


def parse_langgraph(module: JsModule, result: ExtractionResult) -> bool:
    """Add the graphs, agents and tools one file defines. Returns whether it imports LangGraph.js or
    LangChain JS."""
    if not any(_is_langchain(source) for source in module.sources):
        return False
    _Parser(module, result).run()
    return True


def _is_langchain(source: str) -> bool:
    return source in _GRAPH_PACKAGES or source == "langchain" or source.startswith("langchain/")


def _api(module: JsModule, callee) -> tuple[str, str]:
    """(package, exported name) a callee refers to through the imports, e.g.
    ("@langchain/langgraph", "StateGraph"); ("", "") when it is not imported."""
    if callee is None:
        return "", ""
    name = canonical_name(module, callee)
    package, _, attr = name.rpartition(".")
    return package, attr


def _callee(node):
    return node.child_by_field_name("function") or node.child_by_field_name("constructor")


class _Parser:
    def __init__(self, module: JsModule, result: ExtractionResult) -> None:
        self.module = module
        self.result = result
        self.path = module.path
        self.ids: set[str] = set()
        self.consumed: set[int] = set()  # agent factory calls wired in as a graph node
        self.factories: list = []
        self.interrupts: set[str] = set()
        self.approvals: dict[str, set[str]] = {}  # agent id -> tool names it approves (or _ALL)

    # ----------------------------------------------------------------- driver

    def run(self) -> None:
        for node in walk(self.module.root):
            if node.type not in ("call_expression", "new_expression"):
                continue
            package, attr = _api(self.module, _callee(node))
            if _factory_kind(package, attr) == "agent":
                self.factories.append(node)
            function = node.child_by_field_name("function")
            if node.type != "call_expression" or function is None:
                continue
            if function.type != "member_expression":
                continue
            method = text(function.child_by_field_name("property"))
            if method not in _BUILDER_METHODS and method != "compile":
                continue
            if not self._is_builder(self.module, function.child_by_field_name("object")):
                continue
            args = arguments(node)
            if method == "addNode":
                self._add_node_call(node, args)
            elif method == "addSequence":
                self._add_sequence(node, args)
            elif method == "addEdge":
                self._add_edge(node, args)
            elif method == "addConditionalEdges":
                self._add_conditional_edges(node, args)
            else:
                self._compile(args)
        for call in self.factories:
            if call.id not in self.consumed:
                self._standalone_agent(call)
        self._apply_approvals()

    def _is_builder(self, module: JsModule, expr, depth: int = 0) -> bool:
        expr = unwrap(expr)
        if expr is None or depth > _MAX_DEPTH:
            return False
        if expr.type == "new_expression":
            package, attr = _api(module, expr.child_by_field_name("constructor"))
            return package in _GRAPH_PACKAGES and attr in _BUILDERS
        if expr.type == "call_expression":
            function = expr.child_by_field_name("function")
            return (
                function is not None
                and function.type == "member_expression"
                and text(function.child_by_field_name("property")) in _BUILDER_METHODS
                and self._is_builder(module, function.child_by_field_name("object"), depth + 1)
            )
        if expr.type == "identifier":
            binding = module.lookup(text(expr), expr)
            if binding is not None and binding.kind == "value":
                return self._is_builder(binding.module, binding.node, depth + 1)
        return False

    # ----------------------------------------------------------------- nodes

    def _add_node_call(self, call, args: list) -> None:
        if len(args) >= 2:
            name = _string(self.module, args[0])
            self._graph_node(call, name, args[1], args[2] if len(args) > 2 else None)
            return
        for name, action, options in self._node_specs(call, args):
            self._graph_node(call, name, action, options)

    def _add_sequence(self, call, args: list) -> None:
        names = []
        for name, action, options in self._node_specs(call, args):
            self._graph_node(call, name, action, options)
            names.append(name)
        for source, target in zip(names, names[1:], strict=False):
            if source is not None and target is not None:
                self._edge(source, target)

    def _node_specs(self, call, args: list) -> list[tuple[str | None, object, object]]:
        """(name, action, options) of `addNode({a: f})` / `addNode([["a", f, opts], ...])`."""
        if not args:
            self.result.unresolved.append(_gap("dynamic_node_name", call, self.path))
            return []
        owner, value = _value(self.module, args[0])
        if value is not None and value.type == "object":
            entries, spreads = object_entries(value)
            if spreads:
                self.result.unresolved.append(_gap("dynamic_node_name", call, self.path))
            return [(name, action, None) for name, action in entries.items()]
        if value is not None and value.type == "array":
            out = []
            for element in value.named_children:
                element = unwrap(element)
                parts = element.named_children if element.type == "array" else []
                if len(parts) < 2:
                    self.result.unresolved.append(_gap("dynamic_node_name", element, self.path))
                    continue
                options = parts[2] if len(parts) > 2 else None
                out.append((_string(owner, parts[0]), parts[1], options))
            return out
        self.result.unresolved.append(_gap("dynamic_node_name", call, self.path))
        return []

    def _graph_node(self, call, name: str | None, action, options) -> None:
        if name is None:
            self.result.unresolved.append(_gap("dynamic_node_name", call, self.path))
            return
        owner, value = _value(self.module, action)
        if value is not None and value.type in ("call_expression", "new_expression"):
            kind = _factory_kind(*_api(owner, _callee(value)))
            if kind == "tool_node":
                self._agent_node(name, call)
                self._link_tools(name, owner, _first(value), call)
                self._ends(name, owner, options)
                return
            if kind == "agent":
                self.consumed.add(value.id)
                self._factory_agent(name, owner, value, call)
                self._ends(name, owner, options)
                return
        fn_owner, function = _handler(self.module, action)
        if function is None:
            self._agent_node(name, call)
            if not _is_compiled_graph(value):
                self.result.unresolved.append(
                    _gap("unresolved_node_action", call, self.path, f"{name}: {text(action)[:80]}")
                )
        else:
            calls, rejection, allowlist = scan_handler(
                fn_owner, function, takes_input=True, params=None,
                gaps=self.result.unresolved, name=name,
            )
            _add_node(self.result, self.ids, Node(
                id=name, kind=NodeKind.AGENT, name=name,
                provenance=Provenance(origin="langgraph", file=str(self.path), line=line_of(call)),
                language=Language.JAVASCRIPT, detected_calls=calls,
                has_rejection=rejection, has_allowlist_check=allowlist,
                is_interrupt_point=_calls_interrupt(calls),
            ))
            self._body_links(name, fn_owner, function)
        self._ends(name, owner, options)

    def _agent_node(self, name: str, at, module: JsModule | None = None) -> None:
        _add_node(self.result, self.ids, Node(
            id=name, kind=NodeKind.AGENT, name=name,
            provenance=Provenance(
                origin="langgraph", file=str((module or self.module).path), line=line_of(at)
            ),
            language=Language.JAVASCRIPT,
        ))

    def _body_links(self, source: str, module: JsModule, function) -> None:
        """`.bindTools([...])`, `new Command({goto})` and `new Send(node, ...)` in a body."""
        for node in walk(function):
            if node.type not in ("call_expression", "new_expression"):
                continue
            callee = unwrap(_callee(node))
            if callee is not None and callee.type == "member_expression" and (
                text(callee.child_by_field_name("property")) == "bindTools"
            ):
                self._link_tools(source, module, _first(node), node)
                continue
            package, attr = _api(module, callee)
            if package not in _GRAPH_PACKAGES:
                continue
            if attr == "Command":
                config = _object(module, _first(node))
                goto = object_entries(config[1])[0].get("goto") if config else None
                if goto is not None:
                    self._targets(source, module, goto, node, "dynamic_command_goto")
            elif attr == "Send":
                self._targets(source, module, _first(node), node, "dynamic_send_target")

    def _targets(self, source: str, module: JsModule, expr, at, gap: str) -> None:
        owner, value = _value(module, expr)
        items = value.named_children if value is not None and value.type == "array" else [expr]
        for item in items:
            target = _endpoint(owner if value is not None and value.type == "array" else module,
                               item)
            if target is None:
                self.result.unresolved.append(_gap(gap, at, self.path))
            else:
                self._edge(source, target)

    def _ends(self, name: str, module: JsModule, options) -> None:
        """`addNode(name, fn, {ends: [...]})`: where the node's `Command` may route."""
        config = _object(module, options) if options is not None else None
        if config is None:
            return
        ends = object_entries(config[1])[0].get("ends")
        if ends is not None:
            self._targets(name, config[0], ends, ends, "dynamic_command_goto")

    # ----------------------------------------------------------------- agents and tools

    def _factory_agent(self, name: str, module: JsModule, call, at) -> None:
        """`createReactAgent({llm, tools})` / `createAgent({model, tools, middleware})`."""
        self._agent_node(name, at)
        config = _object(module, _first(call))
        if config is None:
            self.result.unresolved.append(_gap("dynamic_tool_list", call, self.path))
            return
        owner, value = config
        entries = object_entries(value)[0]
        self._link_tools(name, owner, entries.get("tools"), call)
        approved: set[str] = set()
        for key in ("interruptBefore", "interruptAfter"):  # createReactAgent's "tools" node
            names = entries.get(key)
            if names is not None and _names_tools_node(owner, names):
                approved.add(_ALL)
        middleware = entries.get("middleware")
        if middleware is not None:
            approved |= self._middleware_approvals(owner, middleware)
        self.approvals[name] = approved

    def _standalone_agent(self, call) -> None:
        declarator = call.parent
        while declarator is not None and declarator.type in (
            "await_expression", "parenthesized_expression", "as_expression",
            "satisfies_expression", "non_null_expression",
        ):
            declarator = declarator.parent
        name = None
        if declarator is not None and declarator.type == "variable_declarator":
            target = declarator.child_by_field_name("name")
            if target is not None and target.type == "identifier":
                name = text(target)
        if name is None:  # D21: no variable
            name = f"{_api(self.module, _callee(call))[1]}@{line_of(call)}"
        self._factory_agent(name, self.module, call, call)

    def _middleware_approvals(self, module: JsModule, middleware) -> set[str]:
        approved: set[str] = set()
        owner, value = _value(module, middleware)
        if value is None or value.type != "array":
            return approved
        for element in value.named_children:
            if element.type == "spread_element":
                continue
            m_owner, m_value = _value(owner, element)
            if m_value is None or m_value.type != "call_expression":
                continue
            if _api(m_owner, _callee(m_value)) != ("langchain", "humanInTheLoopMiddleware"):
                continue
            options = _object(m_owner, _first(m_value))
            interrupt_on = object_entries(options[1])[0].get("interruptOn") if options else None
            table = _object(options[0], interrupt_on) if interrupt_on is not None else None
            if table is None:
                self.result.unresolved.append(_gap("conditional_approval", m_value, self.path,
                                                   "interruptOn is not a literal object"))
                continue
            for tool_name, setting in object_entries(table[1])[0].items():
                verdict = _approval(table[0], setting)
                if verdict is True:
                    approved.add(tool_name)
                elif verdict is None:
                    self.result.unresolved.append(_gap(
                        "conditional_approval", setting, self.path,
                        f"{tool_name}: approval decided at run time",
                    ))
        return approved

    def _link_tools(self, owner_id: str, module: JsModule, expr, at) -> None:
        if expr is None:
            return
        owner, value = _value(module, expr)
        if value is not None and value.type in ("new_expression", "call_expression") and (
            _factory_kind(*_api(owner, _callee(value))) == "tool_node"
        ):
            expr = _first(value)
            if expr is None:
                return
            owner, value = _value(owner, expr)
        for element_module, element in self._elements(owner, value, expr, at):
            tool_id = self._tool(element_module, element, at)
            if tool_id is not None:
                self.result.edges.append(
                    Edge(source=owner_id, target=tool_id, kind=EdgeKind.DELEGATION)
                )

    def _elements(self, module: JsModule, value, expr, at, depth: int = 0) -> list:
        """The tool expressions of a list: literal arrays, spreads and constants, across files."""
        if value is None or value.type != "array" or depth > _MAX_DEPTH:
            self.result.unresolved.append(_gap("dynamic_tool_list", at, self.path,
                                               " ".join(text(expr).split())[:120]))
            return []
        out = []
        for element in value.named_children:
            if element.type == "comment":
                continue
            if element.type == "spread_element":
                inner = element.named_children[0]
                owner, inner_value = _value(module, inner)
                out += self._elements(owner, inner_value, inner, at, depth + 1)
            else:
                out.append((module, element))
        return out

    def _tool(self, module: JsModule, element, at) -> str | None:
        """Create the TOOL node a tool expression defines (once) and return its id."""
        owner, value = _value(module, element)
        hint = text(element) if unwrap(element).type == "identifier" else None
        if value is None:
            value = unwrap(element)
        spec = _tool_spec(owner, value, hint)
        if spec is None:
            self.result.unresolved.append(
                _gap("dynamic_tool_ref", element, self.path, " ".join(text(element).split())[:120])
            )
            return None
        name, body_owner, body, schema = spec
        if name in self.ids:
            return name
        self.ids.add(name)
        if _headless(owner, value):
            self.result.unresolved.append(_gap(
                "client_implemented_tool", value, owner.path,
                f"{name}: implemented on the client (.implement()), not analyzed",
            ))
        calls, rejection, allowlist, complete = [], False, False, False
        file, line = str(owner.path), line_of(value)
        function = None
        if body is not None:
            fn_owner, function = (
                (body_owner, body) if body.type in FUNCTION_TYPES else _handler(body_owner, body)
            )
            if function is None:
                self.result.unresolved.append(_gap("unresolved_handler", value, owner.path, name))
            else:
                before = len(self.result.unresolved)
                calls, rejection, allowlist = scan_handler(
                    fn_owner, function, takes_input=True,
                    params=schema_params(*schema) if schema else None,
                    gaps=self.result.unresolved, name=name,
                )
                complete = not any(
                    g.kind == "analysis_limit" for g in self.result.unresolved[before:]
                )
                file, line = str(fn_owner.path), line_of(function)
        params = schema_params(*schema) if schema else None
        if function is not None and schema_clears(True, params, complete):  # D20
            allowlist = rejection = True
        self.result.nodes.append(Node(
            id=name, kind=NodeKind.TOOL, name=name,
            provenance=Provenance(origin="langgraph", file=file, line=line),
            language=Language.JAVASCRIPT, detected_calls=calls,
            has_rejection=rejection, has_allowlist_check=allowlist,
            is_interrupt_point=_calls_interrupt(calls),
        ))
        if function is not None:
            self._body_links(name, fn_owner, function)
        return name

    # ----------------------------------------------------------------- edges

    def _edge(self, source: str, target: str) -> None:
        self.result.edges.append(Edge(source=source, target=target, kind=EdgeKind.CALL))

    def _add_edge(self, call, args: list) -> None:
        if len(args) < 2:
            self.result.unresolved.append(_gap("malformed_add_edge", call, self.path))
            return
        owner, first = _value(self.module, args[0])
        starts = (
            [(owner, s) for s in first.named_children]
            if first is not None and first.type == "array" else [(self.module, args[0])]
        )
        sources = [_endpoint(m, s) for m, s in starts]
        target = _endpoint(self.module, args[1])
        if not sources or None in sources or target is None:
            self.result.unresolved.append(_gap("dynamic_edge", call, self.path))
        for source in sources:
            if source is not None and target is not None:
                self._edge(source, target)

    def _add_conditional_edges(self, call, args: list) -> None:
        if not args:
            self.result.unresolved.append(_gap("malformed_conditional_edges", call, self.path))
            return
        options = _object(self.module, args[0])
        if options is not None:  # addConditionalEdges({source, path, pathMap})
            entries = object_entries(options[1])[0]
            module, source_expr = options[0], entries.get("source")
            path_map = entries.get("pathMap")
        else:
            module, source_expr = self.module, args[0]
            path_map = args[2] if len(args) > 2 else None
        source = _endpoint(module, source_expr) if source_expr is not None else None
        if source is None:
            self.result.unresolved.append(_gap("dynamic_conditional_source", call, self.path))
            return
        owner, value = _value(module, path_map) if path_map is not None else (module, None)
        if value is None or value.type not in ("object", "array"):
            # Without a literal path map the routing targets are unknown: flag, don't guess.
            self.result.unresolved.append(_gap("dynamic_conditional_edges", call, self.path))
            return
        targets = (
            list(object_entries(value)[0].values()) if value.type == "object"
            else list(value.named_children)
        )
        for item in targets:
            target = _endpoint(owner, item)
            if target is None:
                self.result.unresolved.append(_gap("dynamic_conditional_target", call, self.path))
            else:
                self._edge(source, target)

    def _compile(self, args: list) -> None:
        config = _object(self.module, args[0]) if args else None
        if config is None:
            return
        entries = object_entries(config[1])[0]
        for key in ("interruptBefore", "interruptAfter"):
            names = entries.get(key)
            if names is None:
                continue
            owner, value = _value(config[0], names)
            if _string(owner, value) == _ALL:
                self.interrupts.add(_ALL)
            elif value is not None and value.type == "array":
                self.interrupts |= {
                    n for n in (_string(owner, e) for e in value.named_children) if n is not None
                }

    # ----------------------------------------------------------------- approvals

    def _apply_approvals(self) -> None:
        delegating: dict[str, set[str]] = defaultdict(set)
        for edge in self.result.edges:
            if edge.kind is EdgeKind.DELEGATION:
                delegating[edge.target].add(edge.source)
        for node in self.result.nodes:
            if node.provenance.origin != "langgraph":
                continue
            if _ALL in self.interrupts or node.id in self.interrupts:
                node.is_interrupt_point = True
            agents = delegating.get(node.id)
            if node.kind is NodeKind.TOOL and agents and all(
                _ALL in self.approvals.get(a, ()) or node.id in self.approvals.get(a, ())
                for a in agents
            ):
                node.is_interrupt_point = True


# --------------------------------------------------------------------------- helpers


def _factory_kind(package: str, attr: str) -> str | None:
    if package in _GRAPH_PACKAGES and attr == "ToolNode":
        return "tool_node"
    if (package, attr) in (("@langchain/langgraph/prebuilt", "createReactAgent"),
                           ("@langchain/langgraph", "createReactAgent"),
                           ("langchain", "createAgent")):
        return "agent"
    return None


def _first(call):
    args = arguments(call)
    return args[0] if args else None


def _object(module: JsModule, expr) -> tuple[JsModule, object] | None:
    if expr is None:
        return None
    owner, value = _value(module, expr)
    return (owner, value) if value is not None and value.type == "object" else None


def _endpoint(module: JsModule, expr) -> str | None:
    """A node name: a (constant) string, or the START / END sentinels."""
    if expr is None:
        return None
    node = unwrap(expr)
    if node.type in ("identifier", "member_expression"):
        package, attr = _api(module, node)
        if package in _GRAPH_PACKAGES and attr in _SENTINELS:
            return _SENTINELS[attr]
    return _string(module, node)


def _calls_interrupt(calls) -> bool:
    return any(
        c.qualified_name.rpartition(".")[0] in _GRAPH_PACKAGES
        and c.qualified_name.endswith(".interrupt")
        for c in calls
    )


def _is_compiled_graph(value) -> bool:
    """A subgraph `builder.compile()`: its nodes are in this file's graph already."""
    if value is None or value.type != "call_expression":
        return False
    function = value.child_by_field_name("function")
    return function is not None and function.type == "member_expression" and (
        text(function.child_by_field_name("property")) == "compile"
    )


def _names_tools_node(module: JsModule, names) -> bool:
    owner, value = _value(module, names)
    if _string(owner, value) == _ALL:
        return True
    return value is not None and value.type == "array" and any(
        _string(owner, e) in ("tools", _ALL) for e in value.named_children
    )


def _approval(module: JsModule, setting) -> bool | None:
    """D19 for one `interruptOn` entry: True (always asks), False (never), None (decided at run
    time, or not statically known)."""
    owner, value = _value(module, setting)
    if value is None:
        return None
    if value.type in ("true", "false"):
        return value.type == "true"
    if value.type == "object":
        entries, spreads = object_entries(value)
        return None if spreads or "when" in entries else True
    return None


def _tool_spec(module: JsModule, value, hint: str | None):
    """(name, body module, body expression or None, schema (module, node) or None) of a tool
    definition, or None when it is not one."""
    if value.type == "call_expression":
        package, attr = _api(module, value.child_by_field_name("function"))
        args = arguments(value)
        if _headless(module, value):
            fields = _object(module, args[0])
            name = _string(fields[0], object_entries(fields[1])[0].get("name")) or hint
            return (name, module, None, None) if name else None
        if package in _TOOL_PACKAGES and attr == "tool" and args:
            fields = _object(module, args[1]) if len(args) > 1 else None
            entries = object_entries(fields[1])[0] if fields else {}
            name = _string(fields[0], entries.get("name")) if fields else None
            schema = (fields[0], entries["schema"]) if fields and "schema" in entries else None
            return (name or hint), module, args[0], schema
        if _external(package):
            return _named_tool(module, args, hint or attr)  # a third-party tool factory
        return None
    if value.type == "new_expression":
        constructor = value.child_by_field_name("constructor")
        package, attr = _api(module, constructor)
        args = arguments(value)
        if package in _TOOL_PACKAGES and attr in _TOOL_CLASSES:
            config = _object(module, args[0]) if args else None
            if config is None:
                return None
            entries = object_entries(config[1])[0]
            name = _string(config[0], entries.get("name")) or hint
            schema = (config[0], entries["schema"]) if "schema" in entries else None
            return (name, config[0], entries.get("func"), schema) if name else None
        local = _local_tool_class(module, constructor)
        if local is not None:
            return local
        if _external(package):
            return _named_tool(module, args, hint or attr)
        return None
    if value.type == "identifier" and hint:  # imported from a package or otherwise opaque
        binding = module.lookup(text(value), value)
        if binding is None or binding.kind in ("import", "param"):
            return hint, module, None, None
    return None


def _headless(module: JsModule, value) -> bool:
    """LangChain's headless tool, `tool({name, schema})` without a function: the call is handed to
    client code supplied with `.implement(fn)` (langchain 1.6.10, tools/headless)."""
    if value is None or value.type != "call_expression":
        return False
    args = arguments(value)
    return (
        _api(module, value.child_by_field_name("function")) == ("langchain", "tool")
        and len(args) == 1
        and _object(module, args[0]) is not None
    )


def _external(package: str) -> bool:
    """Imported from a package (not defined in the scanned code, not a global)."""
    return bool(package) and package.split(".")[0] not in ("local", "this")


def _named_tool(module: JsModule, args: list, fallback: str | None):
    """A tool from a library: named by a `name` option if it has one, else by its class/factory."""
    for arg in args:
        config = _object(module, arg)
        if config is not None:
            name = _string(config[0], object_entries(config[1])[0].get("name"))
            if name:
                return name, module, None, None
    return (fallback, module, None, None) if fallback else None


def _local_tool_class(module: JsModule, constructor):
    """`new MyTool()` where `class MyTool extends StructuredTool { name = "x"; _call(...) }`."""
    if constructor is None or unwrap(constructor).type != "identifier":
        return None
    binding = module.lookup(text(constructor), constructor)
    if binding is None or binding.kind != "class":
        return None
    body = binding.node.child_by_field_name("body")
    if body is None:
        return None
    name, method, schema = None, None, None
    for member in body.named_children:
        key = member.child_by_field_name("name")
        if member.type == "method_definition" and key is not None and text(key) == "_call":
            method = member
        elif member.type in ("public_field_definition", "field_definition"):
            key = member.child_by_field_name("name") or member.child_by_field_name("property")
            field_value = member.child_by_field_name("value")
            if key is None or field_value is None:
                continue
            if text(key) == "name":
                name = _string(binding.module, field_value)
            elif text(key) == "schema":
                schema = (binding.module, field_value)
    if method is None:
        return None
    return (name or text(binding.node.child_by_field_name("name")), binding.module, method, schema)
