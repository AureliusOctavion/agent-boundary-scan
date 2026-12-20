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
  - D23: a tool, tool list or node function given as a call to a function of the scanned code
    (`getTools()`, `makeNode(1)`) is read through what it returns, where nothing was found
    otherwise (a wrapper call still scans the function passed to it); `Object.values(obj)` lists
    an object's values;
  - human approval (D19): `compile({interruptBefore|interruptAfter})`, `interrupt()`,
    `createReactAgent({interruptBefore: ["tools"]})`, and `humanInTheLoopMiddleware({interruptOn:
    {name: true | {allowedDecisions}}})`. A `when:` predicate decides at run time, so it does not
    count and is reported (`conditional_approval`). Middleware approves per agent: a tool counts as
    approved only if every agent in the file that uses it approves it.

Each `new StateGraph(...)` is its own graph, keyed by the file and line of the `new` (D33), with
its own interrupts and approvals.

D34: a compiled graph (`builder.compile(...)`, inline, on a variable or imported) used as a node
action sets `Node.subgraph` to its builder's key, and one a node or tool body runs (`g.invoke /
stream / streamEvents / batch`) is added to `Node.invokes_subgraphs`; the pipeline inlines both.

Not followed, reported as Unresolved: computed node names, edges and tool lists, conditional edges
without a path map (as in Python), node actions that cannot be found, compiled subgraphs whose
builder cannot be found (a parameter, an unscanned import), as an action or run in a body
(`unresolved_node_action`, D32). Not modeled: the swarm and supervisor packages, functional API
(`entrypoint` / `task`).
"""

from __future__ import annotations

from collections import defaultdict

from agent_boundary_scan.extraction.common import _add_node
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
from agent_boundary_scan.extraction.typescript.handler import scan_handler
from agent_boundary_scan.extraction.typescript.mcp_server import (
    _gap,
    _gap_site,
    _handler,
    _string,
    _value,
)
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
_RUN_METHODS = frozenset({"invoke", "stream", "streamEvents", "batch"})  # a compiled graph's (D34)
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






class _Parser:
    def __init__(self, module: JsModule, result: ExtractionResult) -> None:
        self.module = module
        self.result = result
        self.path = module.path
        # D33: everything a builder call adds is tagged with that builder's key ("<file>:<line>"
        # of its `new StateGraph(...)`), and node ids are unique per builder. None: standalone.
        self.key: str | None = None
        self.ids_by_key: dict[str | None, set[str]] = defaultdict(set)
        self.consumed: set[int] = set()  # agent factory calls wired in as a graph node
        self.factories: list = []
        # builder key -> the interrupt names of each of its `.compile(...)` sites, one set per site
        self.interrupts: dict[str | None, list[set[str]]] = defaultdict(list)
        # (graph, agent id) -> tool names it approves (or ALL)
        self.approvals: dict[tuple[str | None, str], set[str]] = {}

    @property
    def ids(self) -> set[str]:
        return self.ids_by_key[self.key]

    # ----------------------------------------------------------------- driver

    def run(self) -> None:
        for node in walk(self.module.root):
            if node.type not in ("call_expression", "new_expression"):
                continue
            package, attr = api(self.module, callee(node))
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
            key = self._builder_key(self.module, function.child_by_field_name("object"))
            if key is None:
                continue
            self.key = key
            first_node, first_edge = len(self.result.nodes), len(self.result.edges)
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
            for added in self.result.nodes[first_node:]:
                added.graph = key
            for edge in self.result.edges[first_edge:]:
                edge.graph = key
        self.key = None
        for call in self.factories:
            if call.id not in self.consumed:
                self._standalone_agent(call)
        self._apply_approvals()

    def _builder_key(self, module: JsModule, expr, depth: int = 0) -> str | None:
        """Where the builder `expr` is created ("<file>:<line>" of its `new StateGraph(...)`,
        followed through chained calls and variables, across files), or None if it is not one.
        Only variable hops count toward the depth limit: a call chain is finite syntax, and real
        builders chain a dozen calls or more."""
        expr = unwrap(expr)
        if depth > _MAX_DEPTH:
            return None
        while expr is not None and expr.type == "call_expression":
            function = expr.child_by_field_name("function")
            if (function is None or function.type != "member_expression"
                    or text(function.child_by_field_name("property")) not in _BUILDER_METHODS):
                return None
            expr = unwrap(function.child_by_field_name("object"))
        if expr is None:
            return None
        if expr.type == "new_expression":
            package, attr = api(module, expr.child_by_field_name("constructor"))
            if package in _GRAPH_PACKAGES and attr in _BUILDERS:
                return f"{module.path}:{line_of(expr)}"
            return None
        if expr.type == "identifier":
            binding = module.lookup(text(expr), expr)
            if binding is not None and binding.kind == "value":
                return self._builder_key(binding.module, binding.node, depth + 1)
        return None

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
            self.result.unresolved.append(_gap("dynamic_node_name", call, self.module))
            return []
        owner, value = _value(self.module, args[0])
        if value is not None and value.type == "object":
            entries, spreads = object_entries(value)
            if spreads:
                self.result.unresolved.append(_gap("dynamic_node_name", call, self.module))
            return [(name, action, None) for name, action in entries.items()]
        if value is not None and value.type == "array":
            out = []
            for element in value.named_children:
                element = unwrap(element)
                parts = element.named_children if element.type == "array" else []
                if len(parts) < 2:
                    self.result.unresolved.append(_gap("dynamic_node_name", element, self.module))
                    continue
                options = parts[2] if len(parts) > 2 else None
                out.append((_string(owner, parts[0]), parts[1], options))
            return out
        self.result.unresolved.append(_gap("dynamic_node_name", call, self.module))
        return []

    def _graph_node(self, call, name: str | None, action, options) -> None:
        if name is None:
            self.result.unresolved.append(_gap("dynamic_node_name", call, self.module))
            return
        owner, value = _value(self.module, action)
        if value is not None and value.type in ("call_expression", "new_expression"):
            kind = _factory_kind(*api(owner, callee(value)))
            if kind == "tool_node":
                self._agent_node(name, call)
                self._link_tools(name, owner, first(value), call)
                self._ends(name, owner, options)
                return
            if kind == "agent":
                self.consumed.add(value.id)
                self._factory_agent(name, owner, value, call)
                self._ends(name, owner, options)
                return
        compiled, key = self._compiled(owner, value)
        if compiled:  # D34: the pipeline inlines the subgraph in its place
            self._agent_node(name, call, subgraph=key)
            if key is None:
                # D32: the builder cannot be found; the empty node would hide every path through it
                self.result.unresolved.append(_gap(
                    "unresolved_node_action", call, self.module,
                    f"{name}: compiled subgraph {text(action)[:80]}",
                ))
            self._ends(name, owner, options)
            return
        fn_owner, function = _handler(self.module, action)
        if function is None and value is not None:  # D23: `makeNode(1)` returning the function
            returned = returned_values(owner, value)
            if returned is not None and len(returned) == 1:
                fn_owner, function = _handler(*returned[0])
            elif returned is not None:
                self._agent_node(name, call)
                self.result.unresolved.append(_gap(
                    "unresolved_node_action", call, self.module,
                    f"{name}: {len(returned)} possible return values",
                ))
                self._ends(name, owner, options)
                return
        if function is None:
            # D32: an action without a body is reported: the empty node it leaves would otherwise
            # hide every path through it.
            self._agent_node(name, call)
            self.result.unresolved.append(_gap(
                "unresolved_node_action", call, self.module, f"{name}: {text(action)[:80]}"
            ))
        else:
            calls, rejection, allowlist = scan_handler(
                fn_owner, function, takes_input=True, params=None,
                gaps=self.result.unresolved, name=name,
            )
            node = Node(
                id=name, kind=NodeKind.AGENT, name=name,
                provenance=Provenance(origin="langgraph", file=str(self.path), line=line_of(call)),
                language=Language.JAVASCRIPT, detected_calls=calls,
                has_rejection=rejection, has_allowlist_check=allowlist,
                is_interrupt_point=_calls_interrupt(calls),
            )
            _add_node(self.result, self.ids, node)
            self._body_links(name, fn_owner, function, node)
        self._ends(name, owner, options)

    def _agent_node(self, name: str, at, module: JsModule | None = None,
                    subgraph: str | None = None) -> None:
        _add_node(self.result, self.ids, Node(
            id=name, kind=NodeKind.AGENT, name=name,
            provenance=Provenance(
                origin="langgraph", file=str((module or self.module).path), line=line_of(at)
            ),
            language=Language.JAVASCRIPT, subgraph=subgraph,
        ))

    def _compiled_key(self, module: JsModule, value) -> str | None:
        """D34: the builder key of a `builder.compile(...)` call (the key the builder's own nodes
        carry), or None when the builder cannot be found (a parameter, an unscanned import)."""
        function = value.child_by_field_name("function")
        return self._builder_key(module, function.child_by_field_name("object"))

    def _compiled(self, module: JsModule, value) -> tuple[bool, str | None]:
        """D34: whether `value` is a compiled graph, and its builder key (None when unknown).
        A compiled graph is `builder.compile(...)`, or a call to a scanned function (local or
        imported, an arrow's expression body included) any of whose returns is one. The key is
        resolved only when every return is a `.compile(...)` of the same builder; otherwise the
        value still counts as compiled, so the caller reports a gap rather than staying silent."""
        if value is None:
            return False, None
        if _is_compiled_graph(value):
            return True, self._compiled_key(module, value)
        returned = returned_values(module, value)
        if not returned or not any(_is_compiled_graph(v) for _, v in returned):
            return False, None
        keys = {
            self._compiled_key(owner, v) if _is_compiled_graph(v) else None
            for owner, v in returned
        }
        return True, keys.pop() if len(keys) == 1 else None

    def _body_links(self, source: str, module: JsModule, function, owner: Node) -> None:
        """`.bindTools([...])`, `new Command({goto})`, `new Send(node, ...)` and (D34) a compiled
        graph run with `.invoke / .stream / .streamEvents / .batch` in a body."""
        for node in walk(function):
            if node.type not in ("call_expression", "new_expression"):
                continue
            method = unwrap(callee(node))
            prop = (text(method.child_by_field_name("property"))
                    if method is not None and method.type == "member_expression" else None)
            if prop == "bindTools":
                self._link_tools(source, module, first(node), node)
                continue
            if prop in _RUN_METHODS and node.type == "call_expression":
                receiver = method.child_by_field_name("object")
                compiled, key = self._compiled(*_value(module, receiver))
                if compiled:
                    if key is None:
                        self.result.unresolved.append(_gap(
                            "unresolved_node_action", node, module,
                            f"{source}: invokes compiled subgraph {text(receiver)[:80]}",
                        ))
                    elif key not in owner.invokes_subgraphs:
                        owner.invokes_subgraphs = sorted([*owner.invokes_subgraphs, key])
                continue
            package, attr = api(module, method)
            if package not in _GRAPH_PACKAGES:
                continue
            if attr == "Command":
                config = object_value(module, first(node))
                goto = object_entries(config[1])[0].get("goto") if config else None
                if goto is not None:
                    self._targets(source, module, goto, node, "dynamic_command_goto")
            elif attr == "Send":
                self._targets(source, module, first(node), node, "dynamic_send_target")

    def _targets(self, source: str, module: JsModule, expr, at, gap: str) -> None:
        owner, value = _value(module, expr)
        items = value.named_children if value is not None and value.type == "array" else [expr]
        for item in items:
            target = _endpoint(owner if value is not None and value.type == "array" else module,
                               item)
            if target is None:
                self.result.unresolved.append(_gap(gap, at, self.module))
            else:
                self._edge(source, target)

    def _ends(self, name: str, module: JsModule, options) -> None:
        """`addNode(name, fn, {ends: [...]})`: where the node's `Command` may route."""
        config = object_value(module, options) if options is not None else None
        if config is None:
            return
        ends = object_entries(config[1])[0].get("ends")
        if ends is not None:
            self._targets(name, config[0], ends, ends, "dynamic_command_goto")

    # ----------------------------------------------------------------- agents and tools

    def _factory_agent(self, name: str, module: JsModule, call, at) -> None:
        """`createReactAgent({llm, tools})` / `createAgent({model, tools, middleware})`."""
        self._agent_node(name, at)
        config = object_value(module, first(call))
        if config is None:
            self.result.unresolved.append(_gap("dynamic_tool_list", call, self.module))
            return
        owner, value = config
        entries = object_entries(value)[0]
        self._link_tools(name, owner, entries.get("tools"), call)
        approved: set[str] = set()
        for key in ("interruptBefore", "interruptAfter"):  # createReactAgent's "tools" node
            names = entries.get(key)
            if names is not None and _names_tools_node(owner, names):
                approved.add(ALL)
        middleware = entries.get("middleware")
        if middleware is not None:
            approved |= self._middleware_approvals(owner, middleware)
        self.approvals[(self.key, name)] = approved

    def _standalone_agent(self, call) -> None:
        name = variable_name(call)
        if name is None:  # D21: no variable
            name = f"{api(self.module, callee(call))[1]}@{line_of(call)}"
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
            if api(m_owner, callee(m_value)) != ("langchain", "humanInTheLoopMiddleware"):
                continue
            options = object_value(m_owner, first(m_value))
            interrupt_on = object_entries(options[1])[0].get("interruptOn") if options else None
            table = object_value(options[0], interrupt_on) if interrupt_on is not None else None
            if table is None:
                self.result.unresolved.append(_gap("conditional_approval", m_value, self.module,
                                                   "interruptOn is not a literal object"))
                continue
            for tool_name, setting in object_entries(table[1])[0].items():
                verdict = _approval(table[0], setting)
                if verdict is True:
                    approved.add(tool_name)
                elif verdict is None:
                    self.result.unresolved.append(_gap(
                        "conditional_approval", setting, self.module,
                        f"{tool_name}: approval decided at run time",
                    ))
        return approved

    def _link_tools(self, owner_id: str, module: JsModule, expr, at) -> None:
        if expr is None:
            return
        owner, value = _value(module, expr)
        if value is not None and value.type in ("new_expression", "call_expression") and (
            _factory_kind(*api(owner, callee(value))) == "tool_node"
        ):
            expr = first(value)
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
        """The tool expressions of a list: literal arrays, spreads and constants, across files;
        D23: what a function of the scanned code returns (`getTools()`); `Object.values(obj)`."""
        if value is not None and value.type == "call_expression" and depth <= _MAX_DEPTH:
            if api(module, callee(value)) == ("Object", "values"):
                return self._object_values(module, first(value), expr, at, depth + 1)
            returned = returned_values(module, value)
            if returned:
                out = []
                for m, e in returned:
                    owner, inner = _value(m, e)
                    out += self._elements(owner, inner, e, at, depth + 1)
                return out
        if value is None or value.type != "array" or depth > _MAX_DEPTH:
            self.result.unresolved.append(_gap(
                "dynamic_tool_list", _gap_site(self.module, at, expr), self.module,
                " ".join(text(expr).split())[:120],
            ))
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

    def _object_values(self, module: JsModule, expr, whole, at, depth: int) -> list:
        """`Object.values(obj)`: the values of an object literal (spreads followed)."""
        table = object_value(module, expr) if expr is not None else None
        if table is None or depth > _MAX_DEPTH:
            self.result.unresolved.append(_gap(
                "dynamic_tool_list", _gap_site(self.module, at, whole), self.module,
                " ".join(text(whole).split())[:120],
            ))
            return []
        entries, spreads = object_entries(table[1])
        out = []
        for spread in spreads:
            out += self._object_values(table[0], spread, whole, at, depth + 1)
        return out + [(table[0], v) for v in entries.values()]

    def _tool(self, module: JsModule, element, at) -> str | None:
        """Create the TOOL node a tool expression defines (once) and return its id."""
        owner, value = _value(module, element)
        hint = text(unwrap(element)) if unwrap(element).type == "identifier" else None
        if value is None:
            value = unwrap(element)
        spec = _tool_spec(owner, value, hint)
        if spec is None:  # D23: a function of the scanned code returning the tool
            returned = returned_values(owner, value)
            if returned is not None and len(returned) == 1:
                owner, value = _value(*returned[0])
                if value is None:
                    owner, value = returned[0]
                spec = _tool_spec(owner, value, hint)
        if spec is None:
            self.result.unresolved.append(
                _gap("dynamic_tool_ref", element, self.module,
                     " ".join(text(element).split())[:120])
            )
            return None
        name, body_owner, body, schema = spec
        if name in self.ids:
            return name
        self.ids.add(name)
        if _headless(owner, value):
            self.result.unresolved.append(_gap(
                "client_implemented_tool", value, owner,
                f"{name}: implemented on the client (.implement()), not analyzed",
            ))
        node, fn_owner, function = scan_tool(
            self.result, name=name, origin="langgraph", module=owner, at=value,
            body_module=body_owner, body=body, schema=schema,
        )
        node.is_interrupt_point = _calls_interrupt(node.detected_calls)
        self.result.nodes.append(node)
        if function is not None:
            self._body_links(name, fn_owner, function, node)
        return name

    # ----------------------------------------------------------------- edges

    def _edge(self, source: str, target: str) -> None:
        self.result.edges.append(Edge(source=source, target=target, kind=EdgeKind.CALL))

    def _add_edge(self, call, args: list) -> None:
        if len(args) < 2:
            self.result.unresolved.append(_gap("malformed_add_edge", call, self.module))
            return
        owner, head = _value(self.module, args[0])
        starts = (
            [(owner, s) for s in head.named_children]
            if head is not None and head.type == "array" else [(self.module, args[0])]
        )
        sources = [_endpoint(m, s) for m, s in starts]
        target = _endpoint(self.module, args[1])
        if not sources or None in sources or target is None:
            self.result.unresolved.append(_gap("dynamic_edge", call, self.module))
        for source in sources:
            if source is not None and target is not None:
                self._edge(source, target)

    def _add_conditional_edges(self, call, args: list) -> None:
        if not args:
            self.result.unresolved.append(_gap("malformed_conditional_edges", call, self.module))
            return
        options = object_value(self.module, args[0])
        if options is not None:  # addConditionalEdges({source, path, pathMap})
            entries = object_entries(options[1])[0]
            module, source_expr = options[0], entries.get("source")
            path_map = entries.get("pathMap")
        else:
            module, source_expr = self.module, args[0]
            path_map = args[2] if len(args) > 2 else None
        source = _endpoint(module, source_expr) if source_expr is not None else None
        if source is None:
            self.result.unresolved.append(_gap("dynamic_conditional_source", call, self.module))
            return
        owner, value = _value(module, path_map) if path_map is not None else (module, None)
        if value is None or value.type not in ("object", "array"):
            # Without a literal path map the routing targets are unknown: flag, don't guess.
            self.result.unresolved.append(_gap("dynamic_conditional_edges", call, self.module))
            return
        targets = (
            list(object_entries(value)[0].values()) if value.type == "object"
            else list(value.named_children)
        )
        for item in targets:
            target = _endpoint(owner, item)
            if target is None:
                self.result.unresolved.append(_gap("dynamic_conditional_target", call, self.module))
            else:
                self._edge(source, target)

    def _compile(self, args: list) -> None:
        """Record one compile site's interrupt names. Every site counts, one without options
        included: a builder compiled twice runs its nodes unpaused through the looser one."""
        names_here: set[str] = set()
        self.interrupts[self.key].append(names_here)
        config = object_value(self.module, args[0]) if args else None
        if config is None:
            return
        entries = object_entries(config[1])[0]
        for key in ("interruptBefore", "interruptAfter"):
            names = entries.get(key)
            if names is None:
                continue
            owner, value = _value(config[0], names)
            if _string(owner, value) == ALL:
                names_here.add(ALL)
            elif value is not None and value.type == "array":
                names_here |= {
                    n for n in (_string(owner, e) for e in value.named_children) if n is not None
                }

    # ----------------------------------------------------------------- approvals

    def _apply_approvals(self) -> None:
        # A node is an interrupt point from compile options only if EVERY compile site of its
        # builder pauses on it (conservative: never adds a boundary). `interrupt()` in a body is
        # set at the node itself and unaffected.
        for node in self.result.nodes:
            sites = self.interrupts.get(node.graph, [])
            if node.provenance.origin == "langgraph" and sites and all(
                ALL in names or node.id in names for names in sites
            ):
                node.is_interrupt_point = True
        apply_tool_approvals(self.result, "langgraph", self.approvals)


# --------------------------------------------------------------------------- helpers


def _factory_kind(package: str, attr: str) -> str | None:
    if package in _GRAPH_PACKAGES and attr == "ToolNode":
        return "tool_node"
    if (package, attr) in (("@langchain/langgraph/prebuilt", "createReactAgent"),
                           ("@langchain/langgraph", "createReactAgent"),
                           ("langchain", "createAgent")):
        return "agent"
    return None






def _endpoint(module: JsModule, expr) -> str | None:
    """A node name: a (constant) string, or the START / END sentinels."""
    if expr is None:
        return None
    node = unwrap(expr)
    if node.type in ("identifier", "member_expression"):
        package, attr = api(module, node)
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
    """A subgraph `builder.compile()`, named in the `unresolved_node_action` it is reported as."""
    if value is None or value.type != "call_expression":
        return False
    function = value.child_by_field_name("function")
    return function is not None and function.type == "member_expression" and (
        text(function.child_by_field_name("property")) == "compile"
    )


def _names_tools_node(module: JsModule, names) -> bool:
    owner, value = _value(module, names)
    if _string(owner, value) == ALL:
        return True
    return value is not None and value.type == "array" and any(
        _string(owner, e) in ("tools", ALL) for e in value.named_children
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
        package, attr = api(module, value.child_by_field_name("function"))
        args = arguments(value)
        if _headless(module, value):
            fields = object_value(module, args[0])
            name = _string(fields[0], object_entries(fields[1])[0].get("name")) or hint
            return (name, module, None, None) if name else None
        if package in _TOOL_PACKAGES and attr == "tool" and args:
            fields = object_value(module, args[1]) if len(args) > 1 else None
            entries = object_entries(fields[1])[0] if fields else {}
            name = _string(fields[0], entries.get("name")) if fields else None
            schema = (fields[0], entries["schema"]) if fields and "schema" in entries else None
            return (name or hint), module, args[0], schema
        if external(package):
            return _named_tool(module, args, hint or attr)  # a third-party tool factory
        return None
    if value.type == "new_expression":
        constructor = value.child_by_field_name("constructor")
        package, attr = api(module, constructor)
        args = arguments(value)
        if package in _TOOL_PACKAGES and attr in _TOOL_CLASSES:
            config = object_value(module, args[0]) if args else None
            if config is None:
                return None
            entries = object_entries(config[1])[0]
            name = _string(config[0], entries.get("name")) or hint
            schema = (config[0], entries["schema"]) if "schema" in entries else None
            return (name, config[0], entries.get("func"), schema) if name else None
        local = _local_tool_class(module, constructor)
        if local is not None:
            return local
        if external(package):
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
        api(module, value.child_by_field_name("function")) == ("langchain", "tool")
        and len(args) == 1
        and object_value(module, args[0]) is not None
    )




def _named_tool(module: JsModule, args: list, fallback: str | None):
    """A tool from a library: named by a `name` option if it has one, else by its class/factory."""
    for arg in args:
        config = object_value(module, arg)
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
