# Changelog

## 1.8.1

Fixes from a correctness review of the Phase 6-8 code (pipeline, shared extraction helpers,
LangGraph parser). Each fix has a test that fails on 1.8.0. Default scans of the 27 benchmark repos
are unchanged; see `benchmark/README.md` for the test-code changes.

### Fixed: crash
- **A swarm agent added as `add_node(alice)`** (single argument) crashed the scan (exit 2) when a
  handoff targeted it. Without a swarm, its `interrupt_before` approval was lost.

### Fixed: patterns that were missed without a gap
- **An unrelated function parameter** (`def describe(builder)`) anywhere in a file hid an
  importer's unpaused `builder.compile()`. Shadowing is now checked in the call's own scopes.
- **An imported agent whose tool runs a compiled graph:** the graph was never inlined, because
  imported agents were pulled in after inlining.
- **A single-file scan of an importer** kept a pause that its own unpaused compile removes (a
  directory scan already found the path).
- **Twin factory functions** binding the same variable: a tool instance (`t = Runner()`), a
  wrapped tool (`FunctionTool`, `function_tool`, a Pydantic AI toolset, a `ToolNode`), an ADK or
  AutoGen code executor, and a `handoffs=[worker]` agent are read from the reference's own scope
  (D39). Up to 1.8.0 the first binding in the file won.
- **A swarm handoff tool held in a variable** (`to_bob = create_handoff_tool(...)`) was a tool
  node: a false positive, and the swarm cycle was missed.
- **`tools[1] = run_shell`** on a local tool list now reports the list as modified after
  assignment (`dynamic_tool_list`).
- **`agent: T = create_react_agent(...)`** (an annotated assignment) was skipped.
- **`add_node("b", make())`** read the factory's body instead of the function it returns.
- **`add_node("x", action=fn)`** was read as the single-argument form (wrong gaps, body lost).
- **Same-named tools in twin builders** are still one node, now reported as `duplicate_node_name`.
- **A receiver bound by `for` or `with`** fell back to an outer `w = Safe()`; it is now
  `unresolved_node_action`.
- **Three levels of subgraphs with a join** dropped an edge from the innermost graph.

### Fixed: wrong graph shape
- **Two builders created on one line** (`a = StateGraph(S); b = StateGraph(S)`) were merged; they
  are now keyed `file:line.col`.
- **A node lost to a double name collision** during inlining took another node's edges (the
  `duplicate_node_name` gap was already reported).

## 1.8.0 (roadmap Phase 8)

### Fixed: patterns that were missed without a gap (Phase 8a)
- **Names resolve by Python's scoping rules (D39).** A node action, a tool held in a variable or
  a helper call is looked up in its enclosing functions, then the module, then imports. Up to
  1.7.0 the first `def` of a name anywhere in the file won, so twin builders
  (`def build_sync(): def step...`, `def build_async(): def step...`) both read the first
  `step`: a miss in one order, a false positive in the other.
  - Two definitions in one scope are reported as `ambiguous_definition` (new gap kind);
    `@overload` stubs do not count.
  - `add_node("w", obj.run)` no longer resolves to an unrelated module-level `def run`. It
    resolves when `obj = SomeClass()` of the module, otherwise it is `unresolved_node_action`.
  - A parameter or local variable hides a module def of the same name. A variable assigned from
    a factory that returns one def (`tool = make_tool(...)`) is followed to that def.
- **A rebound imported agent** (`from workers import worker; worker = Agent(handoffs=[worker])`)
  hands off to the import, as Python evaluates it; the local agent is `worker@line`. Up to 1.7.0
  it was a self-loop and the path through the import was lost. Pydantic AI, AutoGen and CrewAI
  references after the rebinding mean the local agent.
- **Lists changed after construction:** OpenAI Agents `x.tools` (and `x.handoffs +=`), Google ADK
  `x.tools` and `x.sub_agents`, set or extended later (`=`, `+=`, `.append`, `.insert`,
  `.extend`), on a local or an imported agent. Up to 1.7.0 the added tools were dropped with no
  gap. An ADK `x.before_tool_callback = cb` set later counts as a guardrail (D5).
- **langgraph-swarm handoffs (D40):** `create_handoff_tool(agent_name="x")` is a handoff to agent
  `x`, not one TOOL node shared by every agent. Swarm loops are now cycles, and the handoff tool is
  no longer a FILE_WRITE sink (keyword `create`, a false positive).
- **Pydantic AI delegation** through a helper the tool calls, and through a dotted module path
  (`pkg.mod.worker.run_sync()`) when `pkg.mod` is a scanned module.
- **LangGraph builders compiled in another file** count toward D34's "every compile pauses" rule,
  both ways: an unpaused compile in the importer reopens the path; a paused compile in the only
  file that compiles clears it.
- **A compiled graph taken from a container** (`GRAPHS["ops"].invoke(...)`): followed for a
  literal key of a module-level dict literal that is never changed, otherwise
  `unresolved_node_action`.
- **Effect on the pinned corpus:** no change in any default scan. In test code, +5 findings and
  +83 gaps; each is labelled in `benchmark/README.md`.

### Fixed: remaining silent gaps (Phase 8b)
- **Swarm loops are reported in every shape (D41).** A handoff edge is never part of a ReAct
  loop, so D38's filter no longer drops a swarm pair where one agent has tools and the other only
  hands back, or where both share a tool.
- **`langgraph_supervisor`** (`create_supervisor`, its handoff and forward-message tools) is
  reported as `unmodeled_framework` (new gap kind) at each call. Up to 1.7.0 it was silent, and its
  handoff tool was a shared FILE_WRITE node.
- **List path maps:** `add_conditional_edges(src, fn, ["a", "b"])` gives an edge to each listed
  node; a computed element is `dynamic_conditional_target`. Up to 1.7.0 the call was one
  `dynamic_conditional_edges` gap and its edges were lost.
- **`function_tool(fn, ...)` called as a function** (OpenAI Agents), inline, in a variable or
  imported, is read like the decorator: `fn`'s body, `name_override`, `needs_approval` and
  guardrails. A lambda is `dynamic_tool_ref`.
- **Framework callables imported under another name** (`function_tool as ft`, `ToolNode as TN`,
  `HumanInTheLoopMiddleware as HITL`, `InterruptOnConfig`, `partial`, Pydantic AI `Tool` and
  toolsets, ADK, AutoGen, Anthropic and raw-loop wrappers) keep their meaning. Up to 1.7.0 an
  aliased approval was ignored (a false positive) and an aliased wrapper was missed.
- **Attribute tool references** (`tools=[obj.attr]`) resolve by D39's rules; an unknown receiver
  next to a same-named function is `unresolved_tool` instead of reading that function.
- **A wrapper rebound inside a function** is no longer followed to a module-level import of the
  same name (ADK, AutoGen, Pydantic AI).
- **Pydantic AI helpers in another file:** an agent the helper runs is resolved in the helper's
  module, so delegation is followed even when the tool's file cannot name the agent (it was a
  `cross_file_agent` gap).
- **TypeScript:** generic node actions and handlers (`humanNode<S, U>`) are read (they were
  `unresolved_node_action`, and their pauses were not seen); every gap names the file its line is
  in (a gap in an imported file carried the importer's name); tool name hints are bare
  identifiers.
- **Effect on the pinned corpus** (against 8a): default scans +2 findings in social-media-agent
  (6 removed through the unread `humanNode`, 8 added now that its body is read) and +1 in
  open_deep_research (a path behind a list path map); gaps -9 by default, -6 with tests. Each
  change is labelled
  in `benchmark/README.md`.

## 1.7.0 (roadmap Phase 7)

### Changed: cyclic delegation through agents that have tools (D38)
- Agents that have tools now take part in cycle detection. Up to 1.6.0 every agent that delegated
  to a tool was left out, to skip LangGraph's ReAct `agent <-> tools` loop. That also hid:
  - handoff loops between agents with tools (OpenAI Agents handoffs, CrewAI coworkers, AutoGen
    teams), such as triage <-> specialist customer-service setups;
  - LangGraph supervisors whose workers have tools.
- Only a two-node LangGraph loop of a model node and its tool executor (a `ToolNode` or a
  hand-written one) is now dropped as a ReAct loop: one of the two has tools, and the other has
  none or shares one. Two LangGraph agents with different tools handing off to each other are
  reported.
- **New findings can fail CI**: on the pinned corpus, 6 new cyclic-delegation findings, all HIGH
  with LOW confidence, which the default `--fail-on HIGH --min-confidence LOW` counts.
- Known trades: a LangGraph supervisor with no tools and a single tool-using worker has the
  ReAct shape and is still missed; a ReAct loop with a third step is reported.
- The CrewAI imported-member over-approximation (D35) now also yields a cycle: in the
  `imported_agents_crewai` fixture, `Support lead <-> Ops engineer`.
- Severity, confidence and the reachable-sink requirement are unchanged.
- Still not covered: a loop through an agent used as a tool (OpenAI Agents `as_tool`, ADK
  `AgentTool`, a Pydantic AI tool running another agent); the rule follows agent-to-agent edges
  only, as before.

## 1.6.0 (roadmap Phase 6)

### Added: Python follows imported agents (Phase 6c; D35)
- An agent imported from another scanned file is pulled into the importing file's graph, with
  its tools and its own references (breadth first, up to 5 pulls, cycle-guarded). This covers:
  - OpenAI Agents handoffs and `as_tool`;
  - Google ADK `sub_agents` and `AgentTool`;
  - AutoGen team participants and `DiGraphBuilder` edges;
  - CrewAI `Crew(agents=...)`;
  - Pydantic AI tool bodies running `x.run` / `run_sync` / `run_stream`.

  Import forms followed: aliases, `mod.x`, re-exports through `__init__`, star imports, and agents
  bound in branches. A cross-file handoff cycle is reported by cyclic-delegation.
- `cross_file_agent` is now reported only when the agent can't be followed:
  - outside the scan;
  - not an agent the scanner recognizes;
  - in a file not analyzed;
  - nested deeper than 5.

  There is exactly one gap per reference. The 17 `cross_file_agent` gaps in adk-samples all
  resolve.
- Fixed silent misses:
  - CrewAI crew members and AutoGen team participants that weren't local agents were dropped;
    they are now followed or reported (`dynamic_crew_agent(s)`, `dynamic_participant(s)`,
    `dynamic_graph_edge`);
  - a variable bound to several agents kept only the first;
  - tool wrappers (`FunctionTool(fn, ...)`, Pydantic AI `Tool(fn, ...)`) imported from another
    file had no body; they are now read there, or reported as `unresolved_tool`;
  - a Pydantic AI `t = Tool(fn, ...)` held in a local variable was not unwrapped.
- Fixed false positive: an OpenAI Agents tool imported from another file lost its
  `needs_approval` and tool guardrails.
- Single-file scans no longer read test code for an imported agent or subgraph unless
  `--include-tests`, matching directory scans.
- Fixtures: `vulnerable/imported_agents_{openai,adk,crewai,autogen,pydantic_ai}/`,
  `safe/imported_agents_shared_tool/`.

### Added: LangGraph subgraphs are inlined (Phase 6b; D34, D36)
- A compiled graph used as a node (inline `b.compile()`, a variable, an import, `mod.attr`, or a
  function returning `b.compile()`), in Python and TypeScript, is inlined under ids
  `<node>/<inner>` (nested `a/b/c`); the node stays as a pass-through, so pauses and trusted
  boundaries on it still apply. A node or tool whose body runs one (`invoke`, `ainvoke`, `stream`,
  `astream`, `batch`, `abatch`; JS `streamEvents`) delegates to it. Single-file scans read an
  imported subgraph's file for inlining only.
- Recursion, nesting past 8 levels, more than 5000 copied nodes and subgraphs out of reach are
  reported as `unresolved_node_action`. Colliding ids get `@<relative/path>` (D36).
- A builder compiled several times pauses at a node only if every compile does.
- Fixed: long chained LangGraph.js builders (`new StateGraph(...).addNode(...)...`) silently lost
  their later nodes and edges (11 of 182 TS graph files in the benchmark corpus).
- Fixed: `Command(graph=Command.PARENT, goto=...)` inside a joined subgraph reported a false
  `undeclared_node`.
- Fixtures: `vulnerable/langgraph_subgraph.py`, `vulnerable/langgraph_subgraph_imported/`,
  `vulnerable/langgraph_subgraph_invoke.py`, `vulnerable/langgraph_subgraph_ts/`,
  `safe/langgraph_subgraph_approved.py`.

### Changed: one graph per LangGraph builder (Phase 6a; D33)
- Each `StateGraph(...)` (Python) / `new StateGraph(...)` (JS) is its own graph, keyed by the file
  and line where it is created. Two builders in one file no longer share `__start__` / `__end__`,
  so lethal-trifecta can no longer combine legs from unrelated graphs (a false positive in 1.5.0).
  Interrupts and approvals apply only in their own builder.
- A file's graphs are joined whenever an edge names a node declared only in another of them (for
  example, edges added in a helper that takes the builder as a parameter), so no path is cut.
- Most `duplicate_node_name` gaps disappear (360 fewer across the benchmark corpus with tests).

### Added: gaps instead of silent empty nodes (Phase 6a; D32)
- `undeclared_node`: an edge to a name no graph declares (it used to become an empty node that
  hid every path through it).
- `unresolved_node_action`: a LangGraph node whose action has no readable body (Python as well as
  JS), labelled `compiled subgraph` for a `builder.compile()`. Subgraphs are inlined in Phase 6b.
- Python node actions now read: `ToolNode` held in a variable, `partial(fn, ...)`,
  `RunnableCallable(fn)`, `RunnableLambda(fn)`, lambdas.
- Python OpenAI Agents: `SandboxAgent` and `RealtimeAgent` are agents and `realtime_handoff` a
  handoff; SandboxAgent `capabilities` become `sandboxShell` / `sandboxFilesystem` tools, as in
  the JS parser (the SDK's default set when absent).
- Fixtures: `vulnerable/langgraph_hidden_actions.py`, `safe/langgraph_two_graphs.py`.
- Benchmark: five application repos pinned (open_deep_research, executive-ai-assistant,
  openai-cs-agents-demo, gpt-researcher, social-media-agent).

## 1.5.0 (roadmap Phase 5)

### Added: SDK tool runners (Phase 5a; D28, D29)
APIs verified against anthropic-sdk-python c7000d8, @anthropic-ai/sdk e737745 and openai-node
92a854a (source read, not executed).
- Anthropic `client.beta.messages.tool_runner(tools=[...])` / `sessions.events.tool_runner`
  (Python) and `toolRunner({tools})` (TypeScript), and OpenAI Node `runTools({tools})`, are agents
  named after the function around the call (D21). Their tools: `@beta_tool` / `@beta_async_tool`
  functions (named by `name=`, else the function), `beta_tool(fn)`, `betaZodTool`, `betaTool`,
  `betaStandardSchemaTool`, `zodFunction`, `new ParsingToolFunction(...)`, `{type: "function",
  function: {function}}`, hand-written runnable tools with `run`, and Python classes deriving from
  `BetaBuiltinFunctionTool` / `BetaRunnableToolset` (their `call`, own or inherited); their bodies
  are scanned. A tool object built from a spread is reported as `dynamic_tool_ref`.
- Schema credit (D20) only where the SDK validates before the function runs: `betaZodTool`,
  `betaStandardSchemaTool` with a zod schema, `zodFunction`. `betaTool`, raw `runTools` functions and
  `@beta_tool` get none.
- SDK tools classified by name (D28): `beta_bash_tool` / `betaBashTool` (code execution), write /
  edit and the memory tool (file write), read / glob / grep (file read), the agent toolset as its
  six tools; classes deriving from the SDK's browser toolset (egress and untrusted source) or
  computer toolset (code execution and untrusted source), also across files; a `confirm` callback is
  reported as `conditional_approval`; MCP helpers as `external_toolset`.
- Tools given by API type (D29), in any parser that reads them: `{"type": "web_search_20250305"}`,
  `web_fetch_*`, `code_execution_*`, `bash_*`, `text_editor_*`, `computer_*`, `memory_*`, and OpenAI's
  `web_search`, `file_search`, `code_interpreter`, `computer_use_preview`, `local_shell`, `shell`,
  `apply_patch` become nodes `api:<type>` classified by type family; `mcp_toolset` / `mcp` are
  `external_toolset`; a schema without a function is `client_implemented_tool`.
- Fixtures: `vulnerable/anthropic_tool_runner.py`, `vulnerable/sdk_runner_ts`,
  `safe/anthropic_tool_runner_allowlist.py`, `safe/sdk_runner_ts_validated`.

### Added: hand-rolled agent loops, Python (Phase 5b; D30, D3)
- A raw OpenAI `chat.completions` / `responses` or Anthropic `messages` call (`create`, `stream`,
  `parse`; also through `beta.` / `with_raw_response.`) with a readable `tools=` list is an agent
  named after the function around it (D21). Tools are the declared schemas (OpenAI chat and
  responses, Anthropic, `openai.pydantic_function_tool` / `pydantic_responses_function_tool`) and
  built-in API types (D29).
- Which code runs for a tool is inferred from a dispatch in the same file, matched only through a
  declared tool name: a dict literal, a `{f.__name__: f ...}` / `{t.name: t ...}` registry,
  `if` / `elif` / `match` on the name, a class instance's `execute` / `run` / `__call__`, a bound
  method, a lambda or a package function. No schema credit.
- **D3 confidence cap**: every finding that rests only on this inferred wiring (no route, trio,
  cycle or tool avoiding it) is capped at MEDIUM confidence, with a note in its evidence. Severity
  is unchanged; the default gate still fails on these findings.
- **Approval**: a tool whose every dispatch sits behind a literal `input()` confirmation that skips
  or aborts it on refusal is a human-in-the-loop boundary (new node flag `confirmed_by_input`).
- Reported: `client_implemented_tool` (no dispatch found), `ambiguous_dispatch`,
  `dynamic_dispatch` (`getattr` / `globals()`), and `dynamic_tool_list` for a pass-through tool
  list only when the same file dispatches by a computed name (framework model adapters stay quiet).
- New corpus pin: `openai/swarm`. Fixtures: `vulnerable/openai_raw_loop.py`,
  `vulnerable/anthropic_raw_loop.py`, `safe/raw_loop_input_approval.py`.
- Internal: the 5a and 5b parsers share `extraction/sdk_base.py` (5a output unchanged).

## 1.4.0 (roadmap Phases 3, 3.5 and 4)

### Added: LangGraph.js and LangChain JS (Phase 4a)
APIs verified against @langchain/langgraph 1.7.7, @langchain/core 1.5.2 and langchain 1.6.10.
- `new StateGraph(...)` graphs, on a variable or chained: `addNode` (all three forms, `ends`),
  `addSequence`, `addEdge` (joins, `START` / `END`), `addConditionalEdges` (object or array path
  map, or `{source, path, pathMap}`), `Command({goto})` and `Send` routing.
- Tools wired with `new ToolNode([...])`, `createReactAgent({tools})`, `createAgent({tools})` and
  `.bindTools([...])` in a node; tool lists followed through constants, spreads and imports. Tools
  defined with `tool(fn, {name, schema})`, `DynamicStructuredTool` / `DynamicTool`, a class with
  `_call`, or a library (named, no body). Bodies are scanned like MCP handlers; zod schemas count as
  for MCP tools (D20). A headless `tool({name, schema})` is reported as `client_implemented_tool`.
- Human approval (D19): `compile({interruptBefore|interruptAfter})`, `interrupt()`,
  `createReactAgent({interruptBefore: ["tools"]})` and `humanInTheLoopMiddleware({interruptOn})`.
  A `when:` predicate does not count and is reported as `conditional_approval`. A tool shared by
  several agents in a file is approved only if every one of them approves it.
- `parse_javascript_source` now runs every TypeScript parser on a file (`extraction/typescript/
  dispatch.py`), reading it once.

### Added: Vercel AI SDK (Phase 4b)
APIs verified against ai 7.1.1 (and 5.0.296 / 4.3.19 for older spellings).
- `generateText({tools})`, `streamText({tools})`, `new ToolLoopAgent({tools})` and
  `new Experimental_Agent({tools})` are agents; the keys of `tools` (followed through constants,
  spreads and imports) name their tools. Tools written with `tool()`, `dynamicTool()`, as a plain
  object, or as a provider tool with an `execute` (scanned); imported tools are named, with no body.
  A tool with no `execute` is reported as `client_implemented_tool`.
- Agent names (D21): an agent object by its variable, a call by the function around it (a route's
  `POST`), else `generateText@<line>`. A call's name only locates it and is not read for
  capability keywords (new `Node.name_is_locator`).
- Schema credit (D20) for `inputSchema` and v4 `parameters`; none for tools in
  `experimental_refineToolInput`.
- Approval (D19) resolved as the SDK resolves it: `toolApproval` (function, or the tool's entry)
  before the tool's `needsApproval`. Functions are reported as `conditional_approval`.
- A tool whose `execute` runs another agent delegates to it.

### Added: tsconfig / jsconfig path aliases (Phase 4b.1)
- TypeScript imports through `compilerOptions.paths` / `baseUrl` (with relative `extends`) resolve
  to the scanned file behind them, for every TypeScript parser (MCP servers included). Next.js
  apps import their tools through `@/`; before, that code was never read.
- An alias that reaches no scanned file is reported as `unresolved_import` (and fails `--strict`)
  instead of passing for a third-party package. `@/`, `~/` and `#` imports always count as aliases.
- `tsconfig*.json` / `jsconfig*.json` are no longer read as MCP manifests (which only added a
  "skipped" note per project).

### Added: OpenAI Agents JS (Phase 4c)
APIs verified against @openai/agents, @openai/agents-core and @openai/agents-openai 0.23.1.
- `new Agent({...})`, `Agent.create({...})`, `new RealtimeAgent({...})` and `new SandboxAgent({...})`
  are agents; `tools`, `handoffs` (`handoff(agent)`, and `x.handoffs = [...]` / `.push(...)` after
  construction) and agents in other files are followed. `tool({parameters, execute})` bodies are
  scanned; a zod `parameters` earns schema credit (D20), a JSON-schema object does not.
- `agent.asTool({toolName})` is a tool delegating to that agent, so its tools are reachable (D27).
- `needsApproval: true` (tools, `asTool`, `shellTool`, `applyPatchTool`, `computerTool`) is a human
  approval (D19); a function is reported as `conditional_approval`. `inputGuardrails` /
  `outputGuardrails` on a tool are a boundary.
- `mcpServers` and `hostedMcpTool(...)` are reported as `external_toolset`.

### Changed: OpenAI built-in tools, agent guardrails, Python parity (D25-D27, D22)
- OpenAI built-in tools are classified by class in both languages (D25): web search and file
  search are untrusted sources only; code interpreter, shells and the sandbox `shell()` are code
  execution; apply-patch and the sandbox `filesystem()` are file writes; computer use is code
  execution and an untrusted source (it reads the screen), so a computer-use agent is now flagged.
- **Agent-level `input_guardrails` / `output_guardrails` no longer clear paths** (D26): the SDK runs
  them only on the first agent's user input and on the final answer, never on a tool result. Tool
  guardrails still count, and can now be declared in `@function_tool(tool_input_guardrails=...)`.
- Python: `@function_tool(needs_approval=True)` and `.as_tool(needs_approval=True)` count as
  approval (D22); `agent.as_tool(...)` delegates to the agent instead of becoming a tool named
  `as_tool` (D27); `mcp_servers` / `HostedMCPTool` are `external_toolset` instead of ignored;
  `handoff(agent=x)`, handoffs set after construction, and generic constructors (`Agent[Ctx](...)`,
  all frameworks) are recognized.

### Added: local factories and providers made in code (D23, D24)
- A tool, `tools` object, tool list or LangGraph.js node given as a call to a function of the
  scanned code (`createDocument({session})`, `getTools()`, `makeNode(1)`), in this file or
  imported, is read through what the function returns: an arrow's expression body or each direct
  `return`, nested factories followed. A tool or node with several possible returns stays reported;
  a tool list is the union of its returns. `Object.values(obj)` lists an object's values. Arguments
  are not substituted. Not yet for the Python parsers.
- `const anthropic = createAnthropic(...)` makes `anthropic.tools.x(...)` that package's provider
  tool (its `execute` scanned, no schema credit), as for the shared `anthropic` export. Before, it
  was reported as `dynamic_tool_ref`.

### Added: Python approvals in prebuilt agents (D22, Phase 4a)
- `create_agent(middleware=[HumanInTheLoopMiddleware(interrupt_on={...})])` and
  `create_react_agent(..., interrupt_before=["tools"])` make the approved tools human-in-the-loop
  boundaries, under the same rules. Before, these approved tools were flagged.

### Fixed
- A finding is reported once when agents in two files share a tool file (each file is analyzed
  as its own graph, so it was reported once per file, in both languages).
- `*.test-d.ts` / `*.spec-d.ts` type-test files are test code and skipped by default.

### Changed: MCP tools are grouped by server (D17, Phase 3.5a)
- Tools registered on one server object are analyzed as one graph, whichever file registers them.
  The server is traced to `new McpServer(...)` / `FastMCP(...)` through variables, imports,
  factory functions, `this.server` and registration functions that take it as a parameter (the
  official `everything` server's layout). On the official servers repo this finds a cross-file
  lethal trifecta (`get-env` with `gzip-file-as-resource`) that per-file analysis missed.
- A tool whose server cannot be traced is analyzed in its own file's graph, as before, and
  reported as the unresolved construct `server_not_traced` (also when one registration function
  serves several servers). Duplicate tool names are now checked per server, across files.
- Fixed: Python FastMCP servers split across files (`mcp` created in one file, `@mcp.tool` in
  another) produced no tools and no warning, and `mcp: FastMCP = FastMCP(...)` (an annotated
  assignment) was not recognized at all.

### Changed: allowlist guards clear only what they check (D18, Phase 3.5b)
- Python allowlist checks follow the TypeScript rule (D15, D16): the input itself must be looked
  up, in the condition of an `if` with a branch that raises, against a collection that is not
  input-derived. Fixed: any `in` comparison plus any `raise` anywhere in a tool or its helpers
  cleared it, so `if ";" in cmd: raise` hid a CRITICAL `subprocess.run(cmd, shell=True)` tool.
  `assert x in ALLOWED` no longer counts (not an `if`; removed by `python -O`).
- A guard directly in a function's body, before any other use of the value, makes that value clean
  for the rest of the function (tool or helper). A tool is a boundary through an allowlist only if
  no tainted input still reaches a dangerous call: a second, unchecked parameter keeps it open.
- Expect new findings on Python code that 1.3 cleared through an unrelated `in` check (one in the
  pinned corpus) and on tools that validate in a separate function (`validate(cmd); run(cmd)`);
  clear a real validator with `trusted_boundaries`.
- D13 relaxed under D18: a TypeScript tool with at least one constrained zod parameter is a
  boundary when its free-text parameters reach no dangerous call, provided the handler was
  resolved and scanned in full. Before, one free string kept it open whatever it did.
- Fixed, both languages: when the 100-helper budget ran out, an allowlist guard still made the
  tool a boundary, though an unchecked input could reach a dangerous call in an unread helper.
  A guard no longer counts once the scan is truncated (`analysis_limit` is reported as before).


### Added: TypeScript / JavaScript MCP servers
APIs verified against `@modelcontextprotocol/sdk` 1.32.2 and `@modelcontextprotocol/server` 2.4.0.
- `server.registerTool(name, config, handler)` and the 1.x `server.tool(...)` overloads, in
  `.ts .tsx .mts .cts .js .jsx .mjs .cjs` files. Names, configs, schemas and handlers may be inline
  or constants, including imported ones (relative imports, re-exports, namespace and default
  imports, `require`). Handlers may be arrows, functions, `this.method`, `wrap(fn)` or `fn.bind()`.
- Tool bodies are scanned like Python ones: calls are canonicalized through imports
  (`import { execSync } from "node:child_process"` is `child_process.execSync`; a local `request()`
  or `pattern.exec()` never matches), the input is followed through destructuring, assignments,
  callbacks and into helpers, local classes and `this.` methods to a fixpoint, and secret-looking
  `process.env` reads count as credential access.
- Zod input schemas (D13, D14): constrained parameters (`z.enum`, `z.literal`, anchored
  `.regex()`; numbers and booleans) are not tainted, and a tool whose parameters are all constrained
  is a trust boundary. `if (!ALLOWED.has(input)) throw` is an allowlist check (D15, D16).
- Fix advice for TypeScript findings names TypeScript controls (`z.enum`, `execFile`,
  `ALLOWED_HOSTS.has(url.hostname)`), not Python ones.
- The low-level `setRequestHandler`, task tools, runtime-computed names, handlers that cannot be
  found, registrations in files that do not import the SDK, and syntax errors are reported as
  unresolved constructs.
- Optional extra `agent-boundary-scan[ts]` (tree-sitter, D1). Without it TypeScript/JavaScript files
  are counted and reported as skipped (`typescript_not_analyzed`), which `--strict` treats as a gap.
  The GitHub Action installs the extra.

### Changed (internal)
- Call-signature tables moved out of `graph/classify.py` into per-language tables
  (`graph/call_tables.py`), selected by the new `Node.language`. Python classification and every
  existing fixture's output are unchanged (golden snapshot byte-identical).
- Python-only boundary call names (`.validate`, `interrupt()`, `re.match`) no longer apply to
  JavaScript nodes.

## 1.3.0

### Added (roadmap Phase 2): three more frameworks
APIs verified against pydantic-ai-slim 2.79.0, autogen-agentchat 0.7.5 and google-adk 2.16.0.
- **Pydantic AI**: `Agent(tools=, toolsets=)`, `@agent.tool` / `@agent.tool_plain`, `Tool(...)`,
  `FunctionToolset`, agent delegation from inside a tool (`other.run(...)`).
- **AutoGen AgentChat**: `AssistantAgent(tools=, handoffs=)`, `FunctionTool`, `CodeExecutorAgent`,
  teams (shared conversation), `DiGraphBuilder` edges.
- **Google ADK**: `Agent`/`LlmAgent` and Sequential/Parallel/Loop agents, `tools=`, `sub_agents=`,
  `AgentTool`, `code_executor=`, built-in search and URL tools.
- Declared approval gates are human-in-the-loop boundaries (D10): `requires_approval=True`,
  `ApprovalRequiredToolset`, `approval_func=`, `require_confirmation=True`. ADK
  `before_tool_callback` is a declared guardrail (D5). Code executors are CODE_EXEC even when
  sandboxed (D11).
- Framework-injected context parameters (`RunContext`, `RunContextWrapper`, `ToolContext`,
  `CancellationToken`) are no longer treated as model input.
- MCP toolsets/workbenches and agents imported from other files are reported (`external_toolset`,
  `cross_file_agent`) instead of being silently missed.

### Fixed
- The OpenAI Agents parser claimed files of other frameworks that also import a local `agents`
  package (an ADK or Pydantic AI app's own `agents/` module).
- Cyclic delegation ignores data-flow edges (a result returning to its caller, shared context), as
  rule 3's definition says; previously only latent, it would have flagged every ADK parent/sub-agent
  pair and every AutoGen team.

### Added (roadmap Phase 1)
- **Cross-file resolution.** Imports resolve against the scan's own Python files, so a tool or helper
  defined in another file is analyzed from its real body and its finding points at that file.
  Supports `from x import y [as z]`, relative imports, `import x as m` / `m.f`, submodule imports and
  `__init__` re-exports. A directory scan indexes its tree; a single-file scan indexes the file's own
  directory. Ambiguous or missing project imports that hide a tool are reported, never guessed.
- **`self.method()` calls** inside tool classes are followed, including taint into the method's
  parameters (static methods handled).
- **Join edges** `add_edge(["a", "b"], "c")` and conditional endpoints `"a" if x else "b"` are
  modelled instead of reported as unresolved.
- Each `.py` file is parsed once and shared by all framework parsers (scans about 2x faster);
  framework parsers are listed in one registry with their import gates.
- Multi-file fixtures (`fixtures/*/cross_file_app*`).

### Fixed
- A construct seen by two framework parsers was reported twice as unresolved.

### Fixed (architecture review, docs/ROADMAP.md Phase 0.5)
- **Long attack paths were silently missed.** Taint analysis enumerated paths with a 12-edge cutoff
  it never reported, so a fetch feeding a shell through 12+ intermediate nodes gave no finding even
  under `--strict`. It is now exact reachability with no length limit, and faster on real repos.
- **Cyclic delegation could hang and silently drop findings.** A fully connected 12-agent graph did
  not finish in 100s, and only 50 cycles were ever kept. Loops are now reported once per group of
  agents that can all delegate to each other, with an example cycle, in linear time.
- **Command injection through a helper was missed.** `run(cmd)` calling `_exec(cmd)` that runs a
  shell produced no finding: taint now follows a tool's input into local helpers. A tool's `*args`
  and `**kwargs` now count as input. Exhausting the 100-helper budget is reported.
- **Overstated confidence.** Confidence came from a node's best signal of any kind, so a keyword
  guess (`shell_...` -> CODE_EXEC) could be reported CRITICAL with HIGH confidence. Findings now
  take the confidence of the capability that sets their severity, and list every capability's
  severity/confidence (`capability_scores`); the CI gate trips on any of them. A hardcoded command
  no longer raises a sink's severity.
- **Overrides were silent.** Findings cleared by `trusted_boundaries` are now reported as suppressed
  (console, JSON `suppressed`, SARIF `suppressions`), never affecting the exit code.
- **Self-contradicting findings.** One capability ranking is now shared, so a finding's CWE,
  severity and fix advice always describe the same capability.
- Findings with equal severity and confidence are ordered deterministically by location.

- Remediation advice now leads with removing, containing or validating a capability; human approval
  is offered last, since approval prompts are easy to rubber-stamp.
- Golden snapshot test pins every fixture's full output.
- CI runs on Linux, macOS and Windows, and runs the GitHub Action itself against fixtures.
- Benchmark repos pinned to exact commits, with a recorded baseline.
- `docs/ROADMAP.md`: plan and signed-off decisions for v1.3–v1.4.

## 1.2.0

### Detection
- Resolve tool lists held in a variable (`tools = [...]`, `a + b`, `*splat`, tuples) for LangGraph,
  OpenAI Agents and CrewAI. A mutated or reassigned list links its visible part and reports the rest
  as unresolved. Previously these scanned clean even with a shell tool attached.
- Analyze class-based tools (`BaseTool` / `StructuredTool` subclasses) from their `_run` / `_arun`
  body, and tool instances held in variables (`t = MyTool()`); `self` is no longer treated as input.
- `git checkout` is no longer classified as a purchase (keyword veto).

### Output
- Every finding has a `fix:` line (`remediation` in JSON, `properties.remediation` in SARIF).
- The console cross-references a tool's `confused-deputy` and `tool-injection` findings and no longer
  prints the internal `__mcp_client__` id.
- Unresolved constructs are listed with file and line; an empty scan says so.

### CLI and config
- `--min-confidence` (CI gate ignores findings below a confidence floor; they are still reported).
- `--strict` (also fail on no files scanned, unresolved constructs, or truncated enumeration).
- `--include-tests`: directory scans now skip test code by default.
- `--version`. A missing/unreadable `--config` is a clean exit 2; unknown config keys warn.
- GitHub Action gains `min-confidence` and `strict` inputs.

### Fixes
- A scan root under any directory named `env`, `build`, `dist` or `venv` scanned zero files.
- README benchmark claim corrected with re-measured results.
