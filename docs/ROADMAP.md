# Roadmap: expanding reach (v1.3 – v1.8)

Approved 2026-12-05. Goal: cover more of the code people actually build agents with (more Python
frameworks, TypeScript/JavaScript, hand-rolled loops, multi-file projects) without regressing the
precision or determinism of what already works. `DESIGN.md` stays the source of truth for decisions
once they ship; this file tracks the plan and its status.

**Status: closed with 1.8.0 (2026-12-20).** Every phase is done. Work not done here is listed in
README "Future work"; a new roadmap starts from that list. 1.8.1 (2026-12-20) is a patch from a
correctness review of the Phase 6-8 code (15 fixes, see CHANGELOG); it adds no design decisions.

## Signed-off decisions

| # | Decision | Choice |
|---|---|---|
| D1 | TypeScript parser dependency | tree-sitter as an **optional extra** (`pip install agent-boundary-scan[ts]`). Without it, TS/JS files are counted and reported as skipped; `--strict` treats that as a gap. Verified to install and parse on Python 3.11 and 3.14 (macOS); Windows checked in CI. |
| D2 | Cross-file reach of a single-file scan | A directory scan indexes the whole tree; a single-file scan indexes only its own directory. |
| D3 | Hand-rolled agent loops | Findings whose wiring is inferred (not declared by a framework) are capped at **MEDIUM** confidence. |
| D4 | TS schema validation as a boundary | `z.enum(...)` / `z.literal(...)` / `.regex(...)` on a handler parameter counts as an allowlist check (`has_allowlist_check`). A plain `z.string()` does not. |
| D5 | Google ADK `before_tool_callback` | Counts as a declared guardrail (`has_sdk_guardrail`), like the OpenAI Agents SDK's guardrails: trusted as declared, implementation not verified. |
| D6 | Versions | 1.3.0 after Phase 2, 1.4.0 after Phase 4 (and Phase 3.5, D17/D18), 1.5.0 after Phase 5. Phase 6 was design-only; its implementation (D32-D36, approved 2026-12-17) ships as 1.6.0. |
| D7 | Finding confidence (review item 2) | A finding takes the confidence of the capability that sets its severity (min with the source's), not the node's best signal. Restores the documented meaning of confidence. |
| D8 | Override audit trail (review item 3) | Findings cleared by `trusted_boundaries` are reported as suppressed: JSON `suppressed` list, SARIF `suppressions`, console count. They never affect the exit code. |
| D9 | Node identity (review item 8; superseded by D36, 2026-12-17) | Add a `qualified_id` (file/graph-qualified) alongside the existing `id`, keeping 1.x JSON/SARIF compatible. Changing `id` itself would be a 2.0 change. |
| D10 | Framework approval gates | Pydantic AI `requires_approval=True` / `ApprovalRequiredToolset`, AutoGen `CodeExecutorAgent(approval_func=...)` and ADK `FunctionTool(require_confirmation=True)` count as human-in-the-loop boundaries (`is_interrupt_point`), like LangGraph `interrupt_before`: trusted as declared; cleared findings stay visible only via override audit if overridden, and fix advice already ranks approval last. |
| D11 | Sandboxed code executors | Docker / container / ADK `BuiltInCodeExecutor` / Vertex / GKE executors are still CODE_EXEC (model-chosen code runs; sandboxes have escapes and network access). The evidence names the executor so a reviewer can see it is sandboxed. |
| D12 | AG2 | AG2 1.x (the fork with a new `ag2` package) is future work, not Phase 2. Phase 2 covers Microsoft AutoGen AgentChat. |
| D13 | When a zod input schema makes a tool a boundary (refines D4; relaxed under D18, approved 2026-12-06) | A constrained parameter is not tainted. The tool is a trust boundary if every parameter is constrained, a number or a boolean, and at least one is constrained. With free strings as well, it is one only if the handler was scanned in full and no free string reaches a dangerous call (originally: one free string kept the tool open). |
| D14 | Which `.regex()` constrains (refines D4) | Only a literal regex anchored `^...$`, without the `m` flag; match-anything bodies and top-level alternation do not count. |
| D15 | Which `.includes()` / `.has()` is an allowlist check | Only when the tool input is the value looked up (`ALLOWED.includes(x)`), not `x.includes(";")`. Python's `in` check is unchanged. |
| D16 | Shape of a TS allowlist guard (refines D15, from corpus testing) | The lookup must be in the condition of an `if` with a branch that throws. Data filtering and searches no longer clear a tool. |
| D17 | MCP tools are grouped by server (approved 2026-12-05) | Tools registered on the same server object share one graph and one client hub, across files and in both languages. The server is traced from where it is created through calls and imports; a tool whose server cannot be traced stays in its file's graph and is reported (`server_not_traced`). No package-level guessing. Lands before 1.4.0. |
| D18 | A guard clears only the value it checks (approved 2026-12-05; Python parity with D15/D16 approved 2026-12-06) | A top-level `if <input not in allowlist>: reject` before any other use marks that value clean, in the function where it appears (the tool, or a helper checking its own parameter first). A tool is a boundary through an allowlist only if it has such a guard and no tainted input still reaches a dangerous call. Same rule for Python and TypeScript; Python allowlist checks follow D15/D16 first. Lands before 1.4.0. |
| D19 | Which approvals count as a human checkpoint (approved 2026-12-07) | Only an unconditional approval visible in code: `needsApproval: true`, `toolApproval: {x: "user-approval"}`, `interruptOn: {x: true}` or a settings object without `when`, `interruptBefore` / `interruptAfter`, `interrupt()`. An approval decided by a function (`needsApproval: fn`, `when:`) does not count; the evidence notes it. Approval configured per agent (middleware) clears a tool only if every agent in the file that uses the tool approves it. |
| D20 | Schema checks in agent tools (approved 2026-12-07) | LangChain JS `tool()`, AI SDK `tool()` and OpenAI Agents JS `tool()` validate arguments before the tool runs (verified in @langchain/core 1.5.2, ai 7.1.1, @openai/agents-core 0.23.1), so D13 as relaxed applies. A tool with AI SDK `experimental_refineToolInput` gets no schema credit (it rewrites input after validation). |
| D21 | Names of agents without a variable (approved 2026-12-07) | `Agent` / `ToolLoopAgent` / `createAgent` / `createReactAgent` take their variable's name, as in Python. A `generateText` / `streamText` call takes its enclosing function's name (e.g. `POST`); with none, `generateText@<line>`. |
| D22 | Python parity for approvals (approved 2026-12-07) | LangChain `HumanInTheLoopMiddleware(interrupt_on=...)` (4a) and OpenAI Agents `needs_approval=True` (4c) count under D19. Python `interrupt_on` has no `when`; `True` or a config counts, `False` does not. |
| D23 | Following local factories (approved 2026-12-08) | A tool, tool list or graph node given as a call to a function of the scanned code (`createDocument({session})`, `getTools()`, `makeNode(1)`) is read through what the function returns: an arrow's expression body or each direct `return`, nested factories followed up to 8 levels. One tool / node needs exactly one returned definition (else reported); a tool list is the union of every return (`[...]`, an object's values, `Object.values(obj)`), computed parts still reported. Arguments are not substituted. Applies only where nothing was found before, so a wrapper call keeps scanning the function passed to it. AI SDK and LangGraph.js; Python parity logged for later (no corpus evidence). |
| D24 | Providers created in code (approved 2026-12-08) | `const anthropic = createAnthropic(...)` makes `anthropic.tools.x(...)` that package's provider tool: its `execute` is scanned, with no schema credit. Fixes a 4b gap (reported as `dynamic_tool_ref`). |
| D25 | OpenAI built-in tools (approved 2026-12-08) | Classified by tool class in both languages: web search and file search are untrusted sources only (the query goes to OpenAI; file search returns retrieved documents); code interpreter, a local or hosted shell and the sandbox `shell()` are code execution (D11: sandboxes count); apply-patch and the sandbox `filesystem()` are file writes; computer use is code execution and an untrusted source (it reads the screen); image generation is neither. Hosted MCP tools and `mcpServers` / `mcp_servers` are `external_toolset`. |
| D26 | Agent-level SDK guardrails are not boundaries (approved 2026-12-08) | OpenAI Agents input guardrails run only on the first agent's user input and output guardrails only on the final answer (`agent.ts`, `run.ts` in @openai/agents-core 0.23.1; same in Python): neither sees a tool result before the next tool call. So `input_guardrails` / `output_guardrails` on an agent no longer clear paths (Python changed; findings can only increase). Tool-level guardrails still count: they run on that tool's arguments / result. |
| D27 | OpenAI Agents parity fixes (approved 2026-12-08) | `agent.as_tool(...)` / `agent.asTool(...)` is a tool node (its `tool_name` / `toolName`, else the agent's) that delegates to the agent, so the sub-agent's tools are reachable; before, Python made one node literally named `as_tool`. Python `mcp_servers=[...]` is reported as `external_toolset` instead of ignored. |
| D28 | SDK tool runners (approved 2026-12-16) | Anthropic `tool_runner(tools=[...])` (Python: `@beta_tool` / `@beta_async_tool` functions) and `toolRunner({tools})` (TS: `betaZodTool`, `betaTool`, `betaStandardSchemaTool`), and OpenAI Node `runTools({tools})` (`zodFunction`, `{type: "function", function: {function}}`) declare which function runs for each tool, so they are modeled like an agent framework, without the D3 cap. Schema credit (D20) only where the runner validates arguments before the function runs: `betaZodTool`, `betaStandardSchemaTool` (when the schema is zod), `zodFunction`. None for `betaTool` (its `parse` is a type cast), a raw `runTools` function (`JSON.parse` checks syntax only) or `@beta_tool` (pydantic `validate_call` checks type hints; the scanner has no Python type-hint credit). SDK tools are classified by factory or class, as D25: bash -> code execution; write / edit and memory -> file write; read / glob / grep -> file read; the agent toolset is its six tools; the browser toolset fetches pages (egress and untrusted source); the computer toolset is code execution and an untrusted source; MCP helpers are `external_toolset`. A toolset's `confirm` callback is `conditional_approval` (D19). |
| D29 | API tool types (approved 2026-12-16) | A tool given as an object with a literal built-in `type` (Anthropic `web_search_*`, `web_fetch_*`, `code_execution_*`, `bash_*`, `text_editor_*`, `computer_*`, `memory_*`; OpenAI `web_search[_preview]`, `file_search`, `code_interpreter`, `computer[_use_preview]`, `local_shell`, `shell`, `apply_patch`, `mcp`) is a TOOL node named `api:<type>`, classified by type family as D25 (`mcp` is `external_toolset`). The `api:` prefix keeps the table from matching a user's own function of the same name. |
| D30 | Hand-rolled loops (approved 2026-12-16; Phase 5b; refined by D31) | An OpenAI `chat.completions.create` / `responses.create` or Anthropic `messages.create` call whose `tools` can be read is an agent named per D21. Its tools are matched to functions through a dispatch in the same file (literal dict, comprehension registry over a readable list, `if` / `match` on the tool name, a class's `execute` / `run`); every finding through these nodes is capped at MEDIUM confidence (D3). `getattr` / `globals()` dispatch is reported as a gap. `tools=` that is a parameter of the enclosing function is a pass-through (a framework's model adapter): reported as `dynamic_tool_list` only when the same function also dispatches tool calls, otherwise not modeled. An `input()` confirmation in the loop that skips or aborts the dispatch on refusal counts as human approval (a new signal for the existing human-in-the-loop boundary); only that literal shape counts. |
| D31 | D30 refinements (approved 2026-12-17, from the 5b reconnaissance) | (1) A pass-through tool list is reported as `dynamic_tool_list` when the same **file** (not function) dispatches by a computed name: 0 of 38 corpus pass-throughs had a dispatch in the same function, 1 (swarm `core.py`, a real loop) in the same file, no adapter. Any tool list that cannot be read at all (a parameter, `**params`, a computed value) follows this rule. (2) `input()` approval: the reply compared with a string literal or literal collection (directly or via a variable, `.strip()` / `.lower()` allowed), either `if reply != "y": continue/break/return/raise` before the dispatch or the dispatch inside `if reply == "y":`; a tool counts only if every dispatch site is covered. (3) The D3 cap marks every node a raw loop produces, `api:` types included; a finding is capped when no route / connected trio / cycle / tool avoids marked nodes; it applies to all five rules. (4) Python only; TypeScript loops and swarm's `Agent(functions=...)` are future work. |
| D32 | No silent placeholder nodes (approved 2026-12-17; Phase 6a) | An edge endpoint no extraction declares is reported as `undeclared_node`; a LangGraph node action that cannot be resolved to a body is reported as `unresolved_node_action` (Python as well as TypeScript). Parity fixes in the same step: Python `SandboxAgent`, `ToolNode` held in a variable, `partial(fn, ...)` / `RunnableCallable(fn, ...)` resolve to `fn`. Added at the 6a review (approved 2026-12-17): a Python SandboxAgent's `capabilities` are modeled as in JS (D25). |
| D33 | One graph per LangGraph builder (approved 2026-12-17; Phase 6a) | Each `StateGraph(...)` builder is its own analysis unit, keyed by where it is created (like D17's server key); START/END no longer join unrelated graphs in one file. Builders join through subgraphs (D34), and (approved 2026-12-17 at the 6a review) a file's graphs also join when an edge names a node declared only in another graph of that file, such as edges added in a helper that takes the builder as a parameter, so no path is cut. |
| D34 | Subgraphs inlined (approved 2026-12-17; Phase 6b) | A compiled graph given as a node (same file or imported) is inlined under ids `name/inner`: edges into `name` go to its entry nodes, its exit nodes lead to `name`'s successors. Approved at the 6b review (2026-12-18): the container node is kept as a pass-through (so its pauses and `trusted_boundaries` still apply), an inlined builder is not also analyzed on its own unless a copy was cut short or it was joined into another unit, and a builder compiled several times pauses only where every compile pauses. A node body calling `subgraph.invoke(...)` (or `ainvoke`/`stream`) delegates to it: DELEGATION edges to its entries and DATA_FLOW back, like a tool. |
| D35 | Python follows imported agents (approved 2026-12-17; Phase 6c; departures approved 2026-12-19 at the 6c review: Pydantic AI `x.run()` delegation as a weak reference, CrewAI imported members assumed to delegate, the defining file still analyzed alone, shared tools approved only if both sides approve, every binding of a rebound agent variable kept as `var@line`, single-file scans never read test code) | Handoffs, `sub_agents`, `AgentTool`, `as_tool`, team participants and `Crew(agents=...)` naming an agent defined in another scanned file pull that agent, its tools and its own references into the referencing file's graph (hop-limited, cycle-guarded), as TypeScript already does. `cross_file_agent` is reported only where resolution fails. |
| D36 | Node ids on collision (approved 2026-12-17; Phase 6b) | Ids stay names; a pulled-in or inlined node whose id collides with a different node is suffixed `@relative/path.py` (D21's convention). No JSON/SARIF schema change. Supersedes D9's separate `qualified_id`. |
| D37 | Agent to in-repo MCP server (2026-12-17: deferred) | Not linked in Phase 6: 4 literal stdio cases in 27 repos, all already visible gaps, and the server's sinks are already reported through the client hub. Kept in future work. |
| D38 | Cyclic delegation through agents that have tools (approved 2026-12-19: option (b), refined the same day after review; Phase 7, version 1.7.0) | An agent is no longer left out of cycle detection for having tools; only trust-boundary nodes are. Instead, a strongly connected component is dropped as a ReAct tool loop only when it has exactly two members, both LangGraph nodes (Python or JS), and at least one of them delegates to a TOOL, where either the other has no tools or the two share a tool (the `agent <-> tools` shape: a model node and a `ToolNode` or hand-written executor). Two LangGraph nodes with different tools are peers, and their loop is reported. Every other cycle that reaches a sink is reported, so handoff loops between agents with tools (OpenAI Agents handoffs, CrewAI coworkers, AutoGen teams) and LangGraph supervisors with two or more tool-using workers are found. Severity, confidence and the sink requirement are unchanged. Known trade: a LangGraph supervisor with no tools and a single tool-using worker has the ReAct shape and is still missed; a ReAct loop with a third step (agent -> tools -> reflect -> agent) is reported. Not covered: delegation through a tool (OpenAI Agents `as_tool`, ADK `AgentTool`, a Pydantic AI tool running another agent) is `agent -> TOOL -> agent`, and the rule only follows agent-to-agent edges, as before. |
| D39 | Scope-aware name resolution (approved 2026-12-19; Phase 8a) | A bare name resolves as Python resolves it: in the use site's enclosing functions (innermost first), then at module level. A `def` nested in a function that does not enclose the use site is never used; before, the first `def` of a name anywhere in the file won. Two definitions in one scope keep first-wins and are reported as `ambiguous_definition` (a new gap kind). A class method is reached only through `self.` / `cls.` in its class, or through a receiver assigned from a class defined in the module (`w = Worker()`). Any other `obj.attr` node action is `unresolved_node_action`, instead of resolving to a same-named function. |
| D40 | Swarm handoff tools (approved 2026-12-19; Phase 8a) | Python langgraph-swarm `create_handoff_tool(agent_name="x")` in an agent's tools is a handoff edge from that agent to `x`, like OpenAI Agents handoffs, instead of one shared TOOL node for every agent. Swarm loops become cycles, and the tool's name no longer makes it a FILE_WRITE sink (keyword `create`). A name that matches no agent is `undeclared_node` (D32). LangGraph.js `createHandoffTool` stays future work. |
| D41 | Handoff edges are not ReAct edges (approved 2026-12-19 at the 8a review; Phase 8b) | D38's ReAct filter drops a two-member LangGraph cycle only when neither direction between the two is a handoff edge (an edge marked `handoff`, set by the D40 swarm handoffs). A swarm pair where one agent has only a handoff back, or where both share a tool, is reported. The agent <-> ToolNode loop the filter exists for has no handoff edge and is still dropped. |

## Gates every phase must pass before it is "done"

1. **Unit tests first**: a positive and a negative test for every pattern the phase claims.
2. **Edge cases**: aliasing, re-exports, syntax errors, empty/huge files, encodings, import cycles,
   deep nesting, mixed-framework files, as applicable to the phase.
3. **Fixtures**: at least one vulnerable and one safe fixture per new parser (guard test enforces).
4. **Mutation checks**: disabling each new mechanism makes at least one test fail.
5. **Golden snapshot** (`tests/golden/`): existing fixtures produce identical output unless the
   change is intended, and every intended change is listed in the phase report.
6. **Real-repo triage**: pinned public repos are scanned; every new finding is labelled true or
   false positive and recorded in `benchmark/README.md`.
7. **InjecAgent recall** does not drop below 44% (sinks) / 76% (sources).
8. **Determinism**: identical output across runs and hash seeds.
9. **Performance**: corpus scan time stays within 1.5x of the previous phase.
10. **CI**: Linux, macOS and Windows on Python 3.11 / 3.12, plus the GitHub Action self-test.
11. **Docs**: README, DESIGN.md, CLAUDE.md and CHANGELOG updated in the same change.

At the end of each phase: stop, report results against these gates, hand over commit commands.

## Phases

### Phase 0 — Baseline and CI  *(done 2026-12-05; CI green on Linux, macOS, Windows and the Action self-test)*
- Golden snapshot of every fixture's findings and unresolved constructs.
- Pinned corpus commits so real-repo results are reproducible.
- CI on Windows and macOS; a job that runs the Action itself (`uses: ./`).
- Remediation advice leads with remove / sandbox / validate, not human approval (approval is easy to
  rubber-stamp).

### Phase 0.5 — Architecture review fixes  *(done 2026-12-05; CI green on all 7 jobs, commit 57eb04e)*
Senior-level review of the codebase on 2026-12-05 (about 3,900 lines). The stage design (extract
evidence -> classify -> graph -> boundaries -> taint -> rules -> report), the framework-neutral IR,
determinism and gap reporting are sound and stay. Four defects were reproduced and are fixed here,
each with a failing test first:

1. **Silent false negative on long paths.** Taint enumeration used `all_simple_paths` with a
   12-edge cutoff and did not report hitting it: a fetch feeding a shell through 12+ intermediate
   nodes produced no finding even under `--strict`. Replace enumeration with reachability on the
   graph minus trust-boundary nodes (exact, linear, no cutoff); keep one shortest example path.
2. **Overstated confidence.** Confidence was the node's best signal, so a CRITICAL severity derived
   from a LOW keyword guess (`shell_status_report`, an HTTP POST) was reported HIGH confidence.
   Track confidence per capability (D7).
3. **Missing override audit trail.** DESIGN.md §3 promised override-cleared findings are labeled;
   they vanished from every output. Report them as suppressed (D8).
4. **Self-contradicting findings.** Three tables ranked capability danger differently, so a tool
   that writes files and posts to the network got CWE-918 (SSRF) with file-path fix advice. One
   canonical ranking.

Found and fixed while working on these (same defect classes):

- Cyclic delegation enumerated every elementary cycle (exponential; a fully connected 12-agent
  graph did not finish in 100s) and silently kept 50. Now one finding per strongly connected group.
- Taint was not followed into local helpers, so `run(cmd) -> _exec(cmd) -> shell` was missed
  entirely; a tool's `*args`/`**kwargs` were not treated as input; exhausting the 100-helper budget
  was silent.
- A hardcoded command (`subprocess.run("uptime")`) raised a sink's severity to CRITICAL even when
  the exploitable capability was something else.

Structural items from the same review, done at the start of Phase 1 as pure refactors (the golden
snapshot must stay byte-identical):

5. Parse each file once and share it across parsers (today each `.py` file is parsed four times).
6. A parser registry where each parser declares its import gate, replacing two hard-coded lists.
7. Language-tagged call evidence and per-language call tables, split out of `classify.py`.
9. Typed boundary evidence instead of one boolean flag per framework on `Node`.

Item 8 (qualified node ids, D9) lands with Phase 1, which needs it. Minor cleanups: `engine.py`
importing a private helper from `classify.py`; the cross-parser merge silently dropping duplicate
nodes; docstrings that claim mitigated paths are reported.

### Phase 1 — Cross-file symbol resolution (Python)  *(done 2026-12-05; CI green on all 7 jobs, commit e34499c)*

Replanned at the start of the phase (changes to the agreed plan, with reasons):
- Review item 9 (typed boundary evidence) dropped: D4 and D5 map onto the existing
  `has_allowlist_check` / `has_sdk_guardrail` fields, so no new boundary fields are coming.
- Review item 7 (language-tagged call tables) moved to the start of Phase 3, the first phase that
  needs it.
- D9 (`qualified_id`) moved to Phase 6: analysis stays one graph per file and an imported tool keeps
  the name it is referenced by, so only graph merging needs qualified ids. The decision stands.

Delivered: items 5 (parse once) and 6 (parser registry) as behavior-preserving refactors (golden
byte-identical, real-repo JSON identical, scans ~2x faster); import resolution; `self.` methods;
join and conditional edges. The Phase 0 note claiming 8 `add_edge` list cases was wrong: 3 of
langgraph's 8 `dynamic_edge` items were lists, 1 a conditional; the other 4 are runtime-computed.
- Project index of functions and classes per module; resolve `from x import Y`, `as` aliases,
  relative imports, `import x as m; m.Y`, and `__init__` re-exports, with cycle guards and a hop
  limit. Ambiguous or missing targets are reported as Unresolved, never guessed.
- An imported tool's body is analyzed with its own module's helpers; the finding points to the file
  that defines it.
- Follow `self.method()` calls within a tool class.

### Phase 2 — Pydantic AI, AutoGen, Google ADK  *(done 2026-12-05; CI green on all 7 jobs, commit 2e5fabe; version 1.3.0)*

APIs verified 2026-12-05 against the published wheels (source read, not executed):
pydantic-ai-slim 2.79.0, autogen-agentchat / autogen-core / autogen-ext 0.7.5, google-adk 2.16.0.
- Verify each framework's current API (docs + source at a pinned version) before writing a parser.
- Pydantic AI: `Agent(tools=...)`, `@agent.tool`, `@agent.tool_plain`.
- AutoGen: `AssistantAgent(tools=...)`, `FunctionTool`, teams and handoffs, local code executors as a
  CODE_EXEC sink.
- Google ADK: `Agent` / `LlmAgent` with `tools=` and `sub_agents=`, `AgentTool`, built-in code
  execution, `before_tool_callback` (D5).
- Import-gated: a matrix test checks no parser picks up another framework's `Agent`.

### Phase 3 — TypeScript / JavaScript MCP servers  *(done 2026-12-06; CI green on all 9 jobs, commit c2d4c9b; D13-D16 signed off during the phase)*
- tree-sitter optional extra (D1). Discovery: `.ts .tsx .mts .cts .js .jsx .mjs .cjs`; skip
  `node_modules`, `dist`, `.next`, `*.d.ts`, `*.min.js`; tests are `*.test.*`, `*.spec.*`, `__tests__`.
- `server.tool(...)` and `server.registerTool(...)` with inline or named handlers; the low-level
  `setRequestHandler` form is reported as Unresolved.
- Imports resolved to canonical names (`node:child_process`, `require`, `import * as`). Separate JS
  call tables in the classifier, selected by language, so Python classification cannot change.
- Handler input taint (destructured params, template literals); `throw` = rejection;
  `.includes()` / `.has()` = allowlist; zod per D4.

### Phase 3.5 — MCP server grouping and per-value guards (D17, D18; before 1.4.0)  *(done 2026-12-06; CI green on all 9 jobs, commit 075b6dc; D17 and D18 signed off, Python parity approved)*

**Graph units.** Today the unit of analysis is the file. This phase adds a second unit, the MCP
server: every tool registered on one server object, wherever it is registered. Phase 6 adds the
third, the application (agents and the servers they connect to). Agents stay one graph per file
here; nothing below presumes how Phase 6 merges them.

**3.5a, grouping by server (D17).**
- Extraction records, for each MCP tool, a server key: the file and line where the server object
  is created (`new McpServer(...)`, `FastMCP(...)`). The key is found by following the object from
  that line: through variables, imports of it (`from .server import mcp`), and arguments to
  functions that register tools on their parameter (`registerTools(server)` in the official
  `everything` server, two levels deep). Tracing reuses the existing resolvers
  (`extraction/project.py`, `JsProject`) and their hop limits.
- `pipeline.scan_path` extracts every file first, then builds one graph per server key from those
  tools, and one graph per file from everything else. A tool appears in exactly one graph, so no
  finding is reported twice. Graph construction, rules and reports are unchanged.
- A tool whose server cannot be traced stays in its file's graph and adds a `server_not_traced`
  unresolved entry.
- Node ids are tool names, so two files registering the same name on one server would collide in
  the shared graph. The duplicate check moves from per file to per server: the first registration
  (in sorted file order, so the result is deterministic) is kept, and the rest are reported as
  `duplicate_tool_name`, as within one file today.
- Pre-existing gap this closes (found while designing, 2026-12-05): a Python FastMCP server split
  across files (`mcp` created in `server.py`, `@mcp.tool` in `tools.py`) produces no tools, no
  findings and no unresolved entry today, because the tool file has no `FastMCP(...)` of its own.
  Even a shell tool is missed silently. The TypeScript parser already handles the per-file case.
- Fixtures: one server, tools in three files; two servers in one package (must not merge); a
  server passed through two functions; a Python split FastMCP server; an untraceable server.

**3.5b, per-value guards (D18).**
- TypeScript: a D16 guard directly in the handler body, before any other use of the value, marks
  that value clean in the existing taint state.
- Python: the current check is much looser than TypeScript's. Any `in` / `not in` comparison plus
  any `raise` or `assert` anywhere in the tool or its helpers clears the whole tool. A blocklist
  (`if ";" in cmd: raise`) clears a `subprocess.run(cmd, shell=True)` tool that is otherwise
  CRITICAL (reproduced 2026-12-05). D18 needs the Python check brought to D15/D16 parity first: the
  input is the value looked up, the comparison gates a `raise` in an `if`, and the collection is
  not input-derived.
- Guards inside a separate validator (`validate(cmd); run(cmd)`) stop clearing the tool, because
  the scanner cannot tell which value the validator checked or whether its rejection always runs.
  Such tools start being reported; a real validator is cleared with `trusted_boundaries`, which
  stays auditable (D8). Refined during implementation: a helper that checks its own parameter
  first and then uses it (`fetchDocs(page)` in the validated TypeScript fixture) is the same
  top-level guard one function down, so the parameter is clean inside that helper.
- The boundary condition in `rules/boundaries.py` becomes: guard with rejection AND no tainted
  dangerous call. One change, both languages.
- Fixtures: guarded and unguarded parameters side by side; fully guarded; guard after use; nested
  guard; reassignment after a guard; the Python blocklist case.

**Gates:** the standard gates, plus a corpus before/after with every new finding triaged, and the
golden snapshot diff reviewed line by line (Python output will change in 3.5b; that is intended).

**Notes (2026-12-06).**
- Corpus (8 pinned repos, default and with tests), against Phase 3: every repo identical except
  `servers` (+1, the cross-file lethal trifecta `get-env` + `gzip-file-as-resource`; all 51 tools
  traced to their 4 servers, none `server_not_traced`), `pydantic-ai` tests (+6 LOW findings on
  test servers declared `mcp: FastMCP = FastMCP(...)`, previously not recognized; 3 false
  `duplicate_tool_name` gone) and `adk-samples` (+1: a tool cleared in 1.3 by an unrelated `in`
  check and a `raise` in a helper, now reported). No crashes; scan times unchanged.
- Defects found while building: tool-name duplicates were checked per file, not per server
  (same name on two test servers in one file); a `raise` inside a function defined directly in
  an `if` branch counted as rejecting, and the same walk bug let an assignment or `return` inside a
  nested function be taken as the server. Fixed with regression tests.
- D13's "every parameter constrained" now overlaps with D18 (a free parameter that reaches a sink
  keeps the tool open either way). Relaxed after review (2026-12-06): a free parameter that reaches
  no dangerous call no longer keeps the tool open, provided the handler was resolved and scanned
  within the helper budget. Corpus unchanged by the relaxation. The helper-guard refinement was
  kept after review.
- Fixed the same blind spot in D18, both languages (approved 2026-12-07): once the helper budget
  runs out, an allowlist guard no longer makes the tool a boundary. Corpus unchanged.

### Phase 4 — TypeScript agent frameworks  *(design approved 2026-12-07: D19-D22; split into 4a/4b/4c with a review stop after each; done 2026-12-08; version 1.4.0)*
- **4a LangGraph.js / LangChain JS + Python D22 middleware** *(done 2026-12-07; CI green on all 9 jobs, commit cce8cbe)*.
  Notes: D19 refined during build: approval set per agent (middleware) clears a shared tool only
  if every agent in the file using it approves it. A `when:` approval is reported as the unresolved
  kind `conditional_approval` (whether a human is asked cannot be known statically). LangChain's
  headless `tool({name, schema})` is reported as `client_implemented_tool`. Found while triaging:
  identical findings are reported twice when two agent files share a tool file, in both languages
  (pre-existing; fixed 2026-12-07 after review: exact duplicate findings are dropped; langgraphjs
  15 -> 10 findings, every other repo unchanged). Candidate
  improvement for both languages: follow a tool list or node function returned by a local
  function (`getTools()`, `makeNode(1)`).
- LangGraph.js (chained `addNode` / `addEdge`, `createReactAgent`, `tool()`, interrupts).
- Vercel AI SDK (`generateText` / `streamText` with `tools: {name: tool({execute})}`).
- **4b Vercel AI SDK** *(done 2026-12-07; CI green on all 9 jobs, commit f86a7e1)*. Notes: agents named
  after their enclosing function are display-only names (`name_is_locator`, approved 2026-12-07: a
  route's `POST` was read as network egress). Two agents with one name in a file get `@<line>`
  rather than being merged. Approval follows the SDK's precedence (`toolApproval` before
  `needsApproval`), checked in `resolveToolApproval`. Found while triaging: Next.js apps import
  through the `@/` tsconfig alias, which was not resolved and not reported.
- **4b.1 tsconfig path aliases** *(approved 2026-12-07: resolve `paths` / `baseUrl` and report
  what stays unresolved; done 2026-12-07, same commit f86a7e1)*. Shared resolver, so MCP servers
  gain it too. Corpus: `vercel/ai-chatbot` tool bodies now read; 2 `unresolved_import` in `vercel/ai`
  examples (a Nuxt alias defined in a generated config; one factory now reached).
- **4b.2 local factories and providers made in code** *(D23/D24 approved 2026-12-08; done
  2026-12-08; CI green on all 9 jobs, commit eaf8b38)*. AI SDK and LangGraph.js. Corpus: 33 gaps gone in `vercel/ai`, all 4 in
  `vercel/ai-chatbot`, 6 node factories in langgraphjs; 8 new findings, 6 of them LOW from tool-name keywords alone.
  Open, logged for later: **Python parity** (no corpus case today), and the keyword heuristic
  firing on tool names such as `requestSuggestions` (`request` -> network egress).
- **4c OpenAI Agents JS + Python parity** *(D25-D27 approved 2026-12-08; done 2026-12-08; CI green on
  all 9 jobs, commit d5ea9b5)*.
  Agents, realtime and sandbox agents, tools, `asTool`, handoffs, approvals, tool guardrails,
  built-in tools (D25), MCP as `external_toolset`; Python D22 `needs_approval`, `as_tool`,
  `mcp_servers`, agent guardrails no longer boundaries (D26). Found while building and fixed:
  handoffs set after construction and `handoff(agent=x)` were missed (Python), and generic
  constructors `Agent[Ctx](...)` were not recognized (all Python frameworks; 6 example files in
  openai-agents-python). Found, **open**: a variable bound to several agents in one file keeps
  only its first binding, the rest are silently not analyzed (pre-existing, all Python parsers;
  seen in pydantic-ai tests). New pins: `openai/openai-agents-js`, `openai/openai-realtime-agents`.

### Phase 5 — Hand-rolled agent loops  *(design approved 2026-12-16: D28-D30; split into 5a/5b with a review stop after each; done 2026-12-17; version 1.5.0)*
- Reconnaissance (2026-12-16): the existing corpus has almost no hand-rolled loops; 9 of its 10
  raw SDK calls passing `tools` are framework model adapters forwarding a caller's tools. Real loops
  (anthropic-quickstarts, swarm) build the tool table at run time (`{t.name: t for t in tools}`)
  and call class tools through `.execute(**input)`; both SDKs also ship declared tool runners.
- **5a SDK tool runners (D28, D29)**: Anthropic `tool_runner` / `toolRunner`, OpenAI Node
  `runTools`, SDK tool helpers and API tool types. New pins: anthropic-quickstarts and the four
  SDK repos (their examples). *Done 2026-12-16; CI green on all 8 jobs, commit d204670*: 931 tests; 85 mutants, 84 killed, the
  survivor equivalent (factory tools get the same id either way); corpus: 5 new findings, all
  triaged (benchmark/README.md), other repos identical; scan time 0.88-1.08x; InjecAgent unchanged;
  output identical across hash seeds.
- **5b hand-rolled loops (D30, D31)**: raw calls, dispatch matching, the D3 cap, pass-through
  adapters, `input()` approval. New pin: swarm. *Done 2026-12-17; CI green on all 8 jobs, commit 01c7123*: Python only (D31);
  1001 tests; 84 mutants, 81 killed, 2 hit dead code (removed), 1 equivalent (the explicit
  inferred-sink check); corpus: default-scan findings byte-identical (131), gaps 358 -> 365, all
  triaged (benchmark/README.md); scan time 0.91-1.05x; InjecAgent unchanged; output identical
  across hash seeds. Found in triage and fixed: method calls on any computed lookup counted as a
  dispatch (25 adapter gaps). Open: loops dispatching in another module (anthropic-quickstarts
  `agents/`), TypeScript loops, swarm `Agent(functions=...)`.
- Raw `chat.completions.create` / `responses.create` / `messages.create` calls with `tools=`.
- Tool schema names matched to functions via a dispatch dict or `if name == ...` branches;
  `getattr` / `globals()` dispatch is reported as Unresolved. Confidence capped per D3.
- False-positive rate measured on the corpus before shipping.

### Findings logged during Phase 0 (to fold into later phases)
- `add_edge(["a", "b"], "c")` (a literal list of start nodes, valid LangGraph) is reported as an
  unresolved `dynamic_edge` today; resolve it in Phase 1 (8 of langgraph's 33 default unresolved).
- A file that builds several graphs reusing node names (common in test files) is merged into one
  graph and reports `duplicate_node_name`; this can also join unrelated graphs into false paths.
  Keying nodes per builder variable belongs in the Phase 6 design.

- (Phase 2) A lethal-trifecta on one adk-samples tool whose "private data" leg is `os.getenv` reads
  of API configuration: config env vars are classified CREDENTIAL_ACCESS. Same weak-trifecta
  family as below; candidate fix: distinguish secrets from configuration, or require the private
  data and egress legs to be different nodes.
- (Phase 2) A single fetch tool whose name contains "read" (e.g. `read_status_feed`, which only
  does an HTTP GET) satisfies all three lethal-trifecta legs by itself: untrusted input and egress
  from the call, "private data" from the LOW keyword `read` -> FILE_READ. Pre-existing; changing
  keyword classification is out of Phase 2's scope. Candidate fix: require the trifecta's legs to
  come from at least two signals that are not the same call, or veto `read` -> FILE_READ when the
  node's only calls are network calls.

### Phase 6 — Agent applications across files and graphs  *(design approved 2026-12-17: D32-D36, D37 deferred; split into 6a/6b/6c with a review stop after each; done 2026-12-19; version 1.6.0)*
- Measure how often real repos split one graph across files, or connect an agent to an in-repo MCP
  server. Write a design and bring it for review. No code until approved.
- Measured and designed 2026-12-17: [`PHASE6_DESIGN.md`](PHASE6_DESIGN.md) (D32-D36 approved,
  D37 deferred). Headline: unresolvable references become silent empty nodes in 1.4, in one
  file as well as across files (whole app graphs scan clean with no gaps); several builders in
  one file share START/END, so lethal-trifecta can combine unrelated graphs (a false positive).

#### Phase 6a — D32, D33, app pins  *(done 2026-12-17, commit bfc745d; reviewed: the edge join and the sandbox capabilities approved)*
- **D33 as built, one refinement to review:** a builder is keyed `"<file>:<line>"` by the latest
  assignment of its variable before the call, in the innermost scope that assigns it. A builder
  reached through a function parameter (`def add_edges(workflow): workflow.add_edge(...)`, as in
  gpt-researcher) has no key and stays with its file's group. A file's graphs are then **joined
  whenever an edge names a node declared only in another graph of the same file** (union-find in
  `pipeline._graph_units`), so a graph is never cut apart. Without it, gpt-researcher's
  helper-wired edges lost their paths and produced false `undeclared_node` gaps. This second join
  was approved at the review, and the D33 row now records it.
- **D32 as built:** `undeclared_node` (one per file and missing id, located at the other
  endpoint) and `unresolved_node_action` (`compiled subgraph` in its detail for a `compile()`).
  Python actions now resolved: `ToolNode` variable, `partial` / `RunnableCallable` /
  `RunnableLambda`, lambdas (body scanned). Python `SandboxAgent` / `RealtimeAgent` /
  `realtime_handoff`, and SandboxAgent `capabilities` modeled as in JS (`sandboxShell`,
  `sandboxFilesystem`; default set when absent).
- **Corpus, 27 repos, against 1.5.0:**
  - **Findings (default scan):** 166 -> 168, two additions, both checked by reading the code.
    - open_deep_research: lethal-trifecta HIGH/HIGH on `search_web`, which the merged component
      had absorbed into another finding.
    - openai-agents-python: CRITICAL/LOW confused-deputy to `sandboxShell` in
      `examples/sandbox/external_provider` (`SandboxAgent(capabilities=[Shell()])`). Real shell
      access; the source is the existing LOW keyword guess.
  - **Findings (with tests):** 214 -> 219. The extra three are sandbox agents in
    openai-agents-python's tests.
  - **Gaps:** default 386 -> 403; with tests 1349 -> 1207.
    - `duplicate_node_name` falls by 360: graphs are no longer merged.
    - New `unresolved_node_action`: 11 gpt-researcher (`agents["x"].run`, the whole app, which
      was silent), social-media-agent 4, agents-from-scratch-ts 3, crewAI-examples 3,
      open_deep_research 3, langgraph 7, langgraphjs 4.
    - New `undeclared_node` in test code: 24 in openai-agents-python (handoffs held in
      variables) and 12 in langgraph (invalid-graph tests).
  - **No crashes.** Output is identical under three hash seeds on six repos.
- **Gates:**
  - 51 mutants, all killed: three survivors (TS per-graph interrupts and approvals) and one
    capability survivor needed new tests.
  - Old-behaviour check: the new test file fails 31 of its 36 initial tests on 1.5.0.
  - InjecAgent unchanged (44% / 76%).
  - Python 3.11: 1049 passed with `[ts]`, 553 passed / 488 skipped without.
  - Scan time against 1.5.0, sequential, two runs each: ai 1.0x, langgraphjs 1.03x, langgraph
    1.15x, openai-agents-python 1.23x (it now parses sandbox and realtime agents); within 1.5x.
- **App pins added to `benchmark/benchmark.py`:** open_deep_research, executive-ai-assistant,
  openai-cs-agents-demo, gpt-researcher, social-media-agent (baseline in `benchmark/README.md`).
- **Open items, logged here:**
  - A method on another receiver resolves to a same-named module function (`x.run` -> a
    module-level `run`), from `_action_funcname`'s bare-name fallback; pre-existing.
  - `h = handoff(agent)` held in a variable and then listed in `handoffs` is not followed; it now
    shows as `undeclared_node` instead of an empty node.
  - Subgraph paths are not followed until 6b; they are visible as `unresolved_node_action`.
  - openai-cs-agents-demo scans clean with no gaps. That is correct: its graph resolves fully
    (6 agents, 10 tools imported from `tools.py`), and the tools only change in-memory demo data.

#### Phase 6b — D34, D36  *(done 2026-12-18, commit a8d70a7; reviewed: the four departures below approved, the invoke round trip kept as option 3 for 1.6.0)*
Built by an orchestrated set of agents: core (pipeline and Python), TypeScript, and an acceptance
suite written from the spec alone (`tests/test_subgraphs.py`), then an adversarial reviewer and a
corpus and gates run, then a fix round.
- **Departures from the approved D34 text, for review:**
  - **Container kept as a pass-through:** the container node is NOT dropped. The approved text
    drops it; keeping it lets `interrupt_before` on it, and `trusted_boundaries` naming it, still
    apply (dropping it was a false positive the reviewer found). It adds no cycle back into it.
  - **Standalone skip:** an inlined builder is not also analyzed on its own (no duplicate
    findings), unless a copy of it was cut short or union-find joined it with other graphs.
  - **Several compiles of one builder:** a node is a pause point only if every compile pauses
    there. Without this, a safe compile hid the unsafe one silently.
  - **Single-file scans:** an imported subgraph's file is read on demand, for inlining only (D2
    reach).
  - **Limits:** nesting deeper than 8 levels, and more than 5000 copied nodes per graph, are
    reported.
- **D36 as built:** namespaced ids `node/inner` are the norm; `@<file relative to the scan root>`
  is added only on a collision, and a second collision is `duplicate_node_name`.
- **Corpus, 27 repos:**
  - **Findings, default scan:** 1.5.0 166, 6a 168, 6b 194. **Gaps:** 386, 403, 394.
  - **With tests:** findings 214, 219, 245; gaps 1349, 1207, 1123.
  - **No subgraph gaps remain outside test code.** 9 remain in langgraph's tests (builders passed
    as parameters, or returned by helpers that are not followed).
  - **open_deep_research:** 10 -> 13 findings, all real: new paths into the researcher subgraph
    that `supervisor_tools` runs.
  - **social-media-agent:** 22 -> 42 findings.
  - **The other changed findings:** read in the code; real paths, renames, or lethal-trifecta
    components merged by inlining.
  - **TS chain fix:** a large share of the new findings come from a fix to a 1.5.0 bug. Long
    chained LangGraph.js builders silently lost their later nodes and edges (11 of 182 TS graph
    files; open-canvas's graph went from 8 nodes and 1 edge to 16 and 26).
- **Gates:**
  - 81 of 81 mutants killed, after a round that added tests for 21 survivors.
  - Deterministic under three hash seeds.
  - InjecAgent unchanged (44% / 76%).
  - Python 3.11: all pass with and without `[ts]`.
  - Scan time 1.00-1.09x of 6a (sequential re-times); no repo slower than 1.5.0 in the corpus
    run.
- **Reviewer findings fixed:**
  - a builder compiled twice (silent miss);
  - a graph returned by a factory (silent miss, both languages);
  - mutual invocation losing the graph with the finding;
  - a START->END subgraph cutting the parent path;
  - container pauses and overrides lost (false positive);
  - duplicates when a subgraph was already joined;
  - exponential copying (width 4, depth 8 hung; now 1.1 s).
- **Open items, logged here:**
  - **Invoke round trip (false positive, for decision):** a path from an invoked subgraph's exit
    back through the invoking node into the same subgraph is reported, although it needs the node
    to run twice (4 findings in social-media-agent).
    - Option 1: forbid exit -> node -> entry hops in taint search.
    - Option 2: split the invoking node into a caller side and a result side.
    - Option 3: accept it and document it (today). **Chosen at the review for 1.6.0**; option 2
      later if it proves noisy.
  - **TS generic node actions:** an action like `humanNode<State, Update>` is not read, so an
    `interrupt()` inside it is missed. This causes false positives in social-media-agent; a
    pre-existing parser gap.
  - **Same-named nested functions** (Python) can resolve to the wrong body; pre-existing.
  - **TS gaps on the wrong file:** some TS gaps carry the parsing file with a line from another
    module (`typescript/langgraph.py`, `ai_sdk.py`, `openai_agents.py`); pre-existing.
  - **Cross-file compiles:** a builder compiled in another file than the one defining it shares
    the defining file's pause marks (a possible silent miss).
  - **Not seen:** `GRAPHS["ops"].invoke(...)`.
  - **Shared tools:** reported twice by tool-injection when shared by a subgraph and another graph.
  - **D36 nits:** suffix order on nested collisions.

#### Phase 6c — D35  *(done 2026-12-18, commit 1b6c1ba; reviewed 2026-12-19: the six departures below approved; the cyclic-delegation item logged for after 1.6.0)*
Built by orchestrated agents, in the same pattern as 6b: core (pipeline and `project.py`), parsers
(the five Python agent frameworks), and an acceptance suite written from the spec alone
(`tests/test_imported_agents.py`). Then an adversarial reviewer and a corpus and gates run, then a
fix round.
- **Baseline it fixed** (a sample app with one imported agent per framework): OpenAI Agents and ADK
  showed a gap but lost the path; CrewAI, AutoGen and Pydantic AI were **silent**. All five now
  report the CRITICAL cross-file path.
- **Departures from the D35 text, for review:**
  - **Pydantic AI included:** a tool body running `x.run` / `run_sync` / `run_stream` on an
    imported agent. D35 did not list it; without it the path was silently cut. Such a receiver is
    a weak reference: a failure is reported only when the name resolves into the scanned code
    (`conn.run(sql)` from a library stays quiet).
  - **CrewAI over-approximation:** an imported crew member's `allow_delegation` is in another
    file, so it is assumed to delegate to its new coworkers (false positives possible).
  - **The defining file is still analyzed on its own** (unlike an inlined subgraph): an agent
    module can be an entry point.
  - **Shared tools:** a tool both files reach is one node, approved only if both sides approve it
    (D19, AND).
  - **Rebound agent variables keep every binding** (`var@line`), closing a silent drop. Default
    scans are unchanged by it; scans with tests gain findings, 6 of them false positives (below).
  - **Single-file scans no longer read test code** for an imported agent or subgraph unless
    `--include-tests`, so they agree with directory scans.
  - **New gap kinds:** `unresolved_tool`, `dynamic_crew_agent(s)`, `dynamic_participant(s)`,
    `dynamic_graph_edge`.
- **Bugs fixed along the way:**
  - an OpenAI Agents tool imported from another file lost `needs_approval` and its tool
    guardrails (false positive);
  - ADK / AutoGen / Pydantic AI tool wrappers (`FunctionTool(fn, ...)`, `Tool(fn, ...)`) imported
    from another file had no body (silent);
  - a local Pydantic AI `t = Tool(fn, ...)` was not unwrapped;
  - CrewAI and AutoGen silently dropped members they could not follow.
- **Corpus, 27 repos, 6b -> 6c:**
  - **Default scan:** findings 194 -> 197, gaps 394 -> 432. **With tests:** 245 -> 261 and
    1123 -> 1789.
  - **No finding disappeared.**
  - adk-samples: all 17 `cross_file_agent` resolve; 1 new real path (on-brand-genmedia).
  - autogen-studio gallery: 2 new real findings, from imported `FunctionTool` bodies now read.
  - New gaps: silent drops made visible (CrewAI `@CrewBase`, AutoGen agent classes not modeled),
    and, in test code, `var@line` agents.
- **Gates:**
  - **Tests and lint:** 1339 tests pass and ruff is clean.
  - **Golden snapshot:** the only change is the 13 new fixture files.
  - **Mutation testing:** 74 of 93 mutants killed in the first round. Six survivors were real
    missing tests, and those tests are added. The fix round's 12 targeted mutants were all
    killed. 13 survivors are equivalent or defensive.
  - **Determinism:** identical under three hash seeds on four repos.
  - **Scan time:** at most 1.09x of 6b, and the slowest repo is 1.42x of 1.5.0 (gate 1.5x).
  - **Python 3.11:** passes with and without `[ts]` (first round; the fix round touched no
    version-specific code).
  - **InjecAgent:** not re-run, because it needs network.
- **Reviewer findings fixed:**
  - a LangGraph node, or an `as_tool`, named like an imported agent was rewired to the agent or
    lost its edges (a silent miss and a regression; a false positive for an approved `as_tool`);
  - an agent bound in `if` / `else` branches was pulled from one branch only (silent);
  - `from m import *` was not followed;
  - Pydantic AI `.run()` on library objects added gaps;
  - single-file scans pulled from test code.
- **Open items, logged here:**
  - **cyclic-delegation skips agents that have tools** (its ReAct-loop exclusion): a handoff loop
    between agents that each have tools is never reported. This is a rule question, so it is not
    changed. **Decided at the review: after 1.6.0**, as its own change, measured on the corpus
    first. Taken up as D38 (Phase 7).
  - **Test-code false positives:** two different local tools with one name in separate test
    functions merge into one node (pre-existing; now visible through `var@line` agents).
  - **CrewAI:** a pulled member's coworkers from another crew in its own file come along (false
    positive). `manager_agent` is not modeled.
  - **Not followed:**
    - agents built in factories or class bodies, cloned, or rebound from the import
      (`worker = Agent(handoffs=[worker])`, a silent self-loop, pre-existing);
    - Pydantic AI delegation inside a helper the tool calls;
    - `import pkg.mod; pkg.mod.worker.run_sync()`.
  - **OpenAI Agents:** a `function_tool as ft` alias is not recognized, so its approval is ignored
    (false positive, pre-existing). A local tool's location is its `Agent(...)` line, not its def.
  - **Dense graphs:** 60 files all referencing each other take about 4 s, against 0.3 s. Analyzing
    identical units once would help but changes which example path is reported.
  - **AutoGen:** `MultimodalWebSurfer` and other agent classes are not modeled (now visible as
    gaps).

### Phase 7 — Cyclic delegation through agents with tools (D38)  *(design approved 2026-12-19: D38 option (b), refined after review; done 2026-12-19, commit 8806354; reviewed 2026-12-19; version 1.7.0)*
- **Measurement (2026-12-19, before any code; 27 pinned repos, 1.6.0 code with the rule
  patched in-process):**
  - 1112 of 2016 agents are left out of cycle detection today only for having tools.
  - With no exclusion, findings go from 5 to 15. The 10 new ones:
    - 6 handoff loops in OpenAI Agents SDK customer-service examples (openai-cs-agents-demo,
      openai-agents-js x2, openai-agents-python x3): triage hands off to specialists that hand
      back, reaching `update_seat`, `book_new_flight` or `update_customer_record`. True positives
      by the rule's definition; HIGH, LOW confidence.
    - 4 two-node LangGraph ReAct loops (open_deep_research, agents-from-scratch-ts, langgraphjs
      x2), two of them with a hand-written executor rather than `ToolNode`: noise.
  - Option (a), keeping the exclusion for LangGraph nodes only, and option (b), D38, both give
    5 -> 11 (the 6 handoff loops, none of the 4 ReAct loops), and every existing finding is
    kept. They differ on a probe: a LangGraph supervisor routing to two `create_react_agent`
    workers, one with a shell tool, is CRITICAL under (b) and missed under (a).
  - `--include-tests`: 3 more in openai-agents-python `tests/sandbox/test_runtime.py`, and one
    existing cycle merges into a 5-agent one. These come from the known test-code merge of
    same-named agents across test functions; not a new defect.
  - Fixtures: `vulnerable/imported_agents_crewai` gains `Support lead <-> Ops engineer`, from
    D35's assumption that an imported crew member delegates (documented over-approximation).
- **Change:** `rules/engine.py` `_cyclic_delegation` only. Candidates are every AGENT node that
  is not a trust boundary; after the SCCs are found, a group is skipped when it has two members,
  both `provenance.origin == "langgraph"`, at least one delegates to a TOOL, and either one has no
  tools or the two share one (`_is_react_tool_loop`, `_tools_of`; the last condition added after
  the review). No IR, extraction, scoring or output-schema change.
- **Tests and fixtures:**
  - vulnerable: an OpenAI Agents handoff loop where both agents have tools; a LangGraph
    supervisor with two tool-using `create_react_agent` workers; a cross-file handoff loop with
    tools on both sides (CHANGELOG 1.6.0 claims cross-file cycles are reported, which today holds
    only without tools);
  - safe: a LangGraph ReAct `agent <-> ToolNode` loop and one with a hand-written executor (no
    cyclic-delegation finding);
  - boundary unit tests: a 2-node LangGraph loop with no tools is still reported; a 2-node
    non-LangGraph loop with tools is reported; a mixed-origin 2-node loop is reported.
- **Gates:** the standard list. Mutations: restoring the old exclusion, dropping the two-member
  check, dropping the origin check and dropping the tools check must each fail a test. Golden
  diff limited to the CrewAI fixture plus the new fixtures. Corpus re-run: exactly the 6 new
  findings above, each labelled in `benchmark/README.md`. InjecAgent is not affected (no rule
  there reads cycles) and is re-run only if the network allows.
- **Docs:** DESIGN.md §7 "Rule 3 ... filtered" bullet rewritten to D38 (what is dropped and the
  two known trades); README limitations line; CHANGELOG 1.7.0; benchmark/README.md; version
  bumped in the six usual places.
- **Results (2026-12-19):**
  - **Tests and lint:** 1353 tests pass (9 unit tests in `tests/test_cyclic_tools.py`, 5 new
    fixtures); ruff is clean.
  - **Mutations:** 8 of 8 caught, each by a unit test: restoring the old exclusion; dropping the
    two-member, origin, tools-present, peer and shared-tool checks; dropping the ReAct filter; and
    dropping the boundary exclusion.
  - **Golden:** only the 5 new fixtures and `Support lead <-> Ops engineer` in
    `imported_agents_crewai`.
  - **Corpus:** exactly the 6 measured findings (default 197 -> 203; with tests 261 -> 269, as
    measured), gaps unchanged, all labelled in `benchmark/README.md`.
  - **Determinism:** identical across three hash seeds (fixtures, openai-cs-agents-demo,
    openai-agents-python). **Time:** 0.97x of 6c. InjecAgent not re-run (no cycle is read there).
  - **Version:** bumped to 1.7.0 in the release commit, after review.
- **Independent review (2026-12-19), probes in the session scratchpad:**
  - Docs claimed ADK and Pydantic AI loops are now found. They delegate through a tool
    (`agent -> TOOL -> agent`), which the rule never follows. The claims were narrowed; following
    such loops is a separate rule change, not part of D38.
  - Two LangGraph peers with disjoint tools handing off to each other (`Command(goto=...)`) are
    dropped as a ReAct loop. That is wider than the documented trade. **Refinement approved
    2026-12-19:** a pair counts as ReAct only if one side has no tools or the two share a tool.
    It still drops all 22 ReAct pairs in the corpus and fixtures (in every one, one side has no
    tools or they share one). Corpus output is unchanged by it; new fixture
    `vulnerable/langgraph_command_peers.py`.
  - **Silent misses logged (extraction, not D38):**
    - ADK `worker.tools.append(AgentTool(agent=boss))` is not read, and no gap is recorded;
    - langgraph-swarm `create_handoff_tool` becomes one shared TOOL node with DATA_FLOW edges to
      the agents, so swarm handoffs form no cycle and leave no gap.
- **Logged during measurement:** LangGraph `add_conditional_edges(src, fn, ["a", "b"])` with a
  list of destinations is reported as `dynamic_conditional_edges` instead of being read as edges
  to `a` and `b`. Not part of D38.

### Phase 8 — Close the silent gaps  *(proposed 2026-12-19; design approved 2026-12-19: D39, D40, D41; done 2026-12-20, commits 7afb436 (8a) and 8f6e7d8 (8b); reviewed 2026-12-20; version 1.8.0, the last phase of this roadmap)*
Goal: after this phase the scanner meets its own rule for every case logged so far: a known
pattern is either modeled or reported as a gap, never passed over in silence. Anything not
listed here moves to README "Future work" when the phase is done, and this roadmap is then closed.

- **Step 0, before any code: re-probe and measure.** Reproduce every item below on 1.7.0 (some
  were logged in Phase 6 and may have shifted), count each pattern across the 27 pinned repos,
  and bring a design for review. Items that change what a rule reports get a decision row
  (D39 onward) and are not coded until approved. Re-checked so far: the `function_tool as ft`
  alias still ignores `needs_approval=True` (a CRITICAL confused-deputy is reported).
- **Step 0 results (2026-12-19; probes and `measure.py` in the session scratchpad):** each
  item was probed on 1.7.0 next to a control written the way the scanner already reads it. The
  pattern was then counted across the 27 pinned repos (default scan / test code).

  | Item | 1.7.0 on the probe | Control | Corpus (default / tests) |
  |---|---|---|---|
  | ADK `boss.tools.append(AgentTool(worker))` | path to the worker's shell tool missed, no gap | `tools=[..., AgentTool(worker)]`: CRITICAL found | 0 / 0 |
  | OpenAI Agents `a.tools.append(run)` (found in step 0) | the tool is dropped: no finding, no gap | `tools=[run]`: found | 0 / 1 |
  | langgraph-swarm `create_handoff_tool` (Python) | paths found through one shared TOOL node; no cycle; the node is also a HIGH/LOW sink from the keyword `create` (a false positive) | | 0 / 0 (TS `createHandoffTool`: 3 / 3, future work) |
  | builder compiled in another file without a pause | path missed, no gap | compiled once, no pause: CRITICAL found | 0 / 4 |
  | rebound imported agent `worker = Agent(handoffs=[worker])` | path to the imported worker's tool missed | another variable name: CRITICAL found | 0 / 2 |
  | `add_node("w", obj.run)` with a module-level `run` | resolved to the module function: no finding, no gap | | 0 / 0 |
  | same-named nested functions as node actions | the first `def` in the file is used for every one: a miss with the safe one first, a false positive with the dangerous one first | distinct names: correct | **6 / 792** (sync/async twin builders, e.g. langgraph `bench/fanout_to_subgraph.py`) |
  | agents built in a factory or a class body | already reported as `dynamic_handoff`, so **not silent** | | |
  | Pydantic AI tool -> local helper -> `worker.run_sync` | delegation missed, no gap | call in the tool body: CRITICAL found | 0 / 2 |
  | `pkg.mod.worker.run_sync()` | delegation missed, no gap (D35 narrows weak refs on purpose) | | 0 / 0 |
  | `GRAPHS["ops"].invoke(...)` in a node | subgraph path missed, no gap | `OPS.invoke(...)`: CRITICAL found | 0 / 12 |
  | `function_tool as ft` with `needs_approval=True` | CRITICAL confused-deputy (false positive) | no alias: cleared | 0 / 0 |
  | TS `addNode("x", humanNode<S, U>)` | `unresolved_node_action` + CRITICAL (false positive) | | 6 / 0 (social-media-agent) |
  | `add_conditional_edges(src, fn, ["a", "b"])` | `dynamic_conditional_edges` gap, edges lost | dict path_map: read | 3 / 12 |
  | tool-injection reports a shared tool twice | seen on a probe (inlined subgraph + another graph) | | 0 / 0 |
  | TS gap located in the graph file with the node file's line | | | 5 (`dynamic_tool_ref`: social-media-agent 3, open-canvas 1, langgraph-cua 1) |

  What changed in the plan:
  - Factories and class-body agents leave 8a: they are visible gaps already.
  - The shared-tool double report leaves the phase: it does not occur in the corpus, and two
    graphs that use one tool are arguably two findings.
  - The tools-list mutation case is wider than ADK: OpenAI Agents `.tools.append` is silent too.
  - Same-named nested functions are the only item that occurs widely. The cause is
    `common._index_funcdefs` ("first definition wins"), which every Python parser shares; class
    methods are indexed as bare names in the same table.
- **Design (approved 2026-12-19; D39 and D40 are now in the decisions table):**
  - **D39: scope-aware name resolution.** Python resolves a bare name in the
    enclosing function first, then at module level, and so does the scanner. It looks in the
    use site's enclosing functions (innermost first), then at module level. A `def` nested in
    an unrelated function is never used. Two definitions in one scope keep today's first-wins
    and add an `ambiguous_definition` gap (a new gap kind). Class methods are reachable only
    through `self.` / `cls.`, or through a receiver assigned from a local class (`w = Worker()`).
    Any other `obj.attr` action becomes `unresolved_node_action` instead of a same-named
    function. This changes findings in both directions (mostly in test code). Every change is
    labelled at the corpus gate.
  - **D40: swarm handoff tools.** `create_handoff_tool(agent_name="x")` in an agent's
    tools becomes a handoff edge from that agent to `x`, like OpenAI Agents handoffs, instead of
    one shared TOOL node. Swarm loops become cycles, and the `create` keyword false positive goes
    away. Python only; a name that does not match an agent is `undeclared_node` (D32).
  - **Extraction fixes, no rule change:**
    - read `.tools` / `.sub_agents` / `.handoffs` `append` / `extend` / `insert` on agents in
      ADK and OpenAI Agents; anything not literal is a `dynamic_*` gap;
    - apply D34's every-compile rule to compiles of an imported builder;
    - a rebound agent's right-hand side refers to the previous binding;
    - Pydantic AI delegation followed through bare-name local helpers (bounded like `_scan_body`);
    - `pkg.mod.worker.run*()` delegates only when `pkg.mod` resolves to a scanned module that
      binds `worker` as an agent (no new weak refs);
    - `X[...].invoke(...)` in a node reported as `unresolved_node_action`.
  - **8b, unchanged in scope:**
    - decorator import aliases resolved through the import table, at every site that matches a
      decorator by name;
    - TS instantiation expressions (`fn<T>`) unwrapped;
    - list path_map read as edges;
    - the TS gap location fixed;
    - housekeeping.
- **8a — Silent misses** (review stop after 8a). For each, the default is to model it. Where that
  is not tractable, report a gap (an existing `Unresolved` kind where one fits). Either way it is
  no longer silent.
  - ADK `worker.tools.append(AgentTool(agent=boss))` is not read. Read `.tools.append` /
    `.extend` on ADK agents, as OpenAI Agents `handoffs.append` already is.
  - langgraph-swarm `create_handoff_tool(agent_name=...)` is one shared TOOL node with DATA_FLOW
    edges, so swarm handoffs form no cycle. Proposed decision: model it as a DELEGATION edge to
    the named agent (Python). This adds findings, so it needs a D row. LangGraph.js swarm stays
    future work.
  - A builder compiled in another file than the one defining it takes the defining file's pause
    marks. Apply D34's rule ("pauses only where every compile pauses") across files, so a pause
    that only one compile has does not clear another compile's paths.
  - A rebound agent, `worker = Agent(handoffs=[worker])`, refers to itself (a silent self-loop).
    The right-hand side should resolve to the previous binding, as Python evaluates it.
  - Wrong-body resolution, one defect class: `x.run` resolving to a module-level `run`
    (`_action_funcname`'s bare-name fallback), and same-named nested functions resolving to the
    wrong body. A wrong body can hide a sink. Fix both, or report a gap when the target is
    ambiguous.
  - Not followed, and no gap recorded: Pydantic AI delegation inside a helper the tool calls;
    `import pkg.mod; pkg.mod.worker.run_sync()`; `GRAPHS["ops"].invoke(...)`. Resolve the dotted
    module path through `ProjectIndex`. Report the others as gaps unless step 0 shows a cheap,
    exact way to resolve them. (Agents built in factories or class bodies were on this list;
    step 0 found they are already reported as `dynamic_handoff`.)
- **8a results (2026-12-19; built by five subagents in two waves, merged and checked here):**
  - **Built, wave 1:**
    - D39 name resolution and the rebound agent: `common.py` scope index, `Symbols.lookup_at`,
      `_action_definition`, `AgentTable`;
    - lists changed after construction: `openai_agents._list_updates`, shared with ADK;
    - Pydantic AI helper and dotted delegation.
  - **Built, wave 2:**
    - D40 (`langgraph._SwarmHandoffs`);
    - cross-file compiles (`langgraph.compile_sites`, `pipeline._combine_compiles`);
    - graphs in containers (`_CompiledGraphs._subscripted`);
    - D39 follow-ups: factories returning a def, non-def bindings shadowing, `@overload`, and
      rebound-agent references in Pydantic AI, AutoGen, CrewAI and ADK.
  - **Probes:** every step-0 probe in 8a gives the control's result, or the stated gap
    (`obj.run` -> `unresolved_node_action`).
  - **Tests:** 1539 pass (186 new, 22 new fixture files); ruff clean; each agent checked its
    tests fail on the code before it.
  - **Mutations:** 76 mutants over the five pieces, all killed.
  - **Golden:** no existing fixture's output changed; 22 new entries.
  - **Corpus:** no change in any default scan; with tests +5 findings and +83 gaps, all in test
    code, all labelled in `benchmark/README.md`.
  - **Determinism:** identical under three hash seeds (fixtures, openai-agents-python, langgraph).
  - **Time:** 1.07x of 1.7.0 by default, 1.14x with tests. InjecAgent not re-run (no
    classification or taint change).
  - **Docs:** DESIGN.md §7 (D39, D40, list changes, and the limitations they remove), README,
    CHANGELOG, CLAUDE.md.
- **Found during 8a, for the review:**
  - **D38 drops some swarm loops (rule question).** A swarm pair where one agent has only a
    handoff back, or where both share a tool, has the ReAct shape and is dropped. D38 cannot
    tell handoff edges from tool-loop edges.
  - **New silent misses:**
    - `langgraph_supervisor` (`create_supervisor`) is not modeled and gives no gap;
    - OpenAI Agents `tools=[function_tool(fn)]` (the call form, not the decorator) gives no
      finding and no gap; held in a variable, it is found only by keyword.
  - **D39 edges:**
    - attribute tool references (`tools=[obj.run]`) still match a same-named def; D39 covers
      node actions only;
    - a third file importing a rebound name gets the original import;
    - same-named tools in sibling factories are still one node;
    - some legacy lookups are unscoped (ToolNode variable checks, raw loops, SDK runners,
      server tracing).
  - **Simpler alternative:** a Pydantic AI helper in another file is followed by a workaround
    (`_ForeignHelpers`, about 90 lines). An `AgentRef` field naming the module to resolve in
    would replace most of it.
  - **Not read:** `b = a.clone(tools=[...])` (shows as `undeclared_node` where referenced),
    `x.tools[i] = y`, `setattr`, ADK `require_confirmation` set later.
- **8b — Known false positives with a mechanical fix, plus housekeeping** (review stop after 8b).
  - The OpenAI Agents `function_tool as ft` alias (and other import aliases of the decorator) is
    not recognized, so its approval is ignored.
  - TS generic node actions (`humanNode<State, Update>`) are not read, so an `interrupt()` inside
    is missed (social-media-agent).
  - `add_conditional_edges(src, fn, ["a", "b"])` with a list path_map: read it as edges to each
    listed node, as the dict form already is.
  - Some TS gaps carry the parsing file with a line from another module (`typescript/langgraph.py`,
    `ai_sdk.py`, `openai_agents.py`). Report the right location.
  - Housekeeping:
    - bump the GitHub Actions on Node 20 (`actions/checkout`, `setup-python`, `upload-artifact`,
      `download-artifact` and `github/codeql-action/upload-sarif` in `ci.yml`, `publish.yml`
      and `action.yml`) to their Node 24 majors, checked against each action's release notes;
    - retitle this roadmap to its real range (v1.3 – v1.8);
    - after the release, the user moves the floating `v1` tag (still at 1.4.0) to 1.8.0.
- **8b results (2026-12-19; four subagents, merged and checked here):**
  - **Built:**
    - D41 (`Edge.handoff`, `rules/engine._is_react_tool_loop`), the `create_supervisor` gap
      (`unmodeled_framework`), list path maps (G);
    - `function_tool(fn)` call form, framework names matched through imports
      (`common.framework_names`), attribute tool refs, the rebound-wrapper scope fix (H; the
      LangGraph and Pydantic AI alias sites applied at merge);
    - TS generic actions (`instantiation_expression` in `unwrap`) and gap locations
      (`JsProject.path_of`, `_gap_site`) (I);
    - `AgentRef.module` replacing `_ForeignHelpers`' name search, -23 lines (J);
    - at merge: `pipeline.py` kept `handoff` on the 4 edge copies (inlined subgraphs and
      imported agents);
    - housekeeping: Actions on their Node 24 majors (checkout@v7, setup-python@v7,
      upload-artifact@v7, download-artifact@v8, codeql-action/upload-sarif@v4), roadmap title.
  - **Probes:** every step-0 and 8b probe gives the control's result (c1_ft_call, c1_ft_var,
    b1_alias, b2_ts_generic, b3_listmap, d38 included).
  - **Tests:** 1666 pass (127 new; 6 new fixture files); ruff clean; each new test checked to fail
    on 7afb436 (two of mine that passed vacuously there were strengthened).
  - **Mutations:** 65 mutants across the four agents, all killed.
  - **Golden:** no existing fixture's output changed; 6 new entries.
  - **Corpus (against 8a):** default findings 203 -> 206, gaps 432 -> 423; with tests 274 -> 277,
    1872 -> 1866; each labelled in `benchmark/README.md`.
  - **Determinism:** identical under three hash seeds. **Time:** 1.04x of 8a by default, 1.05x
    with tests.
  - **Version:** bumped to 1.8.0 in the release commit, after review. The review items below were
    settled as recommended: kept as they are, and the open ones moved to README "Future work".
  - **For the review:**
    - social-media-agent: a `humanNode` that fetches a URL from the human's reply is an untrusted
      source (8 findings now that the generic action is read); a rule question, unchanged;
    - TS chained builders locate nodes at the chain's start (`new StateGraph(`), not at
      `.addNode`;
    - `function_tool(lambda ...)` is now only a gap (it used to give a body-less node the keyword
      rules could classify); the decorator's `name_override` is not read;
    - constructors and body evidence are still matched by name (`interrupt as ask` is not a
      pause).
- **Out of scope** (each would change rule or classification semantics, so each is its own
  decision; recorded in README "Future work" when the phase closes):
  - cycles through an agent used as a tool (`as_tool`, ADK `AgentTool`, a Pydantic AI tool that
    runs an agent);
  - the invoke round trip (option 2 of the 6b item);
  - the lethal-trifecta legs logged in Phase 0 (config env vars as private data; one `read_*`
    fetch tool satisfying all three legs) and keyword hits such as `requestSuggestions`;
  - CrewAI coworkers pulled in from another crew, and `manager_agent`;
  - test-code merges of same-named tools (test code is scanned only with `--include-tests`);
  - D37, argument-level dataflow, SARIF codeFlows, MCP resources and prompts, AG2, TypeScript
    hand-rolled loops, CrewAI task chaining, and matching an MCP manifest to its server source;
  - dense-graph performance (it is not a correctness problem);
  - tool-injection reporting a tool shared by two graphs once per graph (not seen in the corpus;
    dropped from 8b after step 0).
- **Tests and fixtures:** for every item, a unit test that fails on 1.7.0 and passes after the
  change. Each item that is modeled also gets a vulnerable fixture; each false-positive fix gets
  a safe fixture. Each item that becomes a gap gets a test asserting the gap kind and location.
- **Gates:** the standard list. Mutations: disabling each new mechanism fails a test. The golden
  diff is limited to the new fixtures, plus any existing fixture each item names. Corpus re-run:
  every new or removed finding and every new or removed gap is labelled in
  `benchmark/README.md`. InjecAgent is re-run if any change touches classification or taint.
- **Docs:** DESIGN.md (new D rows and the limitations they remove); README limitations and
  "Future work", which gains the out-of-scope list above; CHANGELOG 1.8.0; benchmark/README.md;
  CLAUDE.md test count; the version bumped in the six usual places in the release commit, after
  review.
