# Roadmap: expanding reach (v1.3 – v1.4)

Approved 2026-12-05. Goal: cover more of the code people actually build agents with (more Python
frameworks, TypeScript/JavaScript, hand-rolled loops, multi-file projects) without regressing the
precision or determinism of what already works. `DESIGN.md` stays the source of truth for decisions
once they ship; this file tracks the plan and its status.

## Signed-off decisions

| # | Decision | Choice |
|---|---|---|
| D1 | TypeScript parser dependency | tree-sitter as an **optional extra** (`pip install agent-boundary-scan[ts]`). Without it, TS/JS files are counted and reported as skipped; `--strict` treats that as a gap. Verified to install and parse on Python 3.11 and 3.14 (macOS); Windows checked in CI. |
| D2 | Cross-file reach of a single-file scan | A directory scan indexes the whole tree; a single-file scan indexes only its own directory. |
| D3 | Hand-rolled agent loops | Findings whose wiring is inferred (not declared by a framework) are capped at **MEDIUM** confidence. |
| D4 | TS schema validation as a boundary | `z.enum(...)` / `z.literal(...)` / `.regex(...)` on a handler parameter counts as an allowlist check (`has_allowlist_check`). A plain `z.string()` does not. |
| D5 | Google ADK `before_tool_callback` | Counts as a declared guardrail (`has_sdk_guardrail`), like the OpenAI Agents SDK's guardrails: trusted as declared, implementation not verified. |
| D6 | Versions | 1.3.0 after Phase 2, 1.4.0 after Phase 4. Phase 6 is design-only. |
| D7 | Finding confidence (review item 2) | A finding takes the confidence of the capability that sets its severity (min with the source's), not the node's best signal. Restores the documented meaning of confidence. |
| D8 | Override audit trail (review item 3) | Findings cleared by `trusted_boundaries` are reported as suppressed: JSON `suppressed` list, SARIF `suppressions`, console count. They never affect the exit code. |
| D9 | Node identity (review item 8) | Add a `qualified_id` (file/graph-qualified) alongside the existing `id`, keeping 1.x JSON/SARIF compatible. Changing `id` itself would be a 2.0 change. |
| D10 | Framework approval gates | Pydantic AI `requires_approval=True` / `ApprovalRequiredToolset`, AutoGen `CodeExecutorAgent(approval_func=...)` and ADK `FunctionTool(require_confirmation=True)` count as human-in-the-loop boundaries (`is_interrupt_point`), like LangGraph `interrupt_before`: trusted as declared; cleared findings stay visible only via override audit if overridden, and fix advice already ranks approval last. |
| D11 | Sandboxed code executors | Docker / container / ADK `BuiltInCodeExecutor` / Vertex / GKE executors are still CODE_EXEC (model-chosen code runs; sandboxes have escapes and network access). The evidence names the executor so a reviewer can see it is sandboxed. |
| D12 | AG2 | AG2 1.x (the fork with a new `ag2` package) is future work, not Phase 2. Phase 2 covers Microsoft AutoGen AgentChat. |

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

### Phase 3 — TypeScript / JavaScript MCP servers
- tree-sitter optional extra (D1). Discovery: `.ts .tsx .mts .cts .js .jsx .mjs .cjs`; skip
  `node_modules`, `dist`, `.next`, `*.d.ts`, `*.min.js`; tests are `*.test.*`, `*.spec.*`, `__tests__`.
- `server.tool(...)` and `server.registerTool(...)` with inline or named handlers; the low-level
  `setRequestHandler` form is reported as Unresolved.
- Imports resolved to canonical names (`node:child_process`, `require`, `import * as`). Separate JS
  call tables in the classifier, selected by language, so Python classification cannot change.
- Handler input taint (destructured params, template literals); `throw` = rejection;
  `.includes()` / `.has()` = allowlist; zod per D4.

### Phase 4 — TypeScript agent frameworks
- LangGraph.js (chained `addNode` / `addEdge`, `createReactAgent`, `tool()`, interrupts).
- Vercel AI SDK (`generateText` / `streamText` with `tools: {name: tool({execute})}`).
- OpenAI Agents JS (tools, handoffs, guardrails).

### Phase 5 — Hand-rolled agent loops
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

### Phase 6 — Cross-file graph merge (design only)
- Measure how often real repos split one graph across files, or connect an agent to an in-repo MCP
  server. Write a design and bring it for review. No code until approved.
