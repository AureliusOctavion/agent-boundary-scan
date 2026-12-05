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

### Phase 0 — Baseline and CI  *(done locally; CI on Windows and the Action self-test pending first push)*
- Golden snapshot of every fixture's findings and unresolved constructs.
- Pinned corpus commits so real-repo results are reproducible.
- CI on Windows and macOS; a job that runs the Action itself (`uses: ./`).
- Remediation advice leads with remove / sandbox / validate, not human approval (approval is easy to
  rubber-stamp).

### Phase 1 — Cross-file symbol resolution (Python)
- Project index of functions and classes per module; resolve `from x import Y`, `as` aliases,
  relative imports, `import x as m; m.Y`, and `__init__` re-exports, with cycle guards and a hop
  limit. Ambiguous or missing targets are reported as Unresolved, never guessed.
- An imported tool's body is analyzed with its own module's helpers; the finding points to the file
  that defines it.
- Follow `self.method()` calls within a tool class.

### Phase 2 — Pydantic AI, AutoGen, Google ADK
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

### Phase 6 — Cross-file graph merge (design only)
- Measure how often real repos split one graph across files, or connect an agent to an in-repo MCP
  server. Write a design and bring it for review. No code until approved.
