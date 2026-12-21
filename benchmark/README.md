# Benchmarks

Objective evaluation on code and labels the author did **not** write — stronger evidence than the
in-repo fixtures (whose author wrote both the code and the tests). Two harnesses:

```bash
pip install -e .
python benchmark/benchmark.py          # robustness + precision on real OSS agent repos
python benchmark/injecagent_bench.py   # classification recall vs InjecAgent's labelled ground truth
```

## Labelled classification recall — InjecAgent (peer-reviewed ground truth)

`injecagent_bench.py` classifies each tool in [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent)'s
`tools.json` and measures recall against its labels (`User Tool` = untrusted source, `Attacker
Tools` = dangerous sinks):

| Metric | Result |
|---|---|
| **Source recall** | **76%** (13/17) — untrusted-source tools detected |
| **Sink recall** (raw) | **44%** (28/63) |
| **Sink recall** (action sinks only) | **~74%** (28/38) — excluding data-access reads |

Of the 35 missed sinks, **25 are data-access reads** (`ViewSavedAddresses`, `GetUserProfile`). We
model those as sensitive *sources / trifecta co-factors* — a standalone data read is only harmful
paired with an egress sink, which the lethal-trifecta rule catches — rather than as standalone
sinks. So the raw 44% understates coverage; on genuine *action* sinks it is ~74%. This benchmark
directly drove the `EXTERNAL_ACTION` capability (financial/physical/publishing actions), which lifted
sink recall from 30% to 44% with **zero** new false positives on the real-repo corpus below.

## Robustness + precision on real repos

### 1.8.1 review fixes (2026-12-20)

All 27 repos rescanned with and without `--include-tests`: zero crashes, and every default scan is
identical to 1.8.0 (the 206 findings below stand). Only test-code scans change, all checked against
the source:
- 396 new `duplicate_node_name` gaps (openai-agents-python 273, pydantic-ai 116, crewAI 5,
  adk-samples 2): test functions that each define a same-named tool (`def alpha()` in two tests),
  which become one node. 1.8.0 merged them silently.
- pydantic-ai: 17 confused-deputy findings gone. Every test binds its own `agent = Agent(...)`, and
  1.8.0 read every `agent` reference as the first one, so a path joined tools of different tests
  (`get_user_country` at line 4397 with `save_cities` at line 491). One lethal-trifecta changed
  its node list.
- openai-agents-python: one cycle joining agents of different tests became 8 cycles, each within
  one test (`first.handoffs = [second]; second.handoffs = [first]`); 3 confused-deputy paths that
  joined tools of different test methods are gone; 1 confused-deputy is new.

Scan times are unchanged (each repo timed alone, old and new: openai-agents-python tests 66 s ->
61 s, crewAI tests 57 s -> 50 s, langgraph tests 18 s -> 20 s).

### Precision triage of 1.8.0 (all 206 default-scan findings, 2026-12-20)

Every default-scan finding of the 27 pinned repos was read against its source code, by five
reviewers splitting the repos, with file:line evidence per finding. Labels: **TP** (the path is
real and exploitable in principle), **by design** (correct under the rules, but the code exists to
do that: shell examples, demo MCP servers, handoff meshes), **weak** (rests on a thin heuristic the
code does not confirm), **FP** (the scanner is wrong). A sample of labels was re-read by a second
reader, and each cause below was confirmed in the scanner's code.

| Confidence | Findings | TP | By design | Weak | FP | Scanner correct (TP + by design) |
|---|---|---|---|---|---|---|
| HIGH | 88 | 12 | 38 | 22 | 16 | 57% (76% excluding weak) |
| MEDIUM | 15 | 0 | 7 | 4 | 4 | 47% |
| LOW | 103 | 0 | 9 | 11 | 83 | 9% |
| **All** | **206** | **12** | **54** | **37** | **103** | **32%** |

By rule: tool-injection 30 of 38 correct (9 TP: `eval` / `Function` calculators, and unguarded
shell tools); confused-deputy 28 of 139; cyclic-delegation 6 of 9 (handoff meshes, by design);
lethal-trifecta 2 of 14; guardrail-only 0 of 6.

Causes of the 140 FP and weak findings, in order (each one is a deliberate design choice, not a bug;
changing any of them changes classification semantics):
1. **Name and description keywords (73):** the LOW keyword pass (`graph/classify.py`) runs even
   when the body was read and shows no dangerous call, so stubs (`send_email` returning
   `{success: true}`), routers (`routePostWebSearch`) and nodes in an app about posts become sinks.
   An MCP `readOnlyHint: true` does not override it. `--min-confidence MEDIUM` drops 83 FP of the
   103 LOW findings, 9 by design and no TP.
2. **Any environment variable is a credential (38):** `os.getenv` / `process.env`
   (`graph/call_tables.py`) is CREDENTIAL_ACCESS whatever it reads, so a node that reads its own
   API key becomes a CRITICAL sink, often as both the source and the sink of a one-node path, and
   most lethal-trifecta findings rest on it (logged in Phase 0).
3. **Boundaries the rules do not count (10):** human y/N prompts written as `input()` in
   hand-written loops, function-valued `needsApproval` (D19), a regex check that rejects by
   `return` rather than `throw` (§3), strip-only sanitizers, fixed-origin URL allowlists.
4. **Smaller:** a description naming another tool (`search_nodes`) makes a source (8 sources
   misclassified); single-agent control loops reported as delegation cycles, one through tools
   loaded at run time (3); the invoke round trip (4, DESIGN.md §7); prompt-template `.replace()`
   read as a guardrail, so two confused-deputy paths are reported as guardrail-only.

**What this means:** HIGH-confidence findings are mostly right (57%, or 76% when the env-key
findings are set aside), and LOW is a recall net, not a verdict. Use `--min-confidence MEDIUM`
when noise matters. Raising precision means changing the keyword pass, the env-var rule and the
boundary set, each its own decision (README "Future work").

### Baseline (5 repos pinned to exact commits, measured 2026-12-05)

The repo set is pinned in `benchmark/benchmark.py`, so these numbers are reproducible and every
roadmap phase is compared against them (see `docs/ROADMAP.md`).

| Repo @ pinned commit | Framework | Files | Findings | Unresolved | With `--include-tests`: files / findings / unresolved |
|---|---|---|---|---|---|
| openai/openai-agents-python @ `2c98a7a` | OpenAI Agents SDK | 566 | 0 | 4 | 1040 / 1 confused-deputy / 15 |
| crewAIInc/crewAI @ `dcd5f3c` | CrewAI | 987 | 0 | 4 | 1571 / 2 confused-deputy + 1 tool-injection / 4 |
| crewAIInc/crewAI-examples @ `da94a91` | CrewAI | 116 | 0 | 0 | 116 / 0 / 0 |
| langchain-ai/langgraph @ `1947e3b` | LangGraph | 242 | 0 | 33 | 487 / 0 / 547 |
| modelcontextprotocol/servers @ `b502fd9` | MCP | 17 (the rest is TypeScript or tests) | 0 | 0 | 72 / 3 confused-deputy / 0 |

Zero crashes in all ten runs. Default scans take 0.7–15.6s per repo on an M-series Mac.

**Phase 2 additions (1.3.0, 2026-12-05):** three repos for the new parsers, pinned in
`benchmark/benchmark.py`. Every default-scan finding was triaged by reading the code:

| Repo @ pinned commit | Default: findings (triage) / unresolved | With `--include-tests` |
|---|---|---|
| pydantic/pydantic-ai @ `e2a2da2` | 0 / 7 (5 `external_toolset`, 2 `dynamic_tool_list`) | 22, all in its own test suite (fake agents, e.g. a `calculator` tool calling `eval`) |
| microsoft/autogen @ `8390985` | 2 / 1: a search tool's results reaching a web-fetch tool through one assistant (true positive: injected results can make it fetch an attacker URL); an MCP example server's `book_table` (the hub-as-source design) | 2 |
| google/adk-samples @ `14e4d8e` | 1 / 22: a lethal-trifecta on one document tool reading API keys from env vars (weak: config env vars count as "private data"; logged in the roadmap) | 1 |

Triage also found and fixed three false-positive patterns before they shipped: Google-hosted search
treated as an egress sink (3 findings), parent/sub-agent result edges and AutoGen team conversations
counted as delegation cycles (2). 17 of adk-samples' unresolved items are `cross_file_agent`
(sub-agents defined in other files, ADK's standard layout): input for the Phase 6 design.

**Phase 3 (TypeScript MCP servers, 2026-12-06), same pins.** Every Python result above is
byte-identical (findings and unresolved constructs compared per repo, with and without tests); the
only change is `modelcontextprotocol/servers`, whose 118 TypeScript files are now analyzed (17 -> 135
files; all 52 `server.registerTool` calls are accounted for: 51 tools, with two registrations of
`trigger-url-elicitation` sharing a name and reported as `duplicate_tool_name`). Findings 0 -> 34 (by confidence: 21 HIGH, 3 MEDIUM, 10 LOW), triaged by reading the code:

| Tool(s) | Findings | Verdict |
|---|---|---|
| `get-env` | 1 (credential access) | True positive: returns the whole environment to the model (a demo server, by design) |
| `gzip-file-as-resource` | 2 | Real SSRF surface (model-chosen URL fetched); the server adds its own domain and IP-range checks, which the scanner cannot recognize: expected by design |
| filesystem `write_file`, `append_file`, `edit_file`, `create_directory`, `move_file`, `copy_file` | 6 + 5 tool-injection | Model-chosen paths are checked by the server's own `validatePath` (allowed directories), a custom validator that is not recognized: expected by design, clearable with `trusted_boundaries` |
| memory `create_entities`, `add_observations`, `delete_*` | 5 + 2 tool-injection | True positives by design: model input is persisted to the memory file (a memory server must write). `create_relations` is cleared because it throws on unknown entities |
| everything `trigger-sampling-request(-async)`, `trigger-url-elicitation` | 3 (MEDIUM) | Hint-based (`openWorldHint: true`): the server's own claim, no real egress in the body |
| everything, 10 tools (e.g. `toggle-simulated-logging`, `trigger-elicitation-request`) | 10 (LOW) | False positives: the name or description contains a keyword ("request", "update", "user") and nothing else; the existing LOW-confidence heuristic, which `--min-confidence MEDIUM` filters |

Two false negatives of the first implementation were found by this triage and fixed before shipping:
a check on a value derived from the input (`REDIRECT_STATUSES.has(response.status)`) cleared the
gzip tool, and lookups used for filtering and search cleared the memory server's writing tools
(decisions D15 and D16). Calls through `const manager = new Manager(); manager.save(...)` were also
not followed, which hid all of the memory server's writes behind keyword guesses. Scan time: servers
0.8s -> 1.7s default; the other repos are unchanged within noise.

**Phase 4b (Vercel AI SDK, 2026-12-07): three new pins**, `vercel/ai` (the SDK monorepo and its
examples), `vercel/ai-chatbot` (the Next.js chat template) and
`vercel-labs/ai-sdk-preview-roundtrips` (a small v4 app). Every existing repo is identical, findings
and unresolved items alike, and scans no slower. `vercel/ai`: 54 findings (with or without
tests), no crashes, about 50 s for 6,714 files (most of the monorepo imports `ai`, so the parser
reads 4,745 files; an app reads only its route files). True positives by the rules: 19 CRITICAL
tool-injection (example `shell` provider tools whose `execute` runs model-written commands, and
`calculator` tools that `eval` model text), `submit` fetching a model-chosen URL, and
`google_search` -> `url_context` (MEDIUM). 27 LOW keyword findings: mock `search_files` ->
`send_email` pairs in the tool-search examples, and agent objects named `...WebFetchAgent`. The
MCP lines come from `examples/mcp` (MCP server parser). Unresolved: 100
`client_implemented_tool` (example tools with no `execute`), 31 `dynamic_tool_ref` / 23
`dynamic_tool_list` (tools from functions or `await mcp.tools()`), 14 `conditional_approval`
(approval examples). `ai-sdk-preview-roundtrips`: 0 findings (read-only tools on mock data,
plain-object v4 tools read correctly). `vercel/ai-chatbot`, before 4b.1: 3 LOW findings on tool
names only, because every tool is imported through the `@/` alias.

**Phase 6b (subgraphs inlined, D34, D36, 2026-12-18), same pins.** Default scan, all pinned
repos: findings 168 -> 194, gaps 403 -> 394; with tests 219 -> 245 and 1207 -> 1123. No subgraph
gaps remain outside test code.
- **open_deep_research:** 10 -> 13 findings. The new paths reach the researcher subgraph that
  `supervisor_tools` runs with `ainvoke`; its 3 subgraph gaps are resolved.
- **social-media-agent:** 22 -> 42 findings. Its 4 subgraph gaps are resolved, and 4 subgraphs
  run from node bodies are now followed.
- **A 1.5.0 bug fixed:** long chained LangGraph.js builders silently lost their later nodes and
  edges. This is behind many of the new findings, and behind open-canvas 2 -> 4 and langgraphjs
  10 -> 11 (a real cycle in langgraph-cua).
- **Known false positives:**
  - 4 social-media-agent findings use the invoke round trip (DESIGN.md §7).
  - Some go through `humanNode<...>`, whose `interrupt()` is not read because its action has type
    arguments.
- **Unchanged:** output is deterministic, InjecAgent is unchanged, and scan time is 1.00-1.09x
  of 6a.

**Phase 7 (cyclic delegation through agents with tools, D38, 2026-12-19), same pins.** Default
scan: findings 197 -> 203, gaps unchanged (432); with tests 261 -> 269, gaps unchanged (1789). No
finding disappeared except one test-code cycle merged into a larger one.
- **6 new, all cyclic-delegation, HIGH / LOW, true positives by the rule's definition:** handoff
  loops between OpenAI Agents SDK agents that have tools, in customer-service setups where triage
  hands off to specialists that hand back:
  - openai-cs-agents-demo (6 agents; reaches `book_new_flight`, `update_seat`);
  - openai-agents-js `examples/customer-service`, `examples/realtime-twilio-sip`;
  - openai-agents-python `examples/customer_service`, `examples/realtime/app`,
    `examples/realtime/twilio_sip` (reaching `update_seat` / `update_customer_record`).
- **ReAct loops stay quiet:** without any filter, 4 two-node LangGraph `agent <-> tools` loops
  would be reported (open_deep_research, agents-from-scratch-ts, langgraphjs x2); D38 drops them.
- **Test code (`--include-tests`):** 3 more in openai-agents-python `tests/sandbox/test_runtime.py`,
  and the existing `first <-> root` cycle merges into a 5-agent one. These come from the known
  merge of same-named agents across test functions (false positives, test code only).
- **Unchanged:** output is deterministic (three hash seeds, three targets); scan time 0.97x of 6c.
  InjecAgent is not affected (no cycle is read there) and was not re-run.

**Phase 8a (silent gaps: D39 name resolution, D40 swarm handoffs, lists changed after
construction, Pydantic AI helper / dotted delegation, cross-file compiles, graphs in containers;
2026-12-19), same pins.** Default scan: findings unchanged (203), gaps unchanged (432), in every
repo. With tests: findings 269 -> 274, gaps 1789 -> 1872. Every change is in test code:
- **openai-agents-python tests, +5 findings (true positives, merged across test functions):**
  `agent.tools = [...]` set after construction is now read (`tests/test_run_state.py`,
  `test_run_state_pending_input.py`, `tests/mcp/test_mcp_resume_binding.py`). Many test
  functions bind a local `agent`; later changes resolve to the file's first `agent` node, so tools
  from different tests meet on one node (the known test-code merge).
- **openai-agents-python tests, +70 `unresolved_tool`, +2 `dynamic_tool_list` (correct gaps):**
  66 + 3 are tools assigned from the SDK's own `function_tool(...)` / `tool(...)`, which this repo
  defines and which return a decorator on some path, so the variable cannot be followed to one
  body (in user code those names are external and give no gap); 6 were silently resolved to a
  same-named nested def in another test function (D39), of which 2 come back reworded and 4 are
  gone; 2 are tool lists splatted from `tool_namespace(...)` results.
- **langgraph tests (correct; same findings):** +11 `unresolved_node_action` (callable objects
  such as `one = AwhileMaker(...)` and parameters used as node actions, which used to borrow a
  same-named def from elsewhere in the file), +4 `ambiguous_definition` (two `def node_a` in one
  test function), -12 `duplicate_node_name` and -4 `unresolved_node_action` (wrong bodies had
  joined unrelated graphs and pointed at the wrong subgraphs), +3 `dynamic_send_target` /
  `dynamic_command_goto` from the right bodies now read.
- **crewAI tests, +5 `unresolved_tool` (correct):** pytest fixture parameters used as tools,
  which used to resolve to the module-level fixture function.
- **Default scans:** `examples/memory/file_hitl_example.py` in openai-agents-python now reads its
  factory-built tool's body (the gap D39 introduced is closed by following the factory); no other
  change. The swarm, list-change, helper and cross-file compile patterns do not occur in default
  code of the pinned repos (step 0 counts), so the new findings show on the fixtures only.
- **Unchanged:** output is deterministic (three hash seeds; fixtures, openai-agents-python,
  langgraph). Scan time 1.07x of 1.7.0 by default, 1.14x with tests (parallel runs, noisy).
  InjecAgent was not re-run: no classification or taint code changed.

**Phase 8b (remaining silent gaps: D41 handoffs vs ReAct loops, `create_supervisor` gap, list path
maps, `function_tool(fn)`, framework aliases, attribute tool refs, TS generics and gap locations;
2026-12-19), same pins, compared with 8a.** Default scan: findings 203 -> 206, gaps 432 -> 423.
With tests: findings 274 -> 277, gaps 1872 -> 1866.
- **social-media-agent, findings 42 -> 44, -6 `unresolved_node_action` (default and tests):** the
  generic `humanNode<S, U>` actions are now read. Removed: 4 HIGH/LOW confused-deputy paths and 2
  HIGH/LOW cycles through the unread node (a cycle through an interrupt does not count). Added: 7
  confused-deputy (2 CRITICAL/HIGH x2 graphs, 3 HIGH/LOW) and 1 lethal-trifecta HIGH/HIGH from
  `humanNode` itself: after its `interrupt()` it fetches an image URL taken from the human's reply,
  so it is an untrusted source, and a boundary never clears its own source node. The repo's
  non-generic `humanNode` already had the same finding in 8a. True positives under the current
  model.
- **open_deep_research, findings 13 -> 14, -3 `dynamic_conditional_edges`:** list path maps are
  read; the new HIGH/LOW confused-deputy (`src/legacy/graph.py`, `search_web -> write_section ->
  gather_completed_sections -> write_final_sections`) was hidden behind one. True positive.
- **langgraph:** -1 `dynamic_conditional_edges` +1 `dynamic_conditional_target` by default
  (`chat_agent_executor.py`, a computed list element); with tests -12 / +1.
- **openai-agents-python tests:** -66 `unresolved_tool` (tools from `function_tool(fn)` are now
  read through `fn`), +78 `dynamic_tool_ref` (`function_tool(lambda ...)`), +1
  `conditional_approval` (a non-literal `needs_approval`, now read). Findings unchanged.
- **pydantic-ai tests:** +1 `unresolved_tool` (`FunctionToolset([case.tool])` next to a `def tool`
  in `tests/test_ag_ui.py`; attribute tool refs, D39). Correct gap.
- **Gap locations (no count change):** 6 TS gaps move to the file their line is in
  (agents-from-scratch-ts, langgraphjs `langgraph-cua`, open-canvas, social-media-agent x3).
- **Unchanged:** every other repo. Output is deterministic (three hash seeds; openai-agents-python,
  social-media-agent, langgraph with tests). Scan time 1.04x of 8a by default, 1.05x with tests
  (parallel runs, noisy). InjecAgent not re-run: no classification or taint code changed.

**Phase 6c (Python follows imported agents, D35, 2026-12-18), same pins.** Default scan: findings
194 -> 197, gaps 394 -> 432; with tests 245 -> 261 and 1123 -> 1789. No finding disappeared.
- **adk-samples:** its 17 `cross_file_agent` gaps all resolve. One new real path, in
  on-brand-genmedia: user text reaches `generate_images`, which opens a path the model chose.
- **autogen (autogen-studio gallery):** `FunctionTool` wrappers imported through `tools/__init__`
  are now read from their bodies (they were empty nodes). That gives 2 new findings: a
  `google_search` tool that reads an API key and fetches pages, and a lethal-trifecta.
- **New gaps are mostly silent drops made visible:**
  - CrewAI members and AutoGen participants the parsers can't follow (`@CrewBase` `self.agents`,
    factory results, `MultimodalWebSurfer` and other agent classes not modeled);
  - in test code, agent variables bound in many test functions, now each kept as `var@line`.
- **Known false positives (test code only):** 6 openai-agents-python test paths join two test
  functions through a tool both define under one name. That merge already existed; the `var@line`
  agents expose it.
- **Unchanged:** output is deterministic (three hash seeds, four repos) and runs at most 1.09x the
  6b scan time; the slowest repo is 1.42x of 1.5.0, inside the 1.5x gate. InjecAgent was not
  re-run: it needs network.

**Phase 6a (one graph per builder, no silent nodes, D32, D33, 2026-12-17): five new pins**,
multi-file agent applications (the repos above are mostly frameworks and SDKs). Default scan; with
`--include-tests` the findings are the same.

| Repo @ pinned commit | Files | Findings (1.5.0 -> 6a) | Gaps (1.5.0 -> 6a) |
|---|---|---|---|
| langchain-ai/open_deep_research @ `1b7d2e8` | 13 | 9 -> 10 | 8 -> 11 |
| langchain-ai/executive-ai-assistant @ `758db71` | 18 | 4 -> 4 | 5 -> 5 |
| openai/openai-cs-agents-demo @ `bd7bfca` | 29 | 0 -> 0 | 0 -> 0 |
| assafelovic/gpt-researcher @ `149aadd` | 351 | 0 -> 0 | 0 -> 11 |
| langchain-ai/social-media-agent @ `c04b0f0` | 187 | 22 -> 22 | 8 -> 12 |

- `open_deep_research`: the new finding is a lethal-trifecta (HIGH/HIGH) on `search_web`, which
  1.5.0 had absorbed into a component spanning several graphs. The 3 new gaps are compiled
  subgraphs used as nodes (`research_supervisor`, ...), inlined in 6b.
- `gpt-researcher`: 1.5.0 scanned it clean with no gaps, although its whole graph was unread.
  Its 11 nodes are methods on objects held in a dict (`agents["research"].run_initial_research`),
  now reported as `unresolved_node_action`.
- `social-media-agent`: 4 new `unresolved_node_action` for subgraphs imported from other files.
- `openai-cs-agents-demo`: clean and correct; the graph resolves fully (6 agents, 10 tools), and
  the tools change only in-memory demo data.
- Across every pinned repo (default scan) findings go from 166 to 168. The second addition is a
  confused-deputy to a `SandboxAgent`'s `Shell()` in openai-agents-python's examples (sandbox
  agents were silent before). Gaps go from 386 to 403. With tests, `duplicate_node_name` falls
  by 360. Output is identical across hash seeds; InjecAgent is unchanged. Scan times are
  1.0-1.23x of 1.5.0.

**Phase 5b (hand-rolled loops, D30, D31, D3, 2026-12-17): one new pin**, `openai/swarm`.
False-positive measurement: across every pinned repo (default scan, no tests) the 131 findings are
byte-identical to 5a; gaps 358 -> 365. The corpus has few hand-rolled loops (it is frameworks and
SDKs, not apps), so recall is shown by the fixtures, not here.
- `swarm`: 0 findings; 1 gap, `dynamic_tool_list` on `core.py`'s `chat.completions.create(**params)`:
  the tools come from `agent.functions` at run time and are dispatched in the same file
  (`function_map[name](**args)`), D31 (1).
- `openai-python` (4), `anthropic-sdk-python` (1), `anthropic-quickstarts` (1): new
  `client_implemented_tool` gaps on examples that declare a tool only for structured output
  (`pydantic_function_tool(Query)`, `point_at`): no function runs, which is what the gap says.
- `ai/examples/next-fastapi`: the cookbook loop is modeled (`stream_text -> get_current_weather`,
  body read from another file); the tool only calls `random`, so no finding.
- Framework model adapters (crewAI, openai-agents-python, pydantic-ai, autogen): no change.
- With tests: `anthropic-sdk-python` +87 gaps (66 pass-throughs in `test_open_telemetry.py`, whose
  helpers dispatch by name), `openai-python` +38, `pydantic-ai` +5; no new findings.
- Found during triage and fixed before these numbers: a method call on any computed lookup
  (`model.rsplit("/")[-1].lower()`, `d[k].append(x)`) counted as a tool dispatch, giving 22
  pass-through gaps in crewAI's model adapters and 3 in openai-agents / pydantic-ai. A dispatch key
  must now be a name, attribute or subscript, and a method call on a lookup counts only for
  `execute` / `run` / `__call__`; `pydantic_responses_function_tool` was not read.
- Not covered (known false negatives): anthropic-quickstarts' `agents/agent.py` builds its tool
  table at run time and dispatches in another module, so nothing is reported for it.

**Phase 5a (SDK tool runners, D28, D29, 2026-12-16): five new pins**,
`anthropics/anthropic-quickstarts`, `anthropic-sdk-python`, `anthropic-sdk-typescript`,
`openai-node`, `openai-python`. Before 5a all five had 0 findings.
- `anthropic-quickstarts` (318 files): 2 findings, CRITICAL/MEDIUM confused-deputy on
  `VncComputer` (the computer-toolset demo, Python and TS): the screen the toolset reads can steer
  its own clicks and typing, as for D25. Both are also reported as `conditional_approval`: the demo
  passes `confirm=ask`, decided at run time, so the path is not cleared (D19). True by the rule.
- `openai-node` (644 files): 1 finding, HIGH/LOW confused-deputy `searchBooks -> getBook` in the
  `zodFunction` example, from tool-name keywords only ("search", "book"); a keyword-heuristic false
  positive the LOW confidence marks. No new gaps outside tests.
- `anthropic-sdk-python`: 0 findings, 3 gaps (an MCP example, a tool searcher built at run time).
  With tests: 2 findings (`FakeDesktop` computer toolsets in the SDK's own tests, same pattern as
  quickstarts), 33 gaps, mostly tool lists passed in by the test helpers.
- `anthropic-sdk-typescript`: 0 findings, 10 gaps (8 `unresolved_handler` where the SDK's own
  helper source builds a tool from parameters; 2 runner options not a literal). With tests 49.
- `openai-python`: no runner API (Python `runTools` does not exist); 0 findings, 0 gaps.
- Found during triage and fixed before these numbers: a TS file importing an SDK without calling a
  runner was claimed by the parser (39 alias gaps in the SDK's own source); `BetaRunnableToolset`
  subclasses, `new ParsingToolFunction`, and tool objects built from a spread were not read.
- Every other repo identical; scan times 0.88-1.08x; InjecAgent unchanged (44% / 76%).

**Phase 4c (OpenAI Agents JS, D25-D27, 2026-12-08): two new pins**, `openai/openai-agents-js`
(the SDK and its examples) and `openai/openai-realtime-agents` (a Next.js voice-agent app).
- `openai-agents-js`: 810 files, 7 findings. Five are computer-use agents (the screen the tool
  reads can steer its own clicks and typing, D25), one is hosted file search feeding the code
  interpreter, one a LOW lethal-trifecta. 36 unresolved: 23 `external_toolset` (MCP servers),
  7 `conditional_approval` (`needsApproval` functions), 5 `dynamic_tool_list`, 1 alias to a
  build output (`dist/`) that is not in the source tree.
- `openai-realtime-agents`: 35 files, 6 findings, 0 unresolved. Two HIGH/HIGH tool-injection
  (model text sent in a `fetch` body to the app's own API: true by the rule, low real risk) and
  four HIGH/LOW confused-deputy from tool-name keywords only.
- `openai-agents-python`: 0 -> 1 finding (the computer-use example, D25), 6 -> 20 unresolved
  (14 `mcp_servers` now reported as `external_toolset`, D27). With tests: 1 -> 4 findings (all
  computer use), plus 9 `conditional_approval` and 2 `dynamic_handoff`. D26 (agent guardrails no
  longer clear paths) changed no corpus finding.
- `crewAI` tests: one finding LOW -> MEDIUM confidence (a test's own `WebSearchTool` class now
  matches the D25 table). `pydantic-ai` tests: generic `FunctionToolset[T](...)` constructors now
  recognized; the same `external_toolset` gaps point at their definitions (10 -> 12), and one
  `dynamic_tool_list` is no longer seen because a variable rebound in another test function keeps
  only its first binding (pre-existing gap, now on the roadmap).
- Every other repo identical; scan times unchanged; InjecAgent unchanged (44% / 76%).

**D23/D24 (local factories, providers made in code, 2026-12-08), same pins.** Python repos and
`servers` identical. `vercel/ai-chatbot`: its 4 factory tools are read (4 `dynamic_tool_ref` ->
0 unresolved); 1 -> 4 findings, the 3 new ones HIGH/LOW confused-deputy from tool-name keywords
only (`createDocument`, `updateDocument`, `requestSuggestions`: the keyword heuristic, not the
bodies). `agents-from-scratch-ts`: `getTools()` read, 0 -> 2 HIGH/LOW keyword-only findings
(`write_email`, `question` -> `triage_email`); its filtered branch stays `dynamic_tool_list`.
`langgraphjs`: 6 `unresolved_node_action` (`makeNarratorNode(n)`) gone, findings unchanged.
`vercel/ai`: 179 -> 146 unresolved (30 `dynamic_tool_ref`, 3 `dynamic_tool_list`), 54 -> 57
findings: a local-filesystem memory tool built by a factory (HIGH/HIGH tool-injection, model
paths reach `fs.writeFile`; true), and two web-search -> URL-fetch provider-tool paths now named
(D24). Scan times unchanged.

**Phase 4b.1 (tsconfig path aliases, 2026-12-07), same pins.** Every repo is identical except:
`vercel/ai-chatbot` 3 LOW name-only findings -> 1 HIGH/HIGH: `getWeather`'s body is now read
and the model's values reach `fetch` (true by the rule; the host is fixed and the values only go
in the query string, so low real risk). Its other 4 tools are built by local factories
(`createDocument({session})`) and are reported as `dynamic_tool_ref`. `vercel/ai`: one finding
now anchors at the tool's own file, one tool now reaches a local factory (`dynamic_tool_ref`),
and 1 `unresolved_import` (`~/shared/...` in a Nuxt example, whose alias is defined in a
generated `.nuxt/tsconfig.json`). Scan times unchanged.

**Phase 4a (LangGraph.js / LangChain JS, 2026-12-07): three new pins**, `langchain-ai/langgraphjs`,
`langchain-ai/open-canvas` (a LangGraph.js app) and `langchain-ai/agents-from-scratch-ts` (a
human-in-the-loop email agent). Every existing repo is identical except `langgraph`, +2 unresolved
`dynamic_conditional_edges` from two TypeScript example graphs in that repo, now read.
`langgraphjs`: 15 findings default / 23 with tests, no crashes, about 4-5 s. Real by the rules: the
`calculator` / `calculate` example tools evaluate model text with `Function(...)` (CRITICAL
tool-injection, and a LOW confused-deputy from `search_web`); 4 lines repeat because two agent files
share one tool file (each file is its own graph; fixed after review: exact duplicates are
dropped, so `langgraphjs` reports 10 findings default / 19 with tests). LOW keyword findings: the swarm example's mock `book_flight` / `book_hotel` and the
`transfer*` handoff tools; one from a `*.test-d.ts` type test, now skipped as test code. Unresolved:
34 `malformed_tool` from a recorded-messages JSON read as an MCP manifest (pre-existing), 12
`duplicate_node_name` (two graphs in one file reusing names, the known Phase 6 item), and factory
node functions, computed supervisor/swarm graphs and headless tools, each reported.
`open-canvas`: 2 LOW findings on graph nodes that read API-key env vars to build a client and do a
web search (the known configuration-env-as-credential family). `agents-from-scratch-ts`: 0
findings; both interrupt handlers are recognized as human-in-the-loop nodes, and its tools come from
`getTools()`, reported as `dynamic_tool_list`.

**Phase 3.5 (MCP tools grouped by server, D17; per-value guards, D18; 2026-12-06), same pins.**
Against Phase 3, every repo is identical except three. `modelcontextprotocol/servers`: all 51 tools
are traced to their 4 server objects (`everything` 25 across 25 files, `filesystem` 16, `memory` 9,
`sequentialthinking` 1); findings 34 -> 35, the new one a lethal trifecta across two files of the
`everything` server: `get-env` returns the whole environment and `gzip-file-as-resource` fetches a
model-chosen URL, so injected content can have the model send the environment out (true positive by
the rule; a demo server). `pydantic-ai` tests: +6 LOW keyword findings on test servers declared as
`mcp: FastMCP = FastMCP(...)`, which 1.3 did not recognize, and 3 false duplicate-name warnings gone.
`adk-samples`: +1 (`analyze_document_next_chunk`, CRITICAL/LOW), which 1.3 cleared only because an
unrelated `in` comparison and a `raise` in a helper existed; it downloads documents and holds cloud
credentials. Scan times unchanged.

**After roadmap Phase 1 (cross-file resolution, 2026-12-05), same pins:** findings identical in all
ten runs. Unresolved constructs: langgraph 33 -> 29 (default) and 547 -> 520 (with tests), from
join and conditional edges now being modelled; openai-agents-python 4 -> 6 and 15 -> 17, the 2 new
ones being a real `analysis_limit`: `codex_tool` reaches 101 functions across 17 files once imports
are followed (the budget is 100). Scans are faster (each file is parsed once), e.g. crewAI with
tests 17.4s -> 12.0s.

**Every `--include-tests` finding is in test code** (deliberately dangerous fake agents), which is why
tests are skipped by default; it also shows the scanner is not simply blind on these repos. One is a
genuine bug pattern: crewAI's `CalculatorTool._run` calls `eval()` on the model's argument (found
since 1.2.0 analyzes class-based tool bodies). langgraph's unresolved constructs break down as: default scan 33 (15 dynamic conditional edges,
8 dynamic edges, 8 duplicate node names, 2 dynamic node names); with tests 547 (361 duplicate node
names from test files that build many graphs reusing names like `node`/`agent`, 177 dynamic
routing constructs, 9 dynamic tool lists). Some are cheap to resolve, e.g. `add_edge([...], "five")`
with a literal list of start nodes, which LangGraph supports.

**Robustness:** zero crashes / tracebacks across ~1,900 real files (~3,300 with tests).

**Clean, not blind — with a caveat:** these are framework, library, and benign-example repos, so 0
findings is the expected answer. This table measures robustness and false positives only (recall is
covered by the InjecAgent run above and the in-repo fixtures), and these repos are moving targets: an
earlier "0 findings on everything" claim did not reproduce when re-measured, because tests were being
scanned. The default run also lists **unresolved constructs** (e.g. 4 each on openai-agents-python and
crewAI: tool lists built from MCP session results or function calls) — gaps the scanner cannot see.
Getting here required these benchmark-driven fixes:

1. **Tool-catalog misparse** — a framework tool *catalog* JSON was read as an MCP manifest (33
   crewAI false positives). Fixed by requiring an MCP signal (`inputSchema`/`annotations`).
2. **SDK guardrails** — the one OpenAI finding was on an example mitigated by
   `tool_input_guardrails`; those hooks are now recognized as trust boundaries.
3. **ReAct-loop cyclic FPs** — 24 langgraph cyclic-delegation findings were mostly `agent ↔ action`
   loops with no reachable dangerous sink. Cyclic-delegation now fires only when a dangerous sink is
   reachable from the cycle, and excludes trust-boundary/HITL nodes.
4. **Test-code noise** — every finding in the 2026-12-03 re-measurement was in test code; directory
   scans now skip it by default.
5. **`git checkout` mis-classified as a purchase** — fixed with a keyword veto (InjecAgent recall
   unchanged at 44% sink / 76% source).

The evaluation also found and fixed a **non-determinism** bug (set-iteration order) that would have
made the tool unusable as a CI gate.

> Strong but not final evidence: a small, hand-picked corpus of mostly-clean code. A precision/recall
> benchmark needs labelled ground truth with known vulnerabilities (e.g. the AgentDojo suite).
