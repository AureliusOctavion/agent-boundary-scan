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

### Result (5 repos, default settings, measured 2026-12-03 at each repo's HEAD)

| Repo | Framework | Files scanned | Findings | Crashes |
|---|---|---|---|---|
| openai/openai-agents-python | OpenAI Agents SDK | 566 | 0 | 0 |
| crewAIInc/crewAI | CrewAI | 987 | 0 | 0 |
| crewAIInc/crewAI-examples | CrewAI | 116 | 0 | 0 |
| langchain-ai/langgraph | LangGraph | 242 | 0 | 0 |
| modelcontextprotocol/servers | MCP | 17 (rest are TypeScript or tests) | 0 | 0 |

File counts are lower than earlier runs because directory scans now skip test code by default.
**With `--include-tests`** the same run reports 3 findings on `modelcontextprotocol/servers` (all in
its git server's `list_tools.json` test snapshot), 1 on openai-agents-python and 1 on crewAI — all in
test files, i.e. deliberately-dangerous fake agents. This is why tests are skipped by default, and it
also shows the scanner is not simply blind on these repos.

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
