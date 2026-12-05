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

### Result (5 repos, ~2,800 real .py files)

| Repo | Framework | Files scanned | Findings | Crashes |
|---|---|---|---|---|
| openai/openai-agents-python | OpenAI Agents SDK | ~920 | 0 | 0 |
| crewAIInc/crewAI | CrewAI | ~1,300 | 0 | 0 |
| crewAIInc/crewAI-examples | CrewAI | ~116 | 0 | 0 |
| langchain-ai/langgraph | LangGraph | ~450 | 0 | 0 |
| modelcontextprotocol/servers | MCP | ~14 (rest are TypeScript) | 0 | 0 |

**Robustness:** zero crashes / tracebacks across ~2,800 diverse real files.

**Clean, not blind:** these are framework, library, and benign-example repos, so 0 findings is the
right answer. (Recall is covered separately by the InjecAgent run above and by the in-repo
vulnerable fixtures; this table measures only robustness and false positives.) Getting here
required three benchmark-driven fixes:

1. **Tool-catalog misparse** — a framework tool *catalog* JSON was read as an MCP manifest (33
   crewAI false positives). Fixed by requiring an MCP signal (`inputSchema`/`annotations`).
2. **SDK guardrails** — the one OpenAI finding was on an example mitigated by
   `tool_input_guardrails`; those hooks are now recognized as trust boundaries.
3. **ReAct-loop cyclic FPs** — 24 langgraph cyclic-delegation findings were mostly `agent ↔ action`
   loops with no reachable dangerous sink. Cyclic-delegation now fires only when a dangerous sink is
   reachable from the cycle, and excludes trust-boundary/HITL nodes.

The evaluation also found and fixed a **non-determinism** bug (set-iteration order) that would have
made the tool unusable as a CI gate.

> Strong but not final evidence: a small, hand-picked corpus of mostly-clean code. A precision/recall
> benchmark needs labelled ground truth with known vulnerabilities (e.g. the AgentDojo suite).
