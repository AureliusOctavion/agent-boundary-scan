# Real-corpus benchmark

An objective evaluation harness: it clones real open-source agent-framework repositories and runs
the scanner over them, measuring behavior on code the author did **not** write. This is stronger
evidence than the in-repo fixtures (whose author wrote both the code and the tests).

```bash
pip install -e .
python benchmark/benchmark.py
```

## Result (5 repos, ~2,800 real .py files)

| Repo | Framework | Files scanned | Findings | Crashes |
|---|---|---|---|---|
| openai/openai-agents-python | OpenAI Agents SDK | ~920 | 0 | 0 |
| crewAIInc/crewAI | CrewAI | ~1,300 | 0 | 0 |
| crewAIInc/crewAI-examples | CrewAI | ~116 | 0 | 0 |
| langchain-ai/langgraph | LangGraph | ~450 | 0 | 0 |
| modelcontextprotocol/servers | MCP | ~14 (rest are TypeScript) | 0 | 0 |

**Robustness:** zero crashes / tracebacks across ~2,800 diverse real files.

**Clean, not blind:** these are framework, library, and benign-example repos, so 0 findings is the
right answer — and on the held-out vulnerable corpus the scanner still catches 6/6. Getting here
required three benchmark-driven fixes, each keeping recall intact:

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
