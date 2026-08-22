# Real-corpus benchmark

An objective evaluation harness: it clones real open-source agent-framework repositories and runs
the scanner over them, measuring behavior on code the author did **not** write. This is stronger
evidence than the in-repo fixtures (whose author wrote both the code and the tests).

```bash
pip install -e .
python benchmark/benchmark.py
```

## Result (v1.0, 2 repos, ~2,200 real .py files)

| Repo | Files scanned | Findings | Crashes |
|---|---|---|---|
| openai/openai-agents-python | ~920 | 1 (a real user-data → email path in an example) | 0 |
| crewAIInc/crewAI | ~1,300 | 0 | 0 |

**Robustness:** zero crashes / tracebacks across ~2,200 diverse real files.

**Precision:** the benchmark surfaced (and led to a fix for) a false-positive class — a framework
tool *catalog* JSON was being misread as an MCP manifest. After the fix, the scanner now requires an
MCP signal (`inputSchema`/`annotations`) before treating a `.json` as a manifest, dropping crewAI
from 33 (catalog) false positives to 0.

**Known gap surfaced:** the one remaining OpenAI finding is on an example that *does* mitigate the
path with the SDK's `tool_input_guardrails`/`tool_output_guardrails`, which the scanner does not yet
model — a candidate for future work (recognize SDK guardrail hooks as boundaries).

> This is strong but not final evidence: it is a small, hand-picked corpus. A precision/recall
> benchmark needs labelled ground truth (e.g. the AgentDojo suite).
