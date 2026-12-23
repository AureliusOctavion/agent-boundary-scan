<img src="docs/assets/agent-boundary-scan.png" width="168" alt="Agent Boundary Scan logo: a graph path crossing a trust boundary">

# agent-boundary-scan

Static analysis that detects **confused-deputy vulnerabilities** in multi-agent and MCP-based AI
systems — unvalidated paths where attacker-influenced data can reach a privileged action (shell
exec, file write, credential access, network egress, agent delegation) with no trust boundary in
between. It reads an agent/tool graph and reports where the unvalidated paths are, the way a SAST
tool flags SQL injection before the query ever runs.

Supports **LangGraph**, the **OpenAI Agents SDK**, **CrewAI**, **Pydantic AI**, **AutoGen**
(AgentChat), **Google ADK**, and **MCP** (both server manifests and **FastMCP** `@mcp.tool` server
source, the latter giving HIGH-confidence analysis of the real tool bodies), and, with the optional
`[ts]` extra, **TypeScript/JavaScript MCP servers** (`server.tool` / `server.registerTool`) and
**LangGraph.js / LangChain JS** agents (`StateGraph`, `ToolNode`, `createReactAgent`, `createAgent`,
`tool()`), the **Vercel AI SDK** (`generateText` / `streamText` / `ToolLoopAgent` with
`tools: {name: tool({execute})}`) and **OpenAI Agents JS** (`Agent`, `RealtimeAgent`,
`SandboxAgent`, `tool()`, `asTool`, handoffs), and the SDKs' own **tool runners** (Anthropic
`tool_runner` / `toolRunner` with `@beta_tool` / `betaZodTool`, OpenAI `runTools` with
`zodFunction`; Python and TypeScript), and Python **hand-rolled loops** around raw OpenAI /
Anthropic `create` calls (tools matched to code through a dispatch dict, a registry, or an
`if` / `match` on the tool name; findings capped at MEDIUM confidence because that wiring is
inferred). Imports between
the scanned files are followed. Outputs a console table, JSON, or spec-compliant **SARIF 2.1.0** for GitHub code scanning,
and returns a CI-friendly exit code.

> Status: **v1.8.1** (research/portfolio project; tagged releases, with a PyPI publish workflow). See [DESIGN.md](./DESIGN.md) for the full
> rationale behind every decision below.

## The problem

Single-agent LLM systems have one trust boundary: the line between the user's prompt and the model.
Multi-agent systems (LangGraph, CrewAI, AutoGen, Google ADK) and MCP tool integrations multiply that
boundary across a graph of agents and tools, and most frameworks wire that graph together without
re-checking authorization at each hop. Concretely: data enters from a source that may be
attacker-influenced — a scraped web page, a document pulled into RAG, a third-party API response, a
poisoned tool result — and can flow, unvalidated, into a node with real-world write power.

This is a structural recurrence of the **confused deputy** problem (Norm Hardy, 1988), catalogued by
MITRE as **CWE-441 (Unintended Proxy or Intermediary)**. What's new is the medium: the "deputy" is
now an LLM interpreting natural language, and the trust boundary is a graph edge instead of a
function call — which makes the vulnerability harder to see by inspection and easier to construct by
accident. The attack and runtime-defense research is mature; the **static** side (inspect the graph
before deployment) is the gap this fills.

## How it works

```mermaid
flowchart LR
    subgraph Extraction
        A1[LangGraph parser<br/>Python and JS]
        A2[OpenAI Agents / CrewAI /<br/>Pydantic AI / AutoGen / ADK parsers]
        A3[FastMCP / TypeScript MCP /<br/>MCP manifest parser]
    end
    B[Capability + source<br/>classification]
    C[networkx graph]
    subgraph Analysis
        D[Trust-boundary<br/>detection]
        E[Taint path<br/>enumeration]
        F[Rule engine]
        G[Severity + confidence<br/>scoring]
    end
    subgraph Reporting
        H1[Console]
        H2[JSON]
        H3[SARIF]
    end
    A1 --> B
    A2 --> B
    A3 --> B
    B --> C
    C --> D
    C --> E
    D --> E
    E --> F
    F --> G
    G --> H1 & H2 & H3
```

1. **Extraction** parses LangGraph source, OpenAI Agents SDK source, FastMCP server source
   (`@mcp.tool`), and MCP manifests into a normalized IR of nodes and edges. A `.py` file is parsed
   against each framework (each ignores files that aren't its own). For LangGraph it AST-walks graph
   construction (`StateGraph`, `add_node`, `add_edge`,
   `add_conditional_edges`), the four tool-wiring idioms (`ToolNode`, `create_react_agent`,
   `create_agent`, in-body `llm.bind_tools`), and modern multi-agent control flow
   (`Command(goto=...)` and `Send(...)` handoffs, `compile(interrupt_before/after=[...])` pause
   points). Each node's calls — **including those in local helper functions it calls**
   (interprocedural) — are recorded as evidence. Tool lists held in a variable
   (`tools = [a, b]; create_react_agent(model, tools)`, including `a + b` and `*splat`) are resolved;
   anything too dynamic to resolve (a function call, a comprehension, a list mutated after
   assignment) is reported as `unresolved` — listed with its file and line — rather than silently
   dropped.
2. **Classification** assigns each node capabilities and a source category using a signal hierarchy:
   AST-detected calls (HIGH) > MCP annotation hints / known dangerous tool classes like
   `CodeInterpreterTool`/`ShellTool` (MEDIUM) > name/description keywords (LOW). Confidence is
   reported alongside every finding.
3. **Graph** construction assembles a `networkx` digraph. A flat MCP manifest (no edges) gets a
   synthesized client hub wired to every tool, modeling that one session can call them all.
4. **Analysis** detects trust boundaries, enumerates source→sink paths that don't cross one, and
   applies five rules (four graph-reachability + intra-tool value taint).
5. **Reporting** renders findings as console / JSON / SARIF and sets the exit code.

## What it detects

| Rule | What it flags | CWE (informal) |
|---|---|---|
| **confused-deputy** | An unmitigated path from an untrusted source to a privileged sink | CWE-441 |
| **lethal-trifecta** | One subgraph with untrusted input **+** private data **+** external egress ([Willison](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)) | CWE-668 |
| **cyclic-delegation** | An agent-to-agent delegation cycle that can bypass per-hop capability limits | CWE-441 |
| **guardrail-only** | A path whose only control is a prompt-based/sanitizer guard, not a structural boundary | CWE-863 |
| **tool-injection** | A tool whose own input flows unsanitized to a dangerous sink (intra-tool value taint) | CWE-78 / 918 / 22 |

Rules 1–4 are **cross-agent reachability** (can untrusted data *reach* a sink across the graph);
rule 5 is **intra-tool value taint** (is a single tool's own input passed to a dangerous sink — a
classic injection bug). See [DESIGN.md §5a](./DESIGN.md) for why the inter-node analysis is
reachability rather than value-tracking, grounded in the AgentFlow / VIPER-MCP literature.

**Capabilities:** `CODE_EXEC`, `FILE_WRITE`, `FILE_READ`, `NETWORK_EGRESS`, `CREDENTIAL_ACCESS`,
`AGENT_DELEGATION`, `EXTERNAL_ACTION` (financial/physical/publishing actions), `READ_ONLY_QUERY`.
**Sources:** `UNTRUSTED_EXTERNAL`, `USER_INPUT`, `TRUSTED_INTERNAL`.

**What counts as a trust boundary** (a path crossing one is *mitigated*): a human-in-the-loop
`interrupt()`; a deterministic validator with a rejection path (pydantic/jsonschema validation, or a
regex/allowlist check followed by `raise`); an OpenAI Agents SDK tool guardrail
(`tool_input_guardrails` / `tool_output_guardrails`, trusted as declared, not independently
verified; agent-level guardrails never see tool results, so they do not count); or a node you explicitly
trust in the config. A bare sanitizer (`re.sub`, `.strip`) or an LLM "is this safe?" check is **not**
a boundary.

## Installation

Requires Python 3.11+.

```bash
pip install agent-boundary-scan
pip install "agent-boundary-scan[ts]"   # also analyze TypeScript/JavaScript (MCP, LangGraph.js, AI SDK, OpenAI Agents JS)
```

Or from source:

```bash
git clone https://github.com/AureliusOctavion/agent-boundary-scan.git
cd agent-boundary-scan
pip install -e .
```

## Usage

```bash
agent-boundary-scan scan <path>          # a .py file, a .json manifest, or a directory
agent-boundary-scan scan src/ -f sarif -o results.sarif
agent-boundary-scan scan graph.py --fail-on CRITICAL
```

| Option | Meaning |
|---|---|
| `-f, --format` | `console` (default), `json`, or `sarif` |
| `-o, --output` | Write the report to a file instead of stdout |
| `--fail-on` | Severity gate for the exit code: `CRITICAL \| HIGH \| MEDIUM \| LOW` (default `HIGH`) |
| `--min-confidence` | Only findings at or above this confidence trip the exit code: `HIGH \| MEDIUM \| LOW` (default `LOW`, i.e. every finding gates). All findings are still reported |
| `--strict` | Also exit `1` when the scan has gaps: no files scanned or unresolved constructs (reasons printed to stderr) |
| `--config` | Path to an `.agent-boundary-scan.yml` (default: found next to the target) |
| `--include-tests` | Also scan test code. Directory scans skip `tests/`, `test_*.py`, `*_test.py` and `conftest.py` by default, and say how many files were skipped. An explicitly named file is always scanned |
| `--version` | Print the version and exit |

**Exit codes:** `0` clean, `1` a finding at or above the `--fail-on` severity (and `--min-confidence`) was found, `2`
usage/scan error (including an unreadable `--config`). That makes `scan` usable directly as a CI gate.

**A clean exit is not a guarantee.** Two situations exit `0` but are called out in the output: a scan
that found no `.py`/`.json` files at all ("NO files were scanned", plus a stderr warning), and
constructs the analyzer could not resolve (listed as "NOT analyzed" with file and line). Neither
fails the gate by default; review them, or pass `--strict` to make them fail the build.

### Console output

```
1 finding(s) across 1 file(s): 1 critical

1. [CRITICAL] confused-deputy  (confidence: high, CWE-441)  confused_deputy_langgraph.py:31
   Untrusted data (from: fetch_page) can reach privileged sink 'run_command' (CODE_EXEC) with no
   trust boundary in between. Example path: fetch_page -> run_command.
   path: fetch_page -> run_command
   fix: Put a trust boundary in front of 'run_command': remove it from agents that read untrusted
   content if it does not need model-chosen commands; otherwise run it in a sandbox and restrict it
   to an allowlist of commands ...; as a last resort, require human approval ...
```

Each finding ends with a `fix:` line saying what to change (also `remediation` in JSON and SARIF).
When a sink's capabilities are known with different certainty, a `by capability` line shows each
one's severity and confidence (JSON/SARIF `capability_scores`); the finding's own confidence is that
of the capability setting its severity, and `--min-confidence` gates on any of the pairs.

### SARIF (for GitHub code scanning)

Severity maps to the SARIF `level` plus a numeric `security-severity` (so GitHub ranks findings);
confidence maps to `properties.precision` (the CodeQL convention).

```json
{
  "ruleId": "confused-deputy",
  "level": "error",
  "message": { "text": "Untrusted data (from: fetch_page) can reach privileged sink 'run_command' (CODE_EXEC) ..." },
  "properties": { "security-severity": "9.0", "precision": "high", "cwe": "CWE-441" },
  "locations": [ { "physicalLocation": {
    "artifactLocation": { "uri": "confused_deputy_langgraph.py" },
    "region": { "startLine": 31 } } } ]
}
```

### Configuration (`.agent-boundary-scan.yml`)

```yaml
# Nodes to trust as boundaries even if the static heuristics don't recognize them.
# Findings cleared this way are still reported as "suppressed" (console section, JSON
# `suppressed`, SARIF `suppressions`) so every override is auditable; they never fail the build.
trusted_boundaries:
  - my_module.custom_validator
  - approval_node

# Severity at or above which `scan` exits non-zero (overridable with --fail-on).
fail_on_severity: HIGH

# Also fail the gate on scan gaps (same as --strict). Default: false.
strict: false

# Findings below this confidence are reported but do not trip the exit code (--min-confidence).
min_confidence: LOW

# Scan test code in directory scans too (same as --include-tests). Default: false.
include_tests: false
```

Unknown keys are ignored with a warning (with a "did you mean" suggestion), so a typo such as
`trusted_boundary:` is never silently a no-op.

Keeping overrides in a checked-in file (rather than an in-code decorator) means they work for
MCP-manifest-only scans too, and every trust decision is visible in one PR-reviewable place.

### GitHub Action

A reusable action ships in this repo. It installs the scanner, runs it, and gates the build; set
`upload-sarif: true` (with `security-events: write`) to feed findings into GitHub code scanning:

```yaml
permissions:
  security-events: write   # only needed for upload-sarif
jobs:
  agent-boundary-scan:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: AureliusOctavion/agent-boundary-scan@v1
        with:
          path: .
          fail-on: HIGH
          upload-sarif: true
```

Inputs: `path` (default `.`), `fail-on` (default `HIGH`), `min-confidence` (default `LOW`), `strict` (default `false`), `output` (SARIF path), `config`,
`upload-sarif` (default `false`), `python-version` (default `3.11`).

### pre-commit hook

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/AureliusOctavion/agent-boundary-scan
    rev: v1.8.1
    hooks:
      - id: agent-boundary-scan
```

Scans the whole tree on commit (the analysis is graph-based). Override the target or gate with
`args: ["scan", "src/", "--fail-on", "CRITICAL"]`.

## Limitations (read these)

This is a **triage/assist** tool, not a proof of safety. A clean scan means "no obvious structural
red flags, plus here is where I couldn't see" — never "safe". Key false-negative/false-positive
risks (full discussion in [DESIGN.md §7](./DESIGN.md)):

- **Framework approval gates count as human-in-the-loop boundaries**: Pydantic AI
  `requires_approval=True`, AutoGen `CodeExecutorAgent(approval_func=...)`, Google ADK
  `FunctionTool(require_confirmation=True)` and `before_tool_callback` are trusted as declared, like
  LangGraph `interrupt_before`. An approval that people click through protects nothing.
- **Code executors are CODE_EXEC even when sandboxed** (Docker, containers, ADK's hosted executor):
  the finding names the executor so you can judge the sandbox.
- **Agents imported from another file are followed** (Python: OpenAI Agents handoffs and
  `as_tool`, ADK `sub_agents` and `AgentTool`, AutoGen teams, CrewAI crews, Pydantic AI tools
  running another agent): the agent and its tools join the importing file's graph, and a path
  through them names them by their own ids (`name@file` on a clash). One that can't be followed
  (outside the scan, built by a factory or `.clone()`, deeper than 5 imports) is listed as
  `cross_file_agent`. An imported CrewAI crew member is assumed to delegate to its new coworkers,
  because its `allow_delegation` setting is in the other file. MCP toolsets/workbenches are
  listed as `external_toolset`. AG2 (the AutoGen fork's new 1.x API) is not supported.
- **Heuristic classification** (LOW-confidence, keyword-based) both under- and over-classifies;
  confidence is always reported so you can weigh it.
- **Interprocedural analysis covers local helpers, `self.` methods and imports between the scanned
  files**, but not calls on other objects (`obj.foo()`) or third-party code. A single-file scan only
  resolves imports within that file's directory; scan the project directory for full coverage.
  Each file is still its own graph (a graph split across files is not merged), except MCP tools:
  every tool registered on one server is analyzed together, whichever file registers it; and each
  LangGraph builder is its own graph, so two graphs in one file are not mixed.
- **Nodes whose code can't be read are reported, never left empty**: an edge to a name no graph
  declares is `undeclared_node`; a node action with no readable body (a method on an object from a
  dict, a graph whose builder can't be found) is `unresolved_node_action`. Paths through them are
  not analyzed.
- **Names resolve by Python's scoping rules** (1.8): a node action or tool is looked up in the
  enclosing functions, then the module, so same-named nested functions in twin builders each get
  their own body; two definitions in one scope are reported (`ambiguous_definition`), and
  `obj.run` no longer matches an unrelated `def run`. Tools and handoffs added after an agent is
  built (`agent.tools.append(...)`, ADK `sub_agents`) are read, and so are langgraph-swarm
  handoff tools (as handoffs between the agents). `langgraph_supervisor` is not modeled yet; since
  1.8 each `create_supervisor` call is reported as a gap (`unmodeled_framework`). Framework
  callables imported under another name (`function_tool as ft`, `HumanInTheLoopMiddleware as
  HITL`) keep their meaning, and `function_tool(fn)` called as a function is read.
- **LangGraph subgraphs are inlined** (a compiled graph used as a node or run from a node's body,
  same file or imported): finding paths name their nodes `parent/inner`. A path that leaves a
  subgraph run from a node's body and re-enters it through that node is reported even though it
  needs the node to run twice (a known false positive).
- **TypeScript/JavaScript covers MCP servers, LangGraph.js / LangChain JS, the Vercel AI SDK and
  OpenAI Agents JS** (including realtime and sandbox agents). OpenAI's built-in tools (web and file
  search, code interpreter, shell, apply-patch, computer use) are classified by class; MCP servers
  attached to an agent are listed as `external_toolset`. Anthropic's SDK tools (bash, file tools,
  memory, browser and computer toolsets) and tools given by API type (`{"type":
  "web_search_20250305"}`) are classified the same way. Imports are followed by relative path and through
  tsconfig / jsconfig path aliases (`paths`, `baseUrl`, `extends`; `@/lib/tools`, the Next.js
  default). An alias that reaches no scanned file (`@/`, `~/` and `#` imports always count as
  aliases) is reported as `unresolved_import` rather than taken for a package. A tool, tool list
  or graph node built by a function of your own code (`createDocument({session})`, `getTools()`,
  `makeNode(1)`) is read through what that function returns; one with several possible returns
  is reported. It needs the `[ts]` extra: without it those files are
  reported as "not analyzed" (and fail `--strict`). A zod parameter restricted to fixed values
  (`z.enum`, `z.literal`, an anchored `.regex(/^...$/)`) is checked by the framework before the
  tool runs, so it counts as an allowlist on that parameter; a tool with free `z.string()`
  parameters as well is cleared only if none of them reaches a dangerous call (and its body was
  read in full). A tool that validates its input in a separate function is flagged until you list
  it under `trusted_boundaries`.
- **Human approval counts only when it is unconditional** (`interruptOn: {tool: true}`,
  `interruptBefore`, `interrupt()`, Python `HumanInTheLoopMiddleware(interrupt_on=...)`, AI SDK
  `toolApproval: {tool: "user-approval"}` or `needsApproval: true`). An approval decided by a
  function (`when:`, a `toolApproval` function, `needsApproval: fn`) is reported as
  `conditional_approval`, not trusted. Approval set per agent counts only if every agent using the
  tool approves it; in the AI SDK a call's `toolApproval` overrides the tool's own `needsApproval`,
  as it does at run time.
- **An allowlist guard clears only the value it checks** (`if (!ALLOWED.has(c)) throw` /
  `if cmd not in ALLOWED: raise`, before any other use of `c`), so a tool with a second, unchecked
  parameter that reaches a shell is still reported. Blocklists (`";" in cmd`) and `assert` are not
  guards.
- **MCP servers are traced across files** to the object the tools are registered on; a server the
  scanner cannot trace (stored on another object, passed through a container) is reported as
  `server_not_traced` and its tools are analyzed per file.
- **MCP-only scans** have no function bodies to inspect, so confidence is capped at MEDIUM/LOW, and
  the co-reachability model assumes all of a manifest's tools are exposed to one agent (can
  over-flag).
- **MCP annotation hints** are server-supplied claims, treated as untrusted per the MCP spec.
- **Test code is skipped by default in directory scans** (it is not deployed, and tests routinely
  build deliberately-dangerous fake agents). Use `--include-tests` to scan it.
- **Unresolved constructs don't fail the gate.** Tool lists built from function calls, MCP session
  results or comprehensions are reported as "NOT analyzed" but the exit code stays `0`.
- **MCP manifests flag generously.** The synthesized client hub counts as a user-input source, so
  an MCP server exposing any write-type tool gets a (usually low/medium-confidence) finding.
- **Cyclic-delegation** deliberately drops two-node LangGraph ReAct loops (`agent <-> tools`), so a
  LangGraph supervisor with no tools and a single tool-using worker is missed (D38).

## Prior art

- **pajaMAS** — Trail of Bits (Triedman et al., 2025): MAS-hijacking control-flow attacks.
- **InjecAgent** (ACL Findings 2024) and **AgentDojo** (NeurIPS 2024): indirect-prompt-injection
  benchmarks for tool-using agents.
- **Prompt Flow Integrity** (Kim, Choi, Lee, 2025) and **MiniScope** (2025): runtime enforcement /
  least-privilege reconstruction — complementary to this tool's static, pre-deploy analysis.
- **OWASP Top 10 for Agentic Applications** (2026) and Simon Willison's **lethal trifecta** (2025).
- **"Capability Gates Are Not Authorization"** ([arXiv 2606.28679](https://arxiv.org/abs/2606.28679),
  2026): frameworks gate *which* tools a model sees but don't re-authorize the specific arguments of
  a specific call — the gap confused-deputy paths exploit.
- **AgentFlow** ([arXiv 2607.01640](https://arxiv.org/abs/2607.01640), 2026): the first static
  analysis framework for agent programs — independently validates this tool's approach (LLM as a
  taint conduit; reachability over an over-approximating dependency graph).
- **VIPER-MCP** ([arXiv 2605.21392](https://arxiv.org/abs/2605.21392), 2026): intra-tool taint of MCP
  servers (106 zero-day CVEs) — the basis for the `tool-injection` rule.

Objective evaluation on code the author did not write (real OSS agent repos; InjecAgent's labelled
tools) lives in [`benchmark/`](./benchmark/README.md).

Fixtures under [`fixtures/`](./fixtures) recreate the *patterns* (not verbatim code) of these
scenarios; the test suite asserts every vulnerable fixture is flagged and every safe fixture is not.

## Future work

- **Calls on arbitrary objects** (`obj.foo()`) — needs type inference; `self.` methods and imports
  across the scanned files are already followed.
- **MCP resources & prompts** (`@mcp.resource`, `@mcp.prompt`) — resources as untrusted sources.
- **Full argument-level dataflow** — track the untrusted *value* into the sink's dangerous argument
  (today's taint is graph-reachability with self-node and per-sink precision refinements).
- **AG2** (the AutoGen fork's 1.x API), LangGraph.js swarm / supervisor
  packages, AI SDK `ai/rsc` `streamUI`, hand-rolled agent loops in TypeScript or dispatching in
  another module (Python loops dispatching in the same file are covered), and cross-framework
  tracing (see the roadmap).
- **CrewAI Task/context chaining** (v1 models agents, tools, and delegation, not task data-flow).
- **SARIF codeFlows** — render the full source→sink chain as thread-flow locations.
- Correlating an MCP manifest with the server implementation source when available (upgrades
  MCP-only confidence from MEDIUM to HIGH).

Left over from the v1.3 – v1.8 roadmap (each changes rule or classification semantics, so each is
its own decision; details in [docs/ROADMAP.md](./docs/ROADMAP.md)):

- **Cycles through an agent used as a tool** (OpenAI Agents `as_tool`, ADK `AgentTool`, a
  Pydantic AI tool that runs an agent); the cyclic-delegation rule reads agent-to-agent edges only.
- **Modeling `langgraph_supervisor`** (reported as `unmodeled_framework` since 1.8) and the
  LangGraph invoke round trip (a graph whose node invokes its own compiled graph).
- **Lethal-trifecta legs:** config env vars as private data; one `read_*` fetch tool satisfying all
  three legs; keyword hits such as `requestSuggestions`.
- **CrewAI** coworkers pulled in from another crew, and `manager_agent`.
- **D37** and the test-code merge of same-named tools (test code is scanned only with
  `--include-tests`).
- **Aliases for constructors and body evidence** (`Agent`, `StateGraph`; `interrupt` imported as
  `ask` is not seen as a pause), the decorator's `name_override`, and lambda bodies in
  `function_tool(lambda ...)` (a gap today).
- **TS chained builders** locate nodes at the chain's start (`new StateGraph(`), not at `.addNode`.
- **Not read:** `b = a.clone(tools=[...])`, `x.tools[i] = y`, `setattr`, ADK
  `require_confirmation` set after construction.
- **Precision (measured on 1.8.0, `benchmark/README.md`):** let a body that was read and shows no
  dangerous call outrank name keywords; treat environment variables as credentials only when the
  value reaches the model or an output; count `input()` y/N confirmations and regex checks that
  reject by `return` as boundaries.
- **Dense-graph performance** (60 files all referencing each other take about 4 s).
- **Name-resolution edges (D39):** a third file importing a rebound name gets the original import,
  not the rebound agent; same-named tools in sibling factories are still one node (reported as
  `duplicate_node_name` since 1.8.1); some older lookups are not yet scope-aware (raw loops, SDK
  runners, MCP server tracing).
- **Smaller gap refinements:** an aliased Anthropic `mcp_tool` inside a list comprehension is
  `dynamic_tool_list` rather than `external_toolset`; an imported OpenAI Agents variable that is
  not a tool wrapper is `unresolved_tool` (as ADK and AutoGen already report it); a failed
  cross-file Pydantic AI helper reference is reported at the tool's `def` line, naming the
  helper's module, rather than at the helper's `.run` line.

## Development

```bash
pip install -e ".[dev]"
pytest -q          # 1685 tests (fixtures + unit + CLI/SARIF + golden snapshot)
UPDATE_GOLDEN=1 pytest tests/test_golden.py   # after an intended output change; review the diff
ruff check .       # lint
```

CI (GitHub Actions) runs lint + tests on Linux, macOS and Windows with Python 3.11 and 3.12, and runs
the Action itself against fixtures. Planned work is tracked in [docs/ROADMAP.md](./docs/ROADMAP.md).

## License

MIT
