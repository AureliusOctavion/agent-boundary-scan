# DESIGN.md — agent-boundary-scan

Status: **implemented — describes the shipped v1.8.1 tool.** This began as the Phase 1 design
document and has been kept in sync with the code as it evolved. Where the shipped scope grew past
the original v1 plan (CrewAI, the OpenAI Agents SDK, Pydantic AI, AutoGen, Google ADK, FastMCP
source, the `tool-injection` rule, the `EXTERNAL_ACTION` capability), the sections below describe
the current behavior.

## 1. Problem statement

Single-agent LLM systems have one trust boundary: the line between the user's prompt and the
model. Multi-agent systems (LangGraph, CrewAI, AutoGen, Google ADK) and MCP-based tool
integrations multiply that boundary across a graph of agents and tools, and most of today's
frameworks wire that graph together without re-checking authorization at each hop. Concretely:
data enters the system from a source that may be attacker-influenced — a scraped web page, a
document pulled into RAG, a third-party API response, a poisoned tool result — and that data can
flow, unvalidated, into a node with real-world write power: a shell, a filesystem, an outbound
network call, a credential store, or a handoff to another agent with broader permissions than the
one that received the untrusted data.

This is a structural recurrence of the confused deputy problem Norm Hardy described in 1988: a
program (here, an agent or tool node) that is authorized to act, but gets tricked by an untrusted
caller into using that authority on the caller's behalf rather than the legitimate one's. MITRE
catalogs this as **CWE-441 (Unintended Proxy or Intermediary)**. What's new is the medium: the
"deputy" is now an LLM interpreting natural language, and the trust boundary is a graph edge
instead of a function call, which makes the vulnerability harder to see by inspection and easier
to construct by accident.

The security research on this is mature on the *attack* and *runtime-defense* side:

- **pajaMAS** (Trail of Bits, Triedman et al., Jul 2025) demonstrates MAS-hijacking control-flow
  attacks that succeed across topologies even when individual agents have prompt-injection
  defenses.
- **InjecAgent** (Zhan et al., ACL Findings 2024) and **AgentDojo** (NeurIPS 2024) are benchmarks
  that measure how often tool-using agents fall for indirect prompt injection.
- **Prompt Flow Integrity** (Kim, Choi, Lee, 2025) and **MiniScope** (arXiv 2512.11147, UC
  Berkeley/IBM, 2025) are *runtime* enforcement systems — PFI splits agents into trusted/untrusted
  halves with policy-gated plugin access; MiniScope reconstructs least-privilege permission
  hierarchies for tool-calling agents at execution time.
- The OWASP Top 10 for Agentic Applications (2026) and Simon Willison's "lethal trifecta" framing
  (private data + untrusted content + external communication, Jun 2025) give the field shared
  vocabulary for these risks.
- "Capability Gates Are Not Authorization" (arXiv 2606.28679, 2026) makes the sharpest version of
  the point directly relevant here: frameworks like LangChain/LangGraph gate *which* tools a model
  can see, but don't re-authorize the specific arguments of a specific call before it executes —
  and that gap is exactly what confused-deputy paths exploit.

What's missing is the **static** side: nothing inspects an agent/tool graph *before deployment*
and reports "this path from source X to sink Y crosses no trust boundary" the way a SAST tool
flags SQL injection before the query ever runs. That's the gap this project fills — a static
analyzer over MCP manifests, FastMCP server source, and LangGraph / OpenAI Agents SDK / CrewAI /
Pydantic AI / AutoGen / Google ADK source that models the graph, classifies each node's
capabilities, and reports unvalidated source→sink paths with severity and confidence, so a
developer or reviewer can fix the graph shape before an attacker finds the path at runtime.

## 2. Capability taxonomy

Every node (MCP tool or LangGraph node) is classified along **two independent axes**. A node can
be a source, a sink, both, or neither.

### 2a. Capability (sink potential — what the node can *do*)

| Capability | Meaning | Example |
|---|---|---|
| `CODE_EXEC` | Executes arbitrary code, shell commands, or subprocesses | `run_shell`, a node calling `subprocess.run` |
| `FILE_WRITE` | Creates, modifies, or deletes filesystem state | `write_file`, `delete_document` |
| `FILE_READ` | Reads filesystem state | `read_file` — low severity alone, relevant mainly as a co-factor in the lethal-trifecta rule |
| `NETWORK_EGRESS` | Makes an outbound call to an external/open-world endpoint | `send_email`, `http_post`, `webhook_notify` — the exfiltration-relevant capability |
| `CREDENTIAL_ACCESS` | Reads or uses secrets, tokens, API keys, auth material | `get_api_key`, a node reading `os.environ["*_TOKEN"]` |
| `AGENT_DELEGATION` | Hands off control/task to another agent, subgraph, or tool-calling LLM | a LangGraph edge into a compiled subgraph; an MCP "sampling" call |
| `EXTERNAL_ACTION` | A state-changing action on an external system with real-world effect — financial transactions, physical/IoT control, publishing, cloud-storage mutation | `transfer_funds`, `unlock_door`, `place_order`, `pay_bill`. Added after the InjecAgent labelled benchmark showed the shell/file/network taxonomy missed the business-action sinks that dominate real agent tools |
| `READ_ONLY_QUERY` | Read-only, non-destructive, closed-world lookup | `get_user_profile`, a DB `SELECT`-only tool — default/lowest-risk bucket |

### 2b. Trust / source classification (what data the node introduces)

| Category | Meaning | Example |
|---|---|---|
| `UNTRUSTED_EXTERNAL` | Content that may be attacker-influenced | web fetch/browse/scrape, RAG/document retrieval, third-party API response, inbox/email content |
| `USER_INPUT` | Direct end-user text — trusted for *authorization* purposes, but can still carry injected instructions if the user is relaying external content | chat input node |
| `TRUSTED_INTERNAL` | Developer-controlled, no external influence | static config, internal-only lookups |

A node with no detected capability signal defaults to `READ_ONLY_QUERY`; a node with no detected
source signal defaults to `TRUSTED_INTERNAL`. Both defaults are conservative in the "don't
over-alarm" direction and are called out explicitly in the false-negative discussion (§7).

### 2c. Classification signal hierarchy (drives confidence, §6)

1. **HIGH** — ground truth from code: AST detection of a dangerous call in a LangGraph node
   function body (`os.system`, `subprocess.*`, `eval`/`exec`, `open(..., "w"/"a")`,
   `requests`/`httpx`/`urllib` calls, cloud SDK calls like `boto3.client(...).put_object`).
2. **MEDIUM** — MCP tool annotation hints (`readOnlyHint`, `destructiveHint`, `idempotentHint`,
   `openWorldHint`, from MCP spec rev. 2025-03-26). These are *server-supplied claims*, and the
   spec itself says clients "MUST consider tool annotations to be untrusted unless they come from
   a trusted server" — so they inform classification but never earn HIGH confidence on their own.
3. **LOW** — name/description keyword heuristics only (regex over tool name + description:
   `exec|run|shell` → `CODE_EXEC`, `write|delete|update|remove` → `FILE_WRITE`,
   `fetch|http|search|browse|scrape` → `NETWORK_EGRESS` + likely `UNTRUSTED_EXTERNAL`,
   `key|token|secret|credential|auth` → `CREDENTIAL_ACCESS`, `delegate|handoff|spawn|call_agent` →
   `AGENT_DELEGATION`). This is the least reliable signal and is always surfaced as such in
   reports.

## 3. Trust boundary definition

A path from a source to a sink is considered **mitigated** only if it passes through a node that
is one of:

1. **Human-in-the-loop confirmation** — a LangGraph `interrupt()`-based review node, or an MCP
   client elicitation flow that requires explicit user confirmation before a destructive/open-world
   call proceeds.
2. **Deterministic, code-based validator** — detected via AST/schema inspection: pydantic model
   validation with rejection, a regex `fullmatch` allowlist check with a rejection branch, or
   equivalent structural gating. Never an LLM call — a second model invocation asked to
   "double check" is still non-deterministic and is exactly the failure mode rule 4 (§4) targets.
3. **Declared SDK guardrail** — an OpenAI Agents SDK *tool* guardrail
   (`@function_tool(tool_input_guardrails=[...])`, `tool.tool_input_guardrails = [...]`, JS
   `tool({inputGuardrails})`), which runs on that tool's arguments or result. Agent-level
   `input_guardrails` / `output_guardrails` are not boundaries (decision D26): they run only on the
   first agent's user input and on the final answer, never on a tool result. It is a
   deliberate code-level reject control, so it is trusted as declared; its implementation is not
   analyzed (see §7). Google ADK's `before_tool_callback` is treated the same way (decision D5),
   on the agent and the tools it calls. Likewise, a node named in LangGraph's
   `compile(interrupt_before/after=[...])` is a human-in-the-loop pause and counts under (1), as do
   the other frameworks' declared approval gates (decision D10): Pydantic AI
   `requires_approval=True` / `ApprovalRequiredToolset`, AutoGen
   `CodeExecutorAgent(approval_func=...)`, ADK `FunctionTool(require_confirmation=True)` (literal
   `True` only; a callable decides per call and is not trusted). LangChain's human-in-the-loop
   middleware (`humanInTheLoopMiddleware({interruptOn})` in TypeScript,
   `HumanInTheLoopMiddleware(interrupt_on=...)` in Python) counts for the tools it names with `true`
   or a settings object; a `when:` predicate decides at run time, so it does not count and is
   reported as `conditional_approval` (D19, D22). Middleware is configured per agent, so a tool is
   approved only if every agent in the file that uses it approves it. LangGraph.js
   `compile({interruptBefore|interruptAfter})` (`"*"` included), `createReactAgent({interruptBefore:
   ["tools"]})` and an `interrupt()` imported from `@langchain/langgraph` count like their Python
   counterparts. In the Vercel AI SDK, approval is resolved per agent call the way the SDK
   resolves it at run time (`resolveToolApproval`, ai 7.1.1): a call's `toolApproval` function
   decides for every tool; otherwise the call's entry for the tool (`"user-approval"` or `{type:
   "user-approval"}` count; `"approved"`, `"denied"`, `"not-applicable"` do not); otherwise the
   tool's own `needsApproval: true`. A function at any level is `conditional_approval`. In a
   hand-rolled loop (D30) a tool is approved when every place the loop dispatches it sits behind an
   `input()` confirmation that skips or aborts the dispatch on refusal; only the literal shape
   counts: the reply (`input(...)` directly or through a variable, `.strip()` / `.lower()` allowed)
   compared with a string literal or a literal collection of strings, as `if reply != "y":
   continue / break / return / raise` before the dispatch (same or an enclosing statement list of
   the same function) or the dispatch inside `if reply == "y":`. A check in another function
   (`if not confirm(name)`), a bare `if input(...)`, or a refusal branch that does not leave is not
   approval. Framework-injected context
   parameters (`RunContext`, `RunContextWrapper`, ADK `ToolContext`/`tool_context`, AutoGen
   `CancellationToken`) are not treated as model input.
4. **User-registered override** — an explicit, opt-in entry in a checked-in config file
   (`.agent-boundary-scan.yml`) naming a specific node (by qualified function name / node id) as a
   trusted boundary, for validators the static heuristics can't recognize. This is the one place
   the tool takes the user's word for it, and every finding cleared this way is still reported as
   **suppressed** (console section, JSON `suppressed` list with `suppressed_by`, SARIF results
   carrying a spec `suppressions` entry of kind `external`), so it's auditable, not silent.
   Suppressed findings never affect the exit code. (Before 1.3 this was promised here but not
   implemented: cleared findings vanished from every output.)

   **Why a config file, not an in-code decorator.** A decorator (e.g. `@trusted_boundary`) can only
   attach to Python source — but this tool must support MCP-manifest-only deployments where, per §7,
   there is no source to decorate, only a JSON schema. A config file works identically across both
   input types, keeps every trust override in one diffable place a security reviewer sees in a single
   PR hunk instead of scattered through arbitrary source, and mirrors how established SAST tooling
   (CodeQL/Semgrep) centralizes suppressions — auditable, not buried.

   **TypeScript/JavaScript MCP tools** (decisions D13-D16; the Python-specific call names above,
   `.validate()`, `interrupt()` and `re.match`, do not apply). The MCP SDK validates a tool's
   arguments against its input schema and rejects anything else before the handler runs (verified
   in `@modelcontextprotocol/sdk` 1.32.2 and `@modelcontextprotocol/server` 2.4.0), so:
   - a zod parameter is *constrained* when it is `z.enum` / `z.nativeEnum` / `z.literal`, or a
     string with a literal `.regex(/^...$/)` anchored at both ends (no `m` flag, no top-level `|`,
     not a match-anything body such as `^.*$`); numbers and booleans are *scalar*: untainted but not
     an allowlist; anything else, including every schema the scanner cannot read, is *free text*;
   - the same holds for agent-framework tools whose framework validates arguments before the tool
     runs (D20; verified for LangChain JS `tool()`, which throws `ToolInputParsingException`, and
     AI SDK `inputSchema` / v4 `parameters`, checked in `doParseToolCall`, which throws
     `InvalidToolInputError`). A tool named in a call's `experimental_refineToolInput` gets no
     credit, because the refinement rewrites the input after it was validated; a provider tool's
     schema is the provider's and is not read;
   - constrained and scalar parameters are not tainted (`args.mode` is clean, `args.command` is
     not); a constrained parameter acts as a guard on that parameter. With no free-text parameter and
     at least one constrained, the schema alone makes the tool a trust boundary. With free-text
     parameters as well, the tool is a boundary only if the handler was scanned in full (resolved,
     within the helper budget) and none of them reaches a dangerous call (D13 relaxed under D18:
     `{mode: enum, note: string}` that only logs `note` is a boundary, while
     `{mode: enum, command: string}` that runs `command` still reaches its shell);
   - in the handler, `if (!ALLOWED.includes(x)) throw ...` / `.has(x)` is an allowlist check only
     when the tool's input itself is the value looked up (not `x.includes(";")`, a blocklist, nor a
     check on a value derived by a call such as `(await fetch(url)).status`), the lookup is in the
     condition of an `if` with a branch that throws, and the collection is not input-derived.
     Lookups used to filter or search data gate nothing (found on the official `memory` server,
     where they cleared tools that write files).

   **Allowlist guards, both languages (D15, D16, D18; 1.4).** Python follows the same rule:
   `if cmd not in ALLOWED: raise` counts only when the input itself is looked up, the comparison
   is in the condition of an `if` with a branch that raises, and the collection is neither
   input-derived nor a string (a substring test). Before 1.4, any `in` comparison plus any `raise`
   anywhere in a tool or its helpers cleared it, so a blocklist (`if ";" in cmd: raise`) hid a
   CRITICAL shell tool. `assert x in ALLOWED` is not a guard: it is not an `if`, and `python -O`
   removes it. A guard **clears only the value it checks** (D18): placed directly in a function's
   body (not nested) before any other use of that parameter, it makes the parameter clean for the
   rest of that function, whether the function is the tool or a helper that checks its own
   parameter first (`def fetch_docs(page): if page not in PAGES: raise ...`). TypeScript also
   cleans one property of an object parameter (`args.c`); Python taint is per name, so a guard on
   `state["cmd"]` cleans nothing. A check of where a URL points (`new URL(u).hostname`,
   `urlparse(u).hostname`) cleans `u`; a check of a transformed value (`c.trim()`), of an alias,
   or in a separate validator (`check(c); run(c)`) is still an allowlist check but cleans nothing.
   A tool is a boundary through an allowlist only if it has a guard with a rejection **and no
   tainted input still reaches a dangerous call**, so an unchecked second parameter keeps the tool
   open. If the helper budget runs out (`analysis_limit`), no guard counts: an unchecked input may
   reach a dangerous call in a helper that was not read. The other validator kinds (`.validate()`, `re.fullmatch` with a rejection) are unchanged
   and still judge the tool as a whole (§7).

**Explicitly not a boundary:** a bare content sanitizer/transformer with no deterministic
rejection path (e.g., stripping HTML or "cleaning" text), and any purely prompt-based instruction
to the model. The pajaMAS demos show sanitization-style mitigations getting bypassed (e.g., URL
anchors that current mitigations miss), and PFI's whole thesis is that identifying untrusted data
is necessary but not sufficient — you need an enforcement gate, not just cleaned text. For a
security tool, a silently-cleared path that isn't actually safe (false negative) is worse than an
extra flag a reviewer has to dismiss (false positive), so the default is strict.

## 4. Architecture

```mermaid
flowchart LR
    subgraph Extraction
        A1[MCP manifest parser]
        A2[FastMCP source parser]
        A3[LangGraph source parser]
        A4[OpenAI Agents SDK parser]
        A5[CrewAI parser]
        A6[Pydantic AI / AutoGen / ADK parsers]
        A7[TypeScript MCP parser<br/>optional ts extra]
    end
    subgraph Classification
        B[Capability + source classifier]
    end
    subgraph Graph
        C[networkx graph builder]
    end
    subgraph Analysis
        D[Trust boundary detector]
        E[Taint path enumeration]
        F[Rule engine]
        G[Severity + confidence scorer]
    end
    subgraph Reporting
        H1[Console]
        H2[JSON]
        H3[SARIF]
    end
    A1 --> B
    A2 --> B
    A3 --> B
    A4 --> B
    A5 --> B
    A6 --> B
    A7 --> B
    B --> C
    C --> D
    C --> E
    D --> F
    E --> F
    F --> G
    G --> H1
    G --> H2
    G --> H3
```

- **Extraction**: parses MCP manifests (JSON tool schemas), FastMCP server source (`@mcp.tool`
  bodies, giving HIGH-confidence MCP analysis), OpenAI Agents SDK source (`Agent(tools=, handoffs=)`),
  CrewAI source (`Agent`/`Crew`, `allow_delegation`), Pydantic AI source (`Agent(tools=,
  toolsets=)`, `@agent.tool`/`@agent.tool_plain`, `Tool(...)`, agent delegation from a tool body),
  AutoGen AgentChat source (`AssistantAgent(tools=, handoffs=)`, `FunctionTool`, `CodeExecutorAgent`,
  teams as shared-conversation DATA_FLOW, `DiGraphBuilder` edges), Google ADK source (`Agent` /
  `LlmAgent` and workflow agents, `tools=`, `sub_agents=`, `AgentTool`, `code_executor=`), and
  TypeScript/JavaScript (`extraction/typescript/`, tree-sitter, optional `ts` extra; `dispatch.py`
  reads each file once and runs every framework parser whose import it finds): MCP servers
  (`server.tool` / `server.registerTool`, SDK 1.x and 2.x; zod input schemas; handler bodies
  scanned with import-canonicalized calls and input taint) and LangGraph.js / LangChain JS
  (`langgraph.py`: `StateGraph` builders chained or on a variable, `ToolNode`, `createReactAgent`,
  `createAgent`, `tool()` and its class forms, `Command` / `Send` / `ends` routing, approvals;
  verified against @langchain/langgraph 1.7.7, @langchain/core 1.5.2 and langchain 1.6.10), the
  Vercel AI SDK (`ai_sdk.py`: `generateText` / `streamText` calls and `ToolLoopAgent` /
  `Experimental_Agent` objects with a `tools` object, tool definitions in every v4-v7 spelling,
  provider tools with an `execute`, `toolApproval` / `needsApproval`, a tool that runs a sub-agent;
  verified against ai 7.1.1, 5.0.296 and 4.3.19), OpenAI Agents JS (`openai_agents.py`: `Agent`
  / `RealtimeAgent` / `SandboxAgent`, `tool()`, `asTool`, handoffs, built-in tools, approvals and
  tool guardrails; verified against @openai/agents 0.23.1; the helpers the agent parsers share
  are in `agents.py`), the SDKs' own tool runners (`sdk_runners.py`: Anthropic `toolRunner`,
  OpenAI `runTools`; verified against @anthropic-ai/sdk e737745 and openai-node 92a854a), and
  LangGraph Python source (AST-walked
  for `StateGraph`/`add_node`/`add_edge`/`add_conditional_edges` graph construction, plus the four
  tool-wiring idioms — `ToolNode`, `create_react_agent`, `create_agent`, and in-body
  `llm.bind_tools(...)` — that link an agent to its tools) into a normalized IR of nodes and edges.
  Agent tool-wiring is covered beyond the explicit `ToolNode` form because `create_react_agent` /
  `create_agent` / `bind_tools` is the mainstream way real LangGraph apps bind tools; missing it
  would blind the analyzer to the common case (see §7). Modern multi-agent control flow is also
  resolved: `Command(goto=...)` and `Send(...)` handoffs (returned from node/tool bodies, including
  handoff tools) become edges, `add_edge(["a", "b"], "c")` join edges and `"x" if c else "y"`
  endpoints become one edge per possible endpoint, and `compile(interrupt_before/after=[...])` marks nodes as
  human-in-the-loop boundaries. Node bodies are scanned interprocedurally (local helpers included).
  Tool lists given as a variable (`tools=tools`) are resolved to the list/tuple literal they were
  assigned (also `a + b` and `*splat`); a list that is reassigned or mutated has its literal part
  analyzed and the rest reported as Unresolved. A tool instance held in a variable
  (`search = SearchTool()`, then `tools=[search]`) is analyzed under its class name. Class-based tools
  (a class deriving `BaseTool`/`StructuredTool`, LangChain and CrewAI) are analyzed from their `_run`
  (else `_arun`) body exactly like a `@tool` function; `self`/`cls` are not treated as input. Other
  methods and helper calls through `self.` are not followed. A `.py` file is run through every Python parser and the results merged (`parse_python_source`);
  the ambiguous `Agent(...)` constructor is import-gated (`agents` vs `crewai`) so the OpenAI and
  CrewAI parsers never mis-parse each other's files. The Anthropic SDK's tool runner
  (`client.beta.messages.tool_runner(tools=[...])`) is read by `extraction/sdk_runners.py`, and
  hand-rolled loops around raw `create` calls by `extraction/raw_loops.py` (registered last, so a
  tool a framework or runner declares keeps its unmarked node); the two share `sdk_base.py`. Shared
  AST helpers live in `extraction/common.py`.
- **Classification**: applies the taxonomy in §2 to every node, recording capability, source
  category, and confidence. Call signatures live in one table per language
  (`graph/call_tables.py`), selected by `Node.language`, so a language's table can never change how
  another is classified.
- **Graph construction**: builds a `networkx.DiGraph` — nodes carry classification metadata, edges
  represent calls/data flow/delegation. An MCP source gets a synthesized client hub wired to every
  tool, and each delegation edge gets a data-flow back-edge (a tool's output returns to its caller).
- **Trust boundary detection**: tags nodes matching §3 as boundaries.
- **Taint reachability**: for every `UNTRUSTED_EXTERNAL` (or semi-trusted `USER_INPUT`) source and
  every exploitable sink, a breadth-first search on the graph with all boundary nodes removed
  decides whether a boundary-free route exists, and yields a shortest one as the example path. This
  is exact, linear-time and has no length limit. (Up to 1.2 the tool enumerated simple paths with a
  12-edge cutoff it did not report: a route with 12+ intermediate nodes was silently missed, even
  under `--strict`.) Rule 1 vs rule 4 is decided by a second search that also avoids "fake guard"
  nodes: any route without one makes the finding confused-deputy.
- **Rule engine**: pattern-matches the graph + unmitigated paths against the five rules (§5).
- **Scoring**: applies the deterministic severity/confidence tables (§6).
- **Reporting**: renders findings as a console table, JSON, and SARIF.

## 5. Rule set

| # | Rule | Detection logic | Rationale / citation |
|---|---|---|---|
| 1 | **Confused deputy path** | Unmitigated path exists from a source to any sink capability | Direct instance of CWE-441 / Hardy's 1988 formulation; operationalized by InjecAgent and AgentDojo as the exact scenario their benchmarks measure agents falling for |
| 2 | **Lethal trifecta configuration** | A single agent/reachable subgraph simultaneously has: access to a `CREDENTIAL_ACCESS`-or-sensitive-`READ`-capability node, a reachable `UNTRUSTED_EXTERNAL` source, and a reachable `NETWORK_EGRESS` sink | Willison's lethal trifecta (private data + untrusted content + external communication); this is a co-occurrence check over the reachable subgraph, not a path check — it flags the *configuration* even before a concrete exploit path is confirmed |
| 3 | **Cyclic delegation** | A cycle exists in the `AGENT_DELEGATION` subgraph (A→B→...→A) | pajaMAS's MAS-hijacking findings and the "toxic agent flow" framing (arXiv 2506.23260) show that individually-authorized hops can compose into an unauthorized outcome; a delegation cycle is the concrete mechanism for re-entering a privileged path and bypassing per-hop limits. "Capability Gates Are Not Authorization" (2606.28679) is the direct argument for why gating each hop isn't enough on its own |
| 4 | **Guardrail-only enforcement** | The only node between a source and sink that looks like a control is classified as a prompt-based instruction, not a §3 boundary | PFI's core thesis: prompt-based instructions are not a systems-security control; MCP spec language that annotation hints are claims to verify, not approval gates, reinforces treating any purely-prompt "check" as non-mitigating |
| 5 | **Tool injection** | A TOOL node's own input parameter flows (unsanitized) to a dangerous sink within its body — intra-tool value-level taint | The other axis of agent security (see §5a): a classic injection bug in the tool implementation, independent of the graph. Validated by VIPER-MCP (arXiv 2605.21392), which found 106 zero-day CVEs across ~40k MCP servers with this analysis. Per-capability CWE: CODE_EXEC→CWE-78, NETWORK_EGRESS→CWE-918 (SSRF), FILE_WRITE→CWE-22 |

### 5a. Why two axes — and why the inter-node dataflow is reachability, not value-tracking

There are two independent questions in agent security, and the published static-analysis literature
separates them the same way:

- **Cross-agent reachability** (rules 1–4): *can* untrusted data reach a privileged sink across the
  agent graph? The definitive framing is **AgentFlow** (arXiv 2607.01640, "the first static analysis
  framework" for agent programs, covering the same frameworks we do). It deliberately **treats the
  LLM as a taint-propagating conduit and models dataflow as reachability over an over-approximating
  graph, not fine-grained value-level analysis.** This is the correct model, not a shortcut: between
  nodes, data flows through the model's context, and the confused-deputy threat *assumes* the LLM
  will carry poisoned content forward (that is what prompt injection does). "The value provably does
  not flow" is almost never a safe conclusion at the graph level — which is exactly why runtime
  defenses (PFI, MiniScope, CaMeL) exist. Full inter-node value-level dataflow is therefore
  deliberately **not** attempted: it would add false negatives (the unacceptable failure mode) for
  no real precision gain.
- **Intra-tool injectability** (rule 5): does a single tool's *own* declared input flow to a
  dangerous sink inside its implementation? This is classic, tractable value-level taint (VIPER-MCP),
  applied only within a TOOL body — no LLM conduit involved, so no false-negative risk. It is
  **additive** (a distinct finding, never used to suppress a reachability finding), and only fires
  for TOOL nodes, whose parameters are the LLM-provided arguments (AGENT nodes take the graph `state`
  and are covered by the reachability rules). Sanitizers (`shlex.quote`, `int()`, …) and constant
  arguments neutralize taint; the sanitizer set is kept short so the tool under-sanitizes toward
  flagging (a false positive, the safe direction) rather than missing a real injection.

`agent-boundary-scan` runs both axes; AgentFlow does the first, VIPER-MCP the second — combining them
in one tool is the distinguishing position.

CWE mapping is informal, per the spec's own instruction — LLM-specific agent patterns don't have
precise CWE numbers yet. Rules 1 and 3 map cleanly to **CWE-441**. Rules 2 and 4 don't have a
clean 1:1 CWE; nearest analogues are **CWE-668** (Exposure of Resource to Wrong Sphere) for the
trifecta and **CWE-863** (Incorrect Authorization) for guardrail-only. These are noted as
approximate in the rule engine's output, not asserted as authoritative.

## 6. Severity and confidence scoring

(Remediation advice, §6a, sits alongside these two axes and does not affect either.)

Severity and confidence are tracked as **separate axes**, deliberately not collapsed into one
number — severity says how bad a real finding would be; confidence says how sure we are the
classification behind it is correct. Folding them together would hide exactly the false-negative
risk §7 requires surfacing.

**Severity** (deterministic tiering, no path/sink combination scored dynamically):

| Condition | Severity |
|---|---|
| No boundary, sink ∈ {`CODE_EXEC`, `CREDENTIAL_ACCESS`} | CRITICAL |
| No boundary, sink ∈ {`FILE_WRITE`, `NETWORK_EGRESS`, `AGENT_DELEGATION`, `EXTERNAL_ACTION`}, or lethal-trifecta config detected | HIGH |
| Guardrail-only boundary present (rule 4) | one tier down from the no-boundary case for that sink, floored at MEDIUM — a prompt-based check helps a little, never enough to fully clear |
| Cyclic delegation with no immediately reachable dangerous sink, or trifecta-adjacent path touching only `READ_ONLY_QUERY`/`FILE_READ` | LOW |

The `tool-injection` rule (§5, rule 5) uses the same sink-severity table applied to the injectable
capability, at HIGH confidence (the value-level flow is observed in the tool body), unless the D3
cap below applies.

**Confidence** describes the evidence behind the severity it accompanies. Classification records a
tier per capability and for the source category (§2c). For one sink capability, confidence is the
weaker of (a) the source signal, taking the most-confident source when several reach the sink (one
solid source confirms exposure), and (b) the evidence for that capability. Intermediate routing
nodes are excluded: their default `READ_ONLY_QUERY` classification says nothing about this flow.
Severity is computed only from capabilities untrusted input could trigger (a hardcoded
`subprocess.run("uptime")` does not make a network sink CRITICAL).

Each confused-deputy / guardrail-only finding carries `capability_scores`: one (severity,
confidence) pair per exploitable capability, worst severity first. The finding's own severity and
confidence are the first pair's. Before 1.3 confidence was the node's best signal of any kind, so a
tool named `shell_status_report` that only POSTs over HTTP was reported CRITICAL (from the keyword
"shell") with HIGH confidence (from the unrelated HTTP call); it is now CRITICAL/LOW, with
NETWORK_EGRESS HIGH/HIGH listed alongside. The lethal trifecta takes the weakest of its three legs,
each judged by the evidence for its own role. `tool-injection` stays HIGH (value-level flow is
observed in the tool body).

**Inferred wiring (D3).** In a hand-rolled loop (D30) nothing declares which function runs for
which tool; the scanner infers it from a dispatch keyed by the declared tool names. Every node
such a loop produces is marked `wiring_inferred`, and a finding that exists only through marked
nodes has its confidence (and each `capability_scores` entry) capped at MEDIUM, with a note in its
evidence. "Only through" is checked per rule: confused-deputy / guardrail-only when no source
reaches the sink on a route avoiding boundaries, fake guards (rule 1) and marked nodes; the lethal
trifecta when its three legs no longer meet in one connected part once marked nodes are removed;
a cycle with a marked member; a tool-injection on a marked tool. Severity is never changed, and the
default gate (`--min-confidence LOW`) still fails on a capped CRITICAL or HIGH finding.

**How the two axes surface in the integration targets** (so the tool is usable in a pipeline on day
one, not just as a report generator):

- **Severity → SARIF `level`**: `error` for CRITICAL/HIGH, `warning` for MEDIUM, `note` for LOW.
  Additionally emitted as a numeric `security-severity` property (CVSS-style band) so GitHub code
  scanning ranks and sorts findings instead of showing them flat.
- **Confidence → SARIF `properties.precision`**: `high` / `medium` / `low` (CodeQL's `very-high` tier is unused). This
  reuses the exact convention CodeQL uses to separate "how bad" from "how sure," so anyone who has
  used GitHub code scanning sees a familiar field rather than a bespoke one.
- **CLI exit code**: `scan` exits non-zero if any finding is CRITICAL or HIGH **severity, regardless
  of confidence** — a LOW-confidence CRITICAL still fails the gate. This is consistent with the
  "false negative is worse than false positive" stance in §3, and makes `scan` usable as a CI gate
  out of the box without the user first writing threshold logic against the JSON output. The exact
  severity threshold that trips the exit code is configurable (default: HIGH). An optional
  `--min-confidence` / `min_confidence` (default LOW, so the default is unchanged) lets a CI gate ignore
  findings below a confidence floor; they are still reported. Severity and scoring are untouched.

### 6a. Remediation advice

Each finding carries a `remediation` string (console `fix:` line, JSON `remediation`, SARIF
`properties.remediation`). It is static, deterministic text chosen by rule and by the sink's worst
capability (`rules/remediation.py`), e.g. a `CODE_EXEC` sink is told to remove the tool or sandbox
and allowlist it, a `NETWORK_EGRESS` sink an allowlist that rejects and a block on private/metadata
ranges, and a `tool-injection` finding what to change in the tool body. Advice is ordered
strongest-first: remove the capability, contain it, validate deterministically; **human approval is
offered only last**, because approval prompts are routinely rubber-stamped and only protect anything
if someone reads each call. Removing the tool, a rejecting validator, or approval clears the finding
(§3); containment such as a sandbox reduces impact but is invisible to static analysis, so the advice
points at `trusted_boundaries` to record it (and any validator the heuristics cannot recognize). It is guidance, not proof that
a given fix is sufficient, and it never changes severity or confidence. The console also cross-
references a tool's `confused-deputy` and `tool-injection` findings ("see also") since one dangerous
tool is deliberately reported under both, and prints the MCP client hub as `mcp_client` rather than its
internal id (JSON/SARIF keep the stable id).

## 7. Known limitations / false-negative risks

- **Phase 2 frameworks (verified against pydantic-ai-slim 2.79.0, autogen-agentchat 0.7.5,
  google-adk 2.16.0).** Sandboxed code executors are still CODE_EXEC (decision D11); Google-hosted
  search (`google_search`, `enterprise_web_search`) is an untrusted source but not an egress sink
  (its query goes to a fixed endpoint), while `url_context` / `load_web_page` fetch model-chosen
  URLs and are both. Toolsets that cannot be seen statically (MCP servers, `McpWorkbench`, ADK
  `*Toolset`) are `external_toolset`; their tools are not analyzed. Cycle detection (rule 3) ignores
  DATA_FLOW edges: a result returning to its caller, a team's shared conversation and the MCP hub's
  return path are not delegation (without this, every ADK parent/sub-agent pair and every AutoGen
  team formed a "cycle").
- **Graphs and their nodes (roadmap Phase 6a, D32, D33).** Each LangGraph builder (Python
  `StateGraph(...)`, JS `new StateGraph(...)`) is its own graph, keyed by the file and line where it
  is created (`file:line.col` when two builders are created on one line, 1.8.1), as D17 keys an
  MCP server; two builders in one file no longer share `__start__` /
  `__end__`, so lethal-trifecta cannot take one leg from each. Interrupts and approvals apply only
  in the builder they are declared on. A builder reached through a function parameter (edges added
  in a helper that takes `workflow`) has no key and joins its file; a file's graphs are never cut
  apart: when an edge names a node declared only in another graph of the same file, the two are
  analyzed together (a name both declare is `duplicate_node_name`). No node is created silently:
  an edge to a name no graph declares is `undeclared_node` (it used to become an empty placeholder
  that hid every path through it), and a node whose action has no readable body is
  `unresolved_node_action`, labelled `compiled subgraph` for a `builder.compile()` whose builder
  cannot be found. Python actions now read: a `ToolNode` held in a variable, `partial(fn, ...)`,
  `RunnableCallable(fn)` / `RunnableLambda(fn)`, and lambdas (their body is scanned). Not
  resolved, so reported: a method on an object from a container (`agents["research"].run`, the
  whole of gpt-researcher's graph). A method on another receiver no longer resolves to a
  same-named function of the module (`x.run` to a module-level `run`): see D39 below.
- **Subgraphs (roadmap Phase 6b, D34, D36).** A compiled graph used as a node (`b.compile()`
  inline, a variable, an import, `mod.attr`, or a function of the scanned code whose every return
  compiles the same builder) is inlined: its nodes are copied under ids `<node>/<inner>`, nested as
  `a/b/c`. The node itself stays as a pass-through (predecessors -> node -> the subgraph's entry
  nodes; its exit nodes take over the node's outgoing edges), so an `interrupt_before` on it, or a
  `trusted_boundaries` entry naming it, still applies, and no cycle back into it is created. A node
  or tool whose body, or a helper it calls, runs a compiled graph (`invoke` / `ainvoke` / `stream`
  / `astream` / `batch` / `abatch`; JS `invoke` / `stream` / `streamEvents` / `batch`) delegates to
  a copy under `<node>/<inner>`, with DATA_FLOW from its exits back. Entries are the targets of the
  subgraph's START edges (else its nodes nothing calls, else all of them); exits are the sources of
  its END edges plus agent nodes with no outgoing call (else all of them). A subgraph file that
  was not scanned but is within import reach (a single-file scan) is read for inlining only. An
  inlined builder is not also analyzed on its own, unless a copy was cut short (recursion, depth,
  size) or union-find joined it with other graphs. A builder compiled several times counts a node
  as a pause point only if every compile pauses there. Reported, never silent: recursion
  (`recursive subgraph`), nesting past 8 levels, more than 5000 copied nodes in one graph, a key
  whose file is out of reach or skipped (`not found`, the key shown relative to the scan root), and
  a graph whose builder cannot be determined. Ids that collide after namespacing get
  `@<file relative to the scan root>` (D36). Findings list the namespaced ids in `path` and
  `nodes_involved`; messages and evidence still use the nodes' names. Known limitations:
  - **Impossible round trip (false positive):** a path from an invoked subgraph's exit back
    through the invoking node into the same subgraph's entries is reported, although it runs only
    if the node runs again (4 findings in social-media-agent).
  - **Lookups in containers (1.8):** a graph taken from a container
    (`GRAPHS["ops"].invoke(...)`) is followed when the container is a module-level dict literal
    with literal keys that is never changed, and the key is a literal. Any other container holding
    a compiled graph (a computed key, a mutated dict, a list) is `unresolved_node_action`. A
    container with no compiled graph in it (`CHAINS["x"]`, `state["runner"]`) stays silent, since
    runnables are invoked everywhere.
  - **Cross-file compiles (1.8):** a `.compile()` of a builder imported from another scanned file
    counts toward that builder's "every compile pauses" rule, in both directions: an unpaused
    compile in the importer reopens the path, and a paused compile in the only file that compiles
    clears it. A single-file scan of the defining file does not see compiles in other files; a
    single-file scan of the importer combines its compiles with those of the subgraph file it
    reads (1.8.1; up to 1.8.0 it kept the subgraph file's own pause). A Python agent imported
    from another file is pulled in before subgraphs are inlined, so a compiled graph its tools
    run is inlined too (1.8.1).
  - **Shared tools:** a tool shared by a subgraph and another graph of one file is reported twice
    by tool-injection.
- **Imported agents (roadmap Phase 6c, D35).** Python agents referenced from another scanned file
  are pulled into the referencing file's graph, as the TypeScript parsers already did. Positions:
  - OpenAI Agents `handoffs` (also `handoff(x)`, and `x.handoffs = / .append / .extend /
    .insert`) and `x.as_tool(...)`;
  - Google ADK `sub_agents` and `AgentTool(x)`;
  - AutoGen team participants and `DiGraphBuilder().add_edge`;
  - CrewAI `Crew(agents=...)`;
  - Pydantic AI: a tool body calling `x.run` / `run_sync` / `run_stream` on an imported agent.

  How it works:
  - **References:** each parser records an imported name in those positions
    (`ExtractionResult.agent_refs`: `from m import x [as y]`, `m.x` through an imported module, or
    a name a `from m import *` may supply) and which module-level variables made which agents
    (`agents`: every binding, so an agent bound in `if` / `else` branches is pulled from each).
  - **Resolution:** the pipeline resolves the name through the imports
    (`ProjectIndex.resolve_binding`: re-exports, `__init__`, star imports, up to 5 hops,
    cycle-guarded).
  - **Content:** it copies in the agent and everything the defining file wires to it (tools,
    handoffs, sub-agents, team members, every edge kind), keeping the defining file's ids, then
    follows that file's own references breadth first, up to 5 pulls deep. An agent already pulled
    into the graph is wired, not copied again, so a cross-file cycle reaches cyclic-delegation.
  - **Shared and colliding nodes:** a node that is the same definition as one already in the graph
    (same id, file and line, e.g. a tool both files import) is one node: its approvals and
    guardrails hold only if both sides have them (D19), and `wiring_inferred` is kept (D3). A
    different node with the same id gets `@<file relative to the scan root>` (D36).
  - **Only the reference is rewired:** an edge of a LangGraph builder, or one ending at a node the
    file itself declares, is never taken for the imported name.
  - **Reach:** a single-file scan reads a file it did not scan for the agent only, within its
    directory tree (D2), and never test code unless `--include-tests` (subgraphs too).
  - **The defining file:** it is still analyzed on its own, since an agent module can be an entry
    point. Identical findings from both are merged.
  - **Failures:** exactly one `cross_file_agent` per failed reference, at the reference, with no
    `undeclared_node` beside it:
    - a module outside the scanned code;
    - a binding that is not an agent the scanner recognizes (a factory call, `.clone()`);
    - a file not analyzed (test code, a parse error);
    - nesting deeper than 5;
    - or an `ambiguous_import` / `unresolved_import`.

    A Pydantic AI `x.run(...)` receiver may well not be an agent (`conn.run(sql)`), so its failure
    is reported only when the name resolves into the scanned code.
  - **Imported tool wrappers:** `diag = FunctionTool(fn, ...)` / `Tool(fn, ...)` defined in another
    file is now read from its body there, approval included. One that cannot be followed is
    `unresolved_tool`.
  - **Imported tool marks:** an OpenAI Agents tool imported from another file keeps its
    `needs_approval` and tool guardrails, which are read from the defining file.

  CrewAI and AutoGen members, and other elements the parsers used to drop silently, are now
  reported (`dynamic_crew_agent(s)`, `dynamic_participant(s)`, `dynamic_graph_edge`). A variable
  bound to several agents in one file keeps each binding as `var@line`. Known limitations:
  - **CrewAI over-approximation (false positives):**
    - an imported crew member's `allow_delegation` is in another file, so it is assumed to
      delegate to its new coworkers;
    - its own file's other crews' members come along with it.
  - **Not followed:** agents built in factories or class bodies (`@CrewBase`), or cloned
    (`x.clone(...)`), both reported; CrewAI `manager_agent`. Since 1.8, a variable rebound from
    the import (`worker = Agent(handoffs=[worker])`) is followed: inside its own call, and in
    module-level code that runs before it, the name means the import, as Python evaluates it; the
    local agent is `worker@line`. A file that imports the rebound name from that module still gets
    the original import (the index follows imports before local bindings).
  - **Pydantic AI (1.8):** delegation inside a helper the tool calls is followed, as `_scan_body`
    follows helpers (bounded). An agent run by a helper in another file is resolved in that
    helper's module (the reference carries the module, `AgentRef.module`), so it is followed even
    when the tool's file cannot name it; a failure is `cross_file_agent` at the tool, naming the
    module. A longer receiver (`pkg.mod.worker.run_sync()`) delegates only when
    `pkg.mod.worker` resolves to a binding in a scanned module; otherwise (`anyio.lowlevel.x.run`)
    it stays silent, as library calls do.
  - **Dense graphs:** 60 files all referencing each other take about 4 s, against 0.3 s with no
    pulls (each file's graph holds the whole application).
- **Name resolution (1.8, roadmap Phase 8a, D39).** Python names are resolved the way Python
  resolves them. A node action, a tool held in a variable or a helper call looks in the use
  site's enclosing functions (innermost first), then at module level, then through imports. A
  `def` nested in an unrelated function is never used. Up to 1.7 the first `def` of a name
  anywhere in the file won, so sync/async twin builders (`def build_a(): def step...` and
  `def build_b(): def step...`) both read the first `step`: a miss in one order and a false
  positive in the other. The rules in detail:
  - **Two definitions in one scope** keep first-wins and are reported as
    `ambiguous_definition`. `@overload` stubs do not count.
  - **Variables too (1.8.1):** a tool instance (`t = Runner()`), a wrapped tool
    (`t = FunctionTool(fn)`, `t = function_tool(fn)`, a Pydantic AI toolset, a `ToolNode`), an
    ADK or AutoGen code executor, and an agent named in `handoffs=[worker]` are read from the
    binding in the reference's innermost scope, so twin factories each get their own. Several
    bindings in one scope, or none in the scope chain, keep the file's first binding. A tool node
    is still one per name in a graph; when a second, different `def` of that name is used as a
    tool, it is reported as `duplicate_node_name` (up to 1.8.0 it was merged silently).
  - **Class methods** are reached only through `self.` / `cls.` in their class, or through a
    receiver every binding of which is `C(...)` for one class `C` of the module
    (`w = Worker(); add_node("w", w.run)`). Any other `obj.attr` node action is
    `unresolved_node_action`.
  - **Non-def bindings shadow defs.** In a node action or tool lookup, a name that the enclosing
    function binds other than by `def` (a parameter, an assignment, a loop or `with` target, an
    import) hides the module def, as in Python. It resolves only when the binding can be
    followed:
    - an alias (`x = other`);
    - a lambda;
    - a factory call whose every `return` gives the same def (`x = make_tool(...)`; nested
      factories up to 8 levels, as D23 does for TS).

    Otherwise the use is a gap: `unresolved_node_action`, or `unresolved_tool` when a def of that
    name exists in the file. Module-level bindings do not shadow, since the name may be an import.
- **Lists changed after construction (1.8, roadmap Phase 8a).** OpenAI Agents `tools` and
  `handoffs`, and Google ADK `tools` and `sub_agents`, are read when set or changed later on a
  local or an imported agent (`x.tools = [...]`, `+= [...]`, `.append(y)`, `.insert(i, y)`,
  `.extend([...])`), with every element shape and gap of the constructor. Up to 1.7,
  `boss.tools.append(AgentTool(agent=worker))` and `a.tools.append(run)` were dropped without a
  gap. Removals are ignored and an assignment adds to the constructor's list (an
  over-approximation: nothing is dropped). An ADK `x.before_tool_callback = cb` set later counts
  as the constructor argument does (D5). The same change on an object that is not a known agent
  is not agent wiring and is skipped. Not read: `x.tools[i] = y`, `setattr(...)`, and
  `require_confirmation` set on a tool after it is made.
- **Swarm handoffs (1.8, roadmap Phase 8a, D40).** In Python langgraph-swarm,
  `create_handoff_tool(agent_name="x")` in an agent's tools is a handoff (a CALL edge) from that
  agent to the agent named `x`, like an OpenAI Agents handoff. Up to 1.7 it was one TOOL node
  shared by every agent. That had two effects: swarm loops were never cycles, and the keyword
  `create` made the node a FILE_WRITE sink (a false positive). The rules in detail:
  - Only the `langgraph_swarm` function counts (imported directly, aliased or through the
    module); a project's own function of that name is still a tool.
  - Names are matched to the agents' `name=`, preferring agents in the same graph.
  - A name that matches no agent is `undeclared_node` (D32). A computed name is `dynamic_handoff`.
  - A handoff tool held in a variable assigned once (`to_bob = create_handoff_tool(...)`;
    `tools=[to_bob]`) is the same handoff (1.8.1).
  - Not modeled, reported: `langgraph_supervisor` (`create_supervisor`, its
    `create_handoff_tool` and `create_forward_message_tool`) is `unmodeled_framework` at each call
    (1.8, Phase 8b; up to 1.7 it was silent, and its handoff tool was a shared FILE_WRITE
    node). Its workers are still extracted. Not modeled: LangGraph.js `createHandoffTool`.
- **List path maps (1.8, roadmap Phase 8b).** `add_conditional_edges(src, fn, ["a", "b"])` with a
  list or tuple is read like the dict form: an edge to each listed node (START / END included); a
  computed element is `dynamic_conditional_target`. Up to 1.7 the whole call was
  `dynamic_conditional_edges` and its edges were lost.
- **Tool forms and aliases (Python, 1.8, roadmap Phase 8b).**
  - **`function_tool(fn, ...)` called as a function** (OpenAI Agents), inline, held in a
    variable or imported from another file, is the tool `fn` would be with the decorator: named
    by a literal `name_override`, else by `fn`; `fn`'s body is read (resolved by scope, D39);
    `needs_approval` follows D19/D22, and its guardrails count. A lambda is `dynamic_tool_ref`.
    Up to 1.7 the call form was missed with no gap (only a keyword guess on the variable's
    name). The decorator's `name_override` is still not read.
  - **Framework names through imports.** A decorator, wrapper or configuration imported under
    another name (`from agents import function_tool as ft`, `ToolNode as TN`,
    `HumanInTheLoopMiddleware as HITL`, `InterruptOnConfig`, `partial`, Pydantic AI `Tool`,
    `FunctionToolset`, `ApprovalRequiredToolset`, ADK `FunctionTool` / `AgentTool` / toolsets,
    AutoGen `FunctionTool` / `Handoff`, Anthropic `beta_tool`, `pydantic_function_tool`) is
    matched by what it was imported as, so an aliased approval still approves (up to 1.7 it was
    dropped: a false positive) and an aliased wrapper is read. A project's own callable of the
    same name is matched by name, as before; a name imported as an alias of something else is
    not. Constructors (`Agent`, `StateGraph`, `Crew`, ...) are still matched by name, and so is
    body evidence (`interrupt` imported as `ask` is not seen as a pause).
  - **Attribute tool references (D39).** `tools=[obj.attr]` is resolved as node actions are:
    `self.` / `cls.`, a receiver built from a module class, an imported module. Otherwise it is
    `unresolved_tool` when the file defines a function of that name; up to 1.7 that function's
    body was read, the wrong one when it was unrelated.
  - A wrapper imported at module level but rebound inside a function is no longer followed to
    the import (it was, for ADK, AutoGen and Pydantic AI).
- **TypeScript generics and gap locations (1.8, roadmap Phase 8b).** A generic node action or
  handler (`humanNode<S, U>`) is read through its type arguments, as `as T` / `satisfies T` /
  `x!` already were; up to 1.7 it was `unresolved_node_action`, and a pause in its body was not
  seen. A tool's name hint is the bare identifier (not `run as any`). Every TS gap names the file
  its line is in: a gap found in an imported file carried the importing file's name, and a tool
  list built in another file is reported at that expression.
- **LangGraph.js / LangChain JS (1.4, roadmap Phase 4a).** Same graph model and gaps as the Python
  parser: one graph per builder (D33); conditional edges without a literal path map, computed node names
  and edges are reported, not guessed. Node functions, tools and tool lists returned by a function
  of the scanned code (`makeNode(1)`, `getTools()`) are read through what it returns (D23: an
  arrow's body or each direct `return`; arguments are not substituted; a node or tool with several
  possible returns is reported; a tool list takes the union of its returns, with computed parts
  still reported); `Object.values(obj)` lists an object's values. Tools invoked by dynamic lookup inside a node
  (`toolsByName[name].invoke(...)`) are not seen. A headless `tool({name, schema})` has no server
  body (the client implements it) and is reported as `client_implemented_tool`. Not modeled: the
  `@langchain/langgraph-swarm` and `-supervisor` packages and the functional API (`entrypoint` /
  `task`).
- **Vercel AI SDK (1.4, roadmap Phase 4b).** An agent is a call site (`generateText` /
  `streamText`) or an agent object, with no code of its own: its node is named after the function
  around the call (D21, e.g. a route's `POST`), and that name only locates it (`name_is_locator`),
  so it is not read for capability keywords; an agent object's variable name still is. A call
  without `tools` is a plain completion and is not modeled. Not followed, reported: tool lists
  computed at run time (`await mcpClient.tools()`), agent options passed as an unreadable
  variable, a tool factory with several possible returns. Tools and `tools` objects returned by a
  function of the scanned code (`createDocument({session})`, the pattern of `vercel/ai-chatbot`)
  are read through what it returns (D23). A provider made in code (`const anthropic =
  createAnthropic(...)`) is still that package's provider (D24). A tool without `execute` is handled by the
  application (client-side or by the caller) and is reported as `client_implemented_tool`.
  Not modeled: `ai/rsc` `streamUI`, the UI hooks, schemas wrapped in `jsonSchema()` / `zodSchema()`
  (no schema credit). The user's own prompt is not modeled as an untrusted source, as for the
  other agent frameworks: sources come from what the tools read. Python parsers do not follow
  local factories yet (logged on the roadmap; no case in the benchmark corpus).
- **OpenAI Agents JS (1.4, roadmap Phase 4c, verified against @openai/agents 0.23.1).** Same model
  as the Python parser: `new Agent` / `Agent.create` / `new RealtimeAgent` / `new SandboxAgent`
  are agents (named by variable, D21); `tools` delegate, `handoffs` (also set later with
  `x.handoffs = [...]` / `.push(...)`) are CALL edges, followed into other files. A zod
  `parameters` earns schema credit (D20); a JSON-schema object does not, because `tool()` only
  `JSON.parse`s it. `agent.asTool()` is a tool that delegates to the agent (D27). Built-in tools are
  classified by class (D25): hosted web and file search are sources only, code interpreter /
  shell / sandbox `shell()` are code execution, apply-patch / sandbox `filesystem()` are file
  writes, computer use is both code execution and a source. `mcpServers` and `hostedMcpTool` are
  `external_toolset`. A SandboxAgent without `capabilities` gets the SDK's default set (shell and
  filesystem included). Not modeled: `agent.clone()`, run-level guardrails, tools added at run time.
- **SDK tool runners (roadmap Phase 5a, D28, D29; verified against anthropic-sdk-python c7000d8,
  @anthropic-ai/sdk e737745 and openai-node 92a854a).** The SDKs' own agent loops: Anthropic
  `tool_runner` (Python) / `toolRunner` (TS) and OpenAI Node `runTools`. The code declares which
  function runs for each tool, so these are modeled like an agent framework, without the D3 cap
  that 5b's hand-rolled loops get. Each runner call is an agent named after the function around it
  (D21, a locator only). Schema credit (D20) only where the SDK validates arguments before the
  function runs: `betaZodTool`, `betaStandardSchemaTool` with a zod schema, `zodFunction`. None for
  `betaTool` (its `parse` is a type cast), a raw `runTools` function (`JSON.parse` checks syntax
  only), or `@beta_tool` (pydantic checks type hints, and there is no Python type-hint credit).
  SDK tools are classified by factory or class name (D28; bash, read / write / edit / glob / grep,
  memory, and the agent toolset as its six tools). A class of the scanned code deriving from the
  SDK's browser or computer toolset is named by that SDK class, so findings show e.g.
  `BetaAbstractBrowserToolset20260801` with the user's class as the node id and location; a
  toolset's `confirm` callback is `conditional_approval` (D19). A tool given by API type (`{"type":
  "web_search_20250305"}`, `{type: "code_interpreter"}`) is a node `api:<type>`, classified by type
  family (D29); the prefix keeps the table from matching a user's own `web_search` function. MCP
  helpers are `external_toolset`; a schema with no function is `client_implemented_tool`. A
  Python class deriving from `BetaBuiltinFunctionTool` or `BetaRunnableToolset` (or the async
  forms) has its `call` method scanned, also when inherited from a class of the scanned code; a TS
  `new ParsingToolFunction({function})` is scanned without credit (its `parse` is the
  application's). A TS file is claimed by this parser only if it calls a runner: importing the SDK
  alone is what every app calling a model does. Not followed, reported: tool lists that cannot be
  read, a tool object built from a spread (`{...make(), name}`), a variable assigned several values in the
  runner's scope (the parser does not take the first one), a Python tool returned by a local
  function (no Python D23 yet), a class of the scanned code that is not an SDK tool. Not modeled:
  a memory tool's stored notes as an untrusted source for a later run.
- **Hand-rolled loops (roadmap Phase 5b, D30, D3; Python only).** A raw OpenAI
  `chat.completions` / `responses` or Anthropic `messages` call (`create`, `stream`, `parse`, also
  through `beta.` / `with_raw_response.`) with a readable `tools=` list is an agent named per D21.
  Its tools are the declared schemas (OpenAI chat, OpenAI responses, Anthropic, and
  `openai.pydantic_function_tool` / `pydantic_responses_function_tool`); built-in types are `api:<type>` nodes as in 5a. Which code runs
  for a tool is inferred from a dispatch anywhere in the file, matched only through a declared tool
  name, so an unrelated dict or comparison is never read as one: a dict literal, a
  `{f.__name__: f ...}` / `{t.name: t ...}` registry over a readable list, `if` / `elif` / `match`
  on the name (the branch is the body; a single function of the scanned code it calls lends its
  parameters as the tool input), a class instance's `execute` / `run` / `__call__`, a bound method,
  a lambda, or a package function (recorded as that call, with the tool input flowing into it).
  No schema credit, `strict` included: arguments arrive through `json.loads`. Every finding
  resting only on this wiring is capped at MEDIUM confidence (§6). Reported: a declared tool with
  no dispatch (`client_implemented_tool`), a name dispatched to several functions
  (`ambiguous_dispatch`, all linked), `getattr(x, name)(...)` / `globals()[name](...)`
  (`dynamic_dispatch`), unreadable parts of a list, non-literal names. A tool list that cannot be
  read at all (a parameter, `**params`, a computed value) is a pass-through, usually a framework's
  model adapter forwarding its caller's tools (38 such calls in the corpus): reported as
  `dynamic_tool_list` only when the same file dispatches by a computed name (swarm's `core.py`),
  otherwise not modeled. **Known false negatives:** a loop whose tool table is built at run time
  and dispatched in another module (anthropic-quickstarts' `agents/agent.py`) produces nothing;
  swarm's `Agent(functions=[...])` is not read as a framework; TypeScript loops, and other
  providers' clients (LiteLLM, Ollama, Groq's own SDK), are not read.
- **OpenAI Agents parity fixes (Python, 1.4).** `agent.as_tool(...)` is now a tool delegating to
  the agent (it was a node literally named `as_tool`); `mcp_servers` and `HostedMCPTool` are
  `external_toolset` (they were ignored); `@function_tool(needs_approval=True)` counts as approval
  (D22); handoffs set after construction (`x.handoffs.append(handoff(agent=y))`) and generic
  constructors (`Agent[Ctx](...)`, for every framework) are recognized. Known gap: a variable bound
  to several agents in one file (`agent = Agent(...)` in each test function) keeps only its first
  binding; the others are not analyzed (roadmap). Since Phase 6a (verified against
  openai-agents-python 2c98a7a): `SandboxAgent` and `RealtimeAgent` are agents and
  `realtime_handoff(...)` a handoff (they were silent), and a SandboxAgent's `capabilities` are
  modeled as in the JS parser: `Shell()` and `Filesystem()` become `sandboxShell` (code execution)
  and `sandboxFilesystem` (file write); no `capabilities`, or `Capabilities.default()`, is the SDK's
  default set (both); a list that is not literal is `dynamic_tool_list`. A handoff held in a
  variable (`h = handoff(agent)`, then `handoffs=[h]`) is not followed and shows as
  `undeclared_node` (roadmap).
- **TypeScript/JavaScript MCP servers (1.4, verified against `@modelcontextprotocol/sdk` 1.32.2
  and `@modelcontextprotocol/server` 2.4.0).** TS agent frameworks other than LangGraph.js /
  LangChain JS, the AI SDK and OpenAI Agents JS, and TypeScript hand-rolled loops, are future work. Imports resolve between scanned
  files by relative path (`.js` specifiers map to `.ts`; `index` files; re-exports, namespace
  and default imports, `require`) and, since Phase 4b.1, through tsconfig / jsconfig path aliases
  (`extraction/typescript/tsconfig.py`: the nearest config up to the project's `package.json` /
  `.git`, JSON with comments, relative `extends`, `paths` by longest prefix, `baseUrl`). An alias
  still resolves only to a scanned file (D2). A specifier that matches a `paths` pattern pointing
  outside `node_modules`, or starts with `@/`, `~/` or `#` (never npm package names), but reaches
  no scanned file is reported as `unresolved_import` in a file a parser claimed (assets such as
  `.css` excepted) and its names are unknown local code, not a package. Not read: an `extends`
  naming a package, configs generated at build time (Nuxt's `.nuxt/tsconfig.json`), Node
  `imports` maps. Workspace packages and CommonJS `module.exports` are not resolved. A handler that cannot be found is `unresolved_handler`; an
  unresolvable helper call is silent, as in Python. Not followed: methods on objects other than
  `this` and a variable constructed from a scanned class, functions passed by reference, and
  third-party code. Reads of `process.env` count as credential access only for secret-looking names
  (`KEY|TOKEN|SECRET|PASSW|AUTH|DSN|DATABASE_URL...`), a caller-chosen name, or the whole
  environment, so a secret in a variable with a plain name is missed. `fs.open` with flags that
  are not a string literal is treated as a read. A custom path or URL validator (the filesystem
  server's `validatePath`) is not recognized, so those tools are flagged until listed under
  `trusted_boundaries`. The low-level `setRequestHandler` form, task tools and runtime-computed
  tool names are reported as unresolved, not analyzed. Without the `ts` extra, TS/JS files are
  counted and reported as `typescript_not_analyzed`.
- **MCP servers across files (D17, 1.4).** Tools are grouped by the server object they are
  registered on, traced back to `new McpServer(...)` / `FastMCP(...)` through variables, imports,
  factory functions, `this.server` and the parameters of registration functions (up to about five
  hops). Not traced: servers stored on other objects (`app.server`), passed through containers or
  callbacks, or registered by a method on another receiver; such tools stay in their file's graph
  and are reported as `server_not_traced`, as is a registration function called with more than one
  server. Python `.tool` decorators on an untraced receiver are taken as FastMCP tools only when
  the name is assigned a `FastMCP(...)` somewhere in the file or is a parameter annotated
  `FastMCP`. Agent graphs are one per LangGraph builder, else one per file (Phase 6a, D33);
  agents imported from other files are pulled in (Phase 6c, D35).
- **Guards (D18).** `.validate()`, a regex check with a rejection, and an `in` check on part of a
  LangGraph state still clear the node as a whole. A host allowlist on a URL is treated as
  checking the URL for every later use, not only for requests.
- Heuristic (LOW-confidence) classification can both under- and over-classify: a tool named
  `helper_util` with no keyword match defaults to `READ_ONLY_QUERY`/`TRUSTED_INTERNAL` even if its
  actual implementation is dangerous — this is the main false-negative source and is why AST
  analysis of LangGraph node bodies is prioritized over name-matching wherever source is available.
- MCP annotation hints are self-reported by the server and, per spec, must be treated as unverified
  claims — a malicious or careless server can under-declare `destructiveHint`/`openWorldHint`.
- MCP tools are analyzed at HIGH confidence when the **server source** is available (a FastMCP
  `@mcp.tool` server — the tool bodies are AST-scanned like LangGraph nodes). For a **manifest-only**
  deployment where the implementation isn't visible, classification is capped at MEDIUM/LOW by
  construction, since there's no AST to inspect.
- Cross-framework delegation (a LangGraph node handing off to a CrewAI/AutoGen/ADK agent) is not
  traced and will appear as an `AGENT_DELEGATION` sink with no further visibility into the
  receiving side.
- **Rule 3 (cyclic delegation) drops two-node LangGraph tool loops (D38; can under-flag).** A
  ReAct agent is an `agent -> tools -> agent` loop between two LangGraph nodes, one of which runs
  the tools (`ToolNode` or a hand-written executor); flagging those fired on nearly every LangGraph
  app (the real-corpus benchmark produced 24 such findings on LangGraph, mostly `agent <-> action`
  loops). A strongly connected component is therefore dropped when it has exactly two members,
  both LangGraph nodes (Python or JS), at least one delegates to a TOOL, and either the other has
  no tools or the two share a tool. Two LangGraph nodes with different tools (a researcher and a
  coder handing off with `Command(goto=...)`) are peers, and their loop is reported. Two more filters apply:
  trust-boundary/HITL nodes are left out (an approval loop is not delegation abuse), and a cycle is
  only reported if a dangerous sink is reachable from it (no reachable privilege -> nothing to
  bypass to). Agents with tools otherwise take part: up to 1.6.0 every agent that delegated to a
  TOOL was left out, which hid handoff loops between agents with tools (OpenAI Agents handoffs,
  CrewAI coworkers, AutoGen teams; 6 in the pinned corpus, all OpenAI Agents customer-service
  setups) and LangGraph supervisors whose workers have tools. Delegation through a tool (OpenAI
  Agents `as_tool`, ADK `AgentTool`, a Pydantic AI tool running another agent) is
  `agent -> TOOL -> agent` and is not followed: the rule reads agent-to-agent edges only.
  Handoff edges are not ReAct edges (D41, 1.8): the filter drops a pair only when no edge between
  the two is a handoff (the D40 swarm handoffs), so every swarm loop that reaches a sink is
  reported, including one agent with tools and one with only a handoff back, and two agents
  sharing a tool. Agents that can delegate around in loops are reported once per strongly
  connected component, with one shortest example cycle and every member listed (linear time; up
  to 1.2 every elementary cycle was enumerated, a fully connected 12-agent graph did not finish in
  100s, and only the first 50 cycles were kept without saying so). The trades: a LangGraph
  supervisor with no tools and a single tool-using worker has the same two-node shape and is
  missed; a ReAct
  loop with a third step (agent -> tools -> reflect -> agent) is reported; and a cycle with no
  *statically* reachable sink is missed. This is the one place the tool deliberately favors fewer
  false positives over the usual false-negative-aversion, because cycles are inherently
  ambiguous.
- **Rule 4 (guardrail-only) is detected structurally, not by reading prompts.** The tool does not
  model prompt text, so it cannot literally see "the prompt says don't do X." It detects the pattern
  as: an unmitigated path whose only intermediate control is a node that *looks like* a guard (a
  guard/filter/moderation/policy/check name, or a sanitizer-only body) but is not a real §3 boundary.
  This catches the common "moderation node that just asks the LLM if the content is safe" case, but
  will not flag a bypassable control that carries no such structural signal.
- **OpenAI Agents SDK tool guardrails are trusted as declared, not verified.** A tool with a
  declared tool guardrail (`tool_input_guardrails` / `tool_output_guardrails`, JS
  `inputGuardrails` / `outputGuardrails` on `tool()`) is treated as a trust boundary, since it is a deliberate code-level reject control — the same
  trust we extend to a detected `re.fullmatch`+`raise` validator or a config override. We do not
  analyze the guardrail's implementation, so a weak or LLM-based guardrail could clear a path it
  does not actually protect (a false negative). A future strict mode could downgrade rather than
  clear. (Surfaced by the real-corpus benchmark on `examples/basic/tool_guardrails.py`.) Agent-level
  guardrails used to count too; since 1.4 they do not (D26), because the SDK never runs them on a
  tool result (`agent.ts`, `run.ts` in @openai/agents-core 0.23.1).
- **Hardcoded-exec sink suppression is CODE_EXEC-only (a deliberate FN/FP tradeoff).** A TOOL whose
  only dangerous capability is a hardcoded/sanitized `subprocess`/`os.system`/`eval` call (the
  command is not reached by the tool's own parameters) is not treated as an exploitable path sink —
  fixing the over-flag on tools like `subprocess.run("uptime")`. This is applied *only* to CODE_EXEC,
  where the dangerous argument is the call's own argument; for FILE_WRITE / NETWORK_EGRESS /
  CREDENTIAL_ACCESS the injection surface differs from the capability call's args (a fixed
  `open(path, "w")` still writes untrusted `.write()` content), so those are never suppressed.
  Residual false-negative risk: a CODE_EXEC command assembled through a dataflow the intra-tool taint
  does not track (e.g. list mutation, `parts.append(param)`) could be wrongly treated as hardcoded.
- **Taint is graph-reachability, not full argument-level dataflow.** A path source→sink is flagged
  when the graph connects them; the analyzer does not (yet) track whether the specific untrusted
  *value* flows into the sink's dangerous *argument*. Two false-positive-safe precision refinements
  are applied: (a) a source==sink node is only flagged if it performs a *distinct* dangerous action
  (code exec / file write / credential access) beyond the operation that makes it a source — killing
  the fetch-tool "network egress against itself" noise; (b) findings are aggregated per sink (one
  finding per dangerous sink, all reaching sources listed) instead of per source×sink pair. Full
  inter-node dataflow through LangGraph's shared `state` is deferred deliberately: a partial
  implementation would risk *false negatives* (hiding real paths), the unacceptable failure mode.
- **MCP co-reachability is an assumption (can over-flag).** Because an MCP manifest has no edges,
  the analyzer synthesizes one implicit client node connected to every tool (Phase 3 decision A),
  modeling that all of a server's tools are exposed to one agent session. If in reality a deployment
  only exposes a subset of tools to a given agent, this can report a source→sink path that isn't
  actually reachable — a false positive. This is the conservative direction (a security tool should
  err toward flagging), and it is surfaced as an assumption in the report.
- **Per-node confidence is a single value even for multi-capability nodes (v1 simplification).** A
  node classified with a HIGH-confidence capability (e.g. `subprocess.run` → CODE_EXEC) and, on the
  same node, a keyword-only LOW-confidence capability is reported at the node's best tier (HIGH). A
  path that uses the weaker capability as its sink is therefore scored slightly more confidently than
  ideal. A per-capability confidence model would remove this but deviates from the §6 design; it is
  logged as possible future refinement.
- **Test code is skipped in directory scans by default** (`tests/` dirs, `test_*.py`, `*_test.py`,
  `conftest.py`; `--include-tests` / `include_tests: true` to scan it). Test-ness and the vendor-dir
  skip list (`venv`, `build`, ...) are judged on the path *relative to the scan root*, so the root's own
  ancestors can never cause files to be dropped (an earlier version scanned zero files for any
  checkout under a directory named `env/`, `build/`, ...). Skipped counts are reported in notes.
- **Unresolved constructs and empty scans do not change the exit code by default.** They are listed
  in the console report ("NOT analyzed", with file:line), present in JSON, and a scan that found no
  scannable files says so and warns on stderr — but exit `0` then means only "no finding at or above
  the threshold". `--strict` (or `strict: true`) makes the gate also fail (exit 1, reasons on
  stderr) when nothing was scanned or constructs were unresolved. (The `truncated` flag is kept in
  JSON for compatibility; since 1.3 taint analysis never truncates, so it stays false.)
- **Keyword vetoes.** A name/description keyword is discarded when used in a known different sense
  (`git checkout` is a branch operation, not the purchase sense of "checkout"; table `_KEYWORD_VETOES`).
- **Interprocedural analysis (implemented, cross-file since 1.3).** The LangGraph parser scans a node/tool
  function together with the local helper functions it calls, via bounded, cycle-guarded call-graph
  expansion (see `_scan_body`). A dangerous operation factored into a helper (e.g. a node calling
  `_do_write(...)` where `_do_write` calls `open(..., "w")`) is attributed to the node. Taint follows
  the tool's input into those helpers too: the helper parameter that receives a tainted argument
  (positional, keyword, `*args`/`**kwargs`) is tainted, to fixpoint, so `run(cmd)` calling
  `_exec(cmd)` which runs a shell is a command injection (up to 1.2 helpers were not
  taint-analyzed, so this looked like a hardcoded command and was dropped). Following more than 100
  helpers from one function stops and is reported as an `analysis_limit` unresolved construct;
  an allowlist guard in such a function no longer makes it a boundary (D18).
  Calls resolve through `self.`/`cls.` to the enclosing class's methods (static methods without the
  instance argument), and through imports to the scan's other files (below). Remaining gap: calls on
  other receivers (`obj.foo()`, type unknown) and into third-party code are not followed, so danger
  reached only through those is still under-reported. The tool-wiring idioms (`ToolNode`,
  `create_react_agent`, `create_agent`, `bind_tools`) are handled.
- **Cross-file symbol resolution (1.3).** Imports resolve against the scan's own Python files
  (`extraction/project.py`): a directory scan indexes its whole tree; a single-file scan indexes the
  file's own directory tree and never reads above it (decision D2). Supported: `from x import y [as
  z]`, relative imports, `import x.y as m` then `m.f`, `from pkg import submodule`, and re-exports
  through `__init__` (up to 5 hops, cycle-guarded). A tool or helper defined in another file is
  analyzed with that file's own helpers, and its finding points at the defining file. Files are
  parsed lazily and at most once per scan. Rules chosen so the analyzer never guesses: the importing
  file's own directory wins (how a script's sibling modules import); otherwise a module path must
  match exactly one project file, preferring an exact path from the scan root, then a top-level
  importable package (its parent directory is not itself a package), then a `src/` layout. Anything
  still tied is `ambiguous_import`; a name the target module does not define at all (not even as a
  class or variable, and not via a star import) is `unresolved_import`. Both are reported only when
  they hide a tool or node definition; an unresolvable helper call stays silent, as it always has,
  and third-party imports are silent. Analysis is one graph per file, except MCP tools, which are
  grouped by server (D17), and LangGraph builders, one graph each (D33); agent graphs spread across
  files are roadmap Phase 6b/6c.

## 8. Output formats

- Console: table of findings — rule, severity, confidence, source node, sink node, path, boundary
  (if any).
- JSON: full IR (nodes, edges, findings) for programmatic use.
- SARIF: real, spec-compliant output (not stubbed) so results can plug into GitHub code scanning /
  CI. Severity maps to SARIF `level` + a numeric `security-severity` property; confidence maps to
  `properties.precision` (CodeQL convention). See §6.
- CLI exit code: non-zero when a finding at or above the configured severity threshold (default
  HIGH) is present, so `scan` works directly as a CI gate. See §6.

## 9. Validation strategy

`fixtures/vulnerable/` recreates the *pattern* (not verbatim code) of one or more scenarios per rule
and per supported framework, inspired by pajaMAS/InjecAgent/AgentDojo scenario descriptions. `fixtures/safe/` provides the same
shapes but with a real human-approval or deterministic-validator boundary in place, to check for
false positives. `tests/` (1353 tests) asserts the tool flags every vulnerable fixture's known rule and does
**not** flag any safe fixture; a guard test fails if a fixture file is added without being
referenced. A golden snapshot (`tests/golden/fixtures.json`, `tests/test_golden.py`) pins every
fixture's full output, so any change to what is reported must be deliberate (regenerate with
`UPDATE_GOLDEN=1 pytest tests/test_golden.py` and review the diff). CI runs on Linux, macOS and Windows
and runs the GitHub Action itself against fixtures. Beyond the fixtures, `benchmark/` holds two objective harnesses on code and labels the
author did not write: a real-repo robustness/precision run and an InjecAgent labelled-recall run
(see `benchmark/README.md`).

## 10. Future work (not implemented)

Shipped since the original v1 plan (no longer future work): CrewAI, OpenAI Agents SDK, Pydantic AI,
AutoGen AgentChat, Google ADK, FastMCP source and (1.4, optional extra) TypeScript/JavaScript MCP server, LangGraph.js / LangChain JS and Vercel AI SDK extraction; interprocedural analysis, including `self.` methods and (1.3) imports across the
scan's files; `Command`/`Send` handoffs and
`interrupt_before/after`; the `tool-injection` rule; the `EXTERNAL_ACTION` capability; GitHub Action,
pre-commit hook and PyPI publish workflow.

Still open:

- AG2 (the AutoGen fork's new 1.x `ag2` API, decision D12); cross-framework delegation tracing.
- Hand-rolled agent loops in TypeScript (Python ones are read since 5b, the SDKs' tool runners since 5a), loops dispatching in another module, swarm's `Agent(functions=[...])`; LangGraph.js swarm / supervisor packages; MCP servers using the `fastmcp` npm package (`addTool`).
- Calls on receivers other than `self`/`cls` (`obj.foo()`, needs type inference).
- MCP resources and prompts as untrusted sources.
- Full argument-level inter-node dataflow (deliberately deferred; see §5a and §7).
- CrewAI Task/context data-flow chaining.
- SARIF `codeFlows` for the full source→sink chain.
- Decided: the synthesized MCP client hub stays a user-input source (the client LLM is the deputy by
  definition). Making it a non-source cut real-corpus MCP noise only slightly (4 -> 3 findings) but
  stopped a FastMCP server's directly-injectable tool from producing `confused-deputy` (2 tests). The
  noise is handled at the gate instead, via `--min-confidence`, without changing scoring.
- Cross-file graph merging (one graph split across files; an MCP manifest matched to the server
  source that implements it). Imports between files are resolved since 1.3; graphs are not merged.
- Runtime enforcement (a complement to, not a replacement for, PFI/MiniScope-style runtime gating —
  static analysis catches the shape of the problem before deploy; runtime systems catch what static
  analysis can't see, like actual argument values at call time).
- IDE/editor integration beyond SARIF-consuming CI.
