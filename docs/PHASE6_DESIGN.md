# Phase 6 design: agent applications that span files and graphs

Status: **approved 2026-12-17** with the recommendations: D32-D36 as written, in the order
6a, 6b, 6c; a node body calling a subgraph is a delegation (D34); D37 deferred; Phase 6 ships as
1.6.0 after 1.5.0; the five app repos are added to the pinned benchmark (in 6a).

The roadmap asked for two things: measure how often real repos split one graph across files or
connect an agent to an in-repo MCP server, then write a design. The measurement changed the
question. The biggest problem it found is not graphs split across files. It is that a reference the
scanner cannot follow becomes an **empty node with no gap reported**, in one file as well as across
files. That breaks the project's first rule (every gap is surfaced). So this design fixes that
first and adds cross-file resolution second.

## 1. What was measured

**Samples.**
- **Corpus:** the 22 pinned benchmark repos at their pins. It is mostly frameworks and SDKs with
  example folders.
- **Apps:** because the corpus has few real applications, five multi-file agent apps, measured at
  these commits and not yet added to the benchmark:
  - `langchain-ai/open_deep_research@1b7d2e8`
  - `langchain-ai/executive-ai-assistant@758db71`
  - `openai/openai-cs-agents-demo@bd7bfca`
  - `assafelovic/gpt-researcher@149aadd`
  - `langchain-ai/social-media-agent@c04b0f0`

**Method.**
- The scans ran with default settings (test code skipped).
- Three measurement scripts:
  - edges whose endpoint the file never declares;
  - LangGraph `add_node` / `addNode` actions, sorted by kind;
  - agent references (handoffs, sub-agents, `AgentTool`, `as_tool`, teams, `Crew(agents=)`), sorted
    by where the referenced agent is defined.
- Every pattern below was then confirmed with a small sample project run through the scanner. "Silent"
  means no finding and no unresolved entry.

### 1.1 Silent empty nodes (a defect in 1.4, not a missing feature)

When an edge or a LangGraph node names something the parser cannot resolve, `graph/builder.py`
creates a placeholder node with no capabilities. No gap is reported. Any path through it is lost.

| Shape | Language | Seen in | Result today |
|---|---|---|---|
| Handoff to an agent imported from another file | Python (OpenAI Agents) | test sample project | CRITICAL `fetch -> triage -> worker -> run_shell` in one file; split over two files: **silent** |
| Agent class the parser doesn't know (`SandboxAgent`) | Python | openai-agents-python: 3 | **silent**; its shell tool is never analyzed |
| Compiled subgraph as a node, defined in the same file | Python | langgraph bench: 2; open_deep_research: 1 (`research_supervisor`) | **silent** |
| Compiled subgraph as a node, imported from another file | Python, TS | social-media-agent: 6 (`verifyLinksGraph`, ...) | **silent** (TS sample confirmed) |
| `tool_node = ToolNode([...])`, then `add_node("action", tool_node)` | Python | langgraph: 6 (cli examples, `chat_agent_executor`) | **silent**: the tools are never analyzed, not even their own tool-injection |
| `partial(fn, ...)` / `RunnableCallable(fn)` as the action | Python | langgraph: 24 | **silent** (sample: shell exec reached from a fetch, no finding) |
| Method on an object from a dict, `agents["research"].run` | Python | gpt-researcher: **the whole 8-node graph** | **silent**: 0 findings, 0 gaps for the app |

The 1.4 docs list compiled subgraphs and calls on receivers other than `self` as open items. But
users can't see either one in a scan's output. Those are exactly the false negatives the project
promises not to hide.

### 1.2 Several graphs in one file share START and END

Every LangGraph builder in a file uses the same `__start__` / `__end__` ids. Weakly connected
components therefore join unrelated graphs. The lethal-trifecta rule works per component, so it
can take one leg from each graph.
- **Sample project, one file:** graph A reads a secret; graph B fetches a page and posts to a
  webhook. Result: `lethal-trifecta HIGH`, a **false positive**. Split into two files, it is gone.
- **Frequency:** files constructing two or more `StateGraph` builders: up to 87 in 9 repos
  (langgraphjs 45, social-media-agent 16, langgraph 11, open-canvas 5, ...). This is a regex count,
  so it is an upper bound.
- **Paths:** confused-deputy is not affected. START has no incoming edges and END no outgoing
  ones, so no path crosses between graphs through them.

### 1.3 Agents wired across files

| Framework | Cross-file references | Today |
|---|---|---|
| Google ADK | 19 in 6 projects (adk-samples) | 17 reported as `cross_file_agent`. The other 2 are behind dynamic wiring: one sits in a tool list passed through `compact_tool_declarations(tools)` (a `dynamic_tool_list` gap); one is in a toolset registry dict that is never passed to an agent as a literal |
| OpenAI Agents (Python) | 2 (`financials_agent.as_tool`, inside `.clone(tools=...)`) | not recognized (`clone`) |
| OpenAI Agents (Python), handoffs | 0 in samples | **silent** (§1.1) |
| CrewAI, AutoGen, Pydantic AI, LangGraph (Python) | 0 | — |
| Every TypeScript framework | — | **already resolved**: the TS parsers follow an imported agent and pull its tools into the importing file's graph (sample confirmed) |

### 1.4 An agent connected to an MCP server in the same repo

- **stdio with a literal path or module:** 4 clients.
  - adk-samples `-m app.mcp_server`;
  - autogen `mcp_example_server.py`;
  - openai-agents-python `misc/reference_policy_mcp_server.py`;
  - vercel/ai `server.mjs`.
- **A `localhost:<port>` URL with a server listening on that port in the same folder:** about 17,
  all in vercel/ai `examples/mcp`.
- **Gaps today:** every one is already visible, as `external_toolset` or `dynamic_tool_list`.
- **Server findings today:** the server's tools are already analyzed against the generic MCP client
  hub, which is a user-input source (DESIGN.md §10). So the server's sinks are already reachable in
  the server's own graph.
- **What linking would add:** lethal-trifecta legs split between the agent and the server, and a
  path that names the agent's real source instead of the hub.

### 1.5 Not graph wiring at all

openai-agents-python `financial_research_agent` and `research_bot` chain agents in plain Python
(`Runner.run(a)`, then its output into `Runner.run(b)`). This isn't modelled even within one file,
and it is out of scope here.

## 2. Conclusion from the measurement

A **whole-repo application graph** (merge every file, then connect them) is not justified. Every
measured cross-file case is a *reference* (an import, or a subgraph variable) from one file to a
*definition* in another. The Python tool resolver (1.3) and the TypeScript agent parsers (4c)
already handle references like that: they **pull** the referenced definition into the referencing
file's graph.

Merging whole files would also join the many independent examples that live side by side in one
repo. The no-guessing rule only allows joins backed by a resolved reference. So the design
**extends pull-in** and does not add a merge stage.

## 3. Proposed decisions

**D32. No silent placeholder nodes (both languages).**
- **Edge endpoints:** an edge endpoint that no extraction declares is reported as
  `undeclared_node`, in the file the edge came from.
- **Node actions:** a LangGraph node whose action cannot be resolved to a body is reported as
  `unresolved_node_action`, in Python as well. TypeScript already uses that kind for some shapes.
- **Effect:** findings do not change, and gaps go up. gpt-researcher goes from "clean" to 8 gaps.
- **Parity fixes in the same step:**
  - Python recognizes `SandboxAgent`, as the JS parser has since 4c;
  - `tool_node = ToolNode([...])` given as a variable is followed;
  - `partial(fn, ...)` and `RunnableCallable(fn, ...)` resolve to `fn`.

**D33. One graph per LangGraph builder.**
- **Key:** each `StateGraph(...)` builder becomes its own analysis unit. Its key is the file and
  line where the builder is created, the same mechanism as D17's server key.
- **Other nodes:** anything not added to a builder stays in the file's unit.
- **Effect:** the cross-graph lethal-trifecta false positive (§1.2) goes away, and two builders
  reusing a node name stop merging into one node. Phase 0 logged that problem for this phase.
- **What doesn't change:** subgraphs (D34) are the only way builders join.

**D34. Subgraphs are inlined (both languages).**
- **Scope:** `add_node(name, X)`, where `X` is a compiled graph from this file
  (`b.compile()`, or a variable holding one) or imported from a scanned file.
- **How it's wired:** the subgraph's nodes join the parent graph under namespaced ids
  `name/inner`, following LangGraph's own `parent:child` namespacing. Edges into `name` go to the
  subgraph's entry nodes, and its exit nodes connect to `name`'s successors.
- **What disappears:** the container node `name`, so no artificial `name -> entry -> exit -> name`
  cycle appears for cyclic-delegation to report.
- **Limits:** recursion follows the existing hop limit and a guard against loops. A subgraph that
  can't be resolved is reported (D32).
- **Open sub-question:**
  - **The case:** a node *body* calls a compiled graph (`researcher_subgraph.ainvoke(...)`
    inside `supervisor_tools` in open_deep_research).
  - **Proposal:** the calling node delegates to the subgraph, like an agent calling a tool:
    DELEGATION edges to its entry nodes and a DATA_FLOW edge back.
  - **Alternative:** report it as a gap only.

**D35. Python follows imported agents (parity with TypeScript).**
- **Scope:** a reference to an agent defined in another project file, in any of these positions:
  - handoffs;
  - `sub_agents`;
  - `AgentTool(agent)`;
  - `agent.as_tool(...)`;
  - team participants;
  - `Crew(agents=...)`.
- **What's pulled in:** the agent, its tools, and that agent's own references, recursively within
  the 1.3 hop limit (guarded against loops).
- **Mechanism:** it uses the defining file's own extraction. The project index keeps one
  extraction per file, and each parser reports which variable produced which agent node. So no
  framework parser gets a second resolver.
- **Gaps:** ADK's `cross_file_agent` goes away where resolution succeeds. A failed resolution is
  reported with the existing `unresolved_import` / `ambiguous_import`.
- **Reach:** unchanged from D2. A single-file scan still sees only its own directory tree.

**D36. Node ids stay names; collisions get a file suffix.**
- **Collisions:** a pulled-in node whose id collides with a different node (a different file or
  line) becomes `name@relative/path.py`. That is the D21 convention, `@line`, with a file instead
  of a line.
- **No JSON or SARIF schema change:** `Node.id` and finding paths keep their current form for every
  finding that does not involve a pulled-in or inlined node.
- **D9 instead?** D9 (a separate `qualified_id` field) is not needed for this phase. I recommend
  closing it as "superseded by D36" unless you want the field anyway.

**D37 (recommend: defer). Agent to in-repo MCP server.**
- **Proposal:** link only stdio clients whose arguments name a scanned file or module by a literal,
  never by guessing a port.
- **Why defer:** this happens 4 times in 27 repos. Every case is already a visible gap. And the
  server's sinks are already reported through the client hub. What's lost is the trifecta legs
  split between agent and server.
- **If deferred:** keep it in future work, together with "an MCP manifest matched to its server
  source".

## 4. Order of work (each step stops for review)

| Step | Decisions | Why this order |
|---|---|---|
| 6a | D32, D33 | Closes the silent false negatives and fixes a false positive, with no new resolution logic. It is the smallest change with the largest payoff, and it creates the gaps 6b/6c then resolve. |
| 6b | D34, D36 | Subgraphs: both languages, single file and imported. Introduces the collision naming. |
| 6c | D35 | Python imported agents, all six frameworks, on the 6a/6b machinery. |

Gates are the standard ones from ROADMAP.md, plus:
- a corpus before/after with every new finding and gap triaged;
- the app sample above, re-measured at each step;
- a regression sample project for every row of §1.1 and for §1.2.

## 5. Risks and what would change the plan

- **More findings, by design:**
  - **Where:** pulled-in agents and inlined subgraphs add paths, and two entry files importing the
    same agent each report the path.
  - **Duplicates:** identical findings are already removed (`pipeline._unique`). Others are real
    and distinct paths.
  - **Check:** the corpus diff is triaged before each step is called done.
- **Gap volume:** D32 surfaces gaps that were hidden. The corpus will show more `Unresolved`
  entries. That is the point, but the count could be large (langgraph alone has about 45 such
  actions). If the volume hides signal, the fallback is to group these gaps per file in the console
  only. JSON and SARIF stay complete.
- **Performance:**
  - **The cost:** pull-in parses more files per graph.
  - **The bound:** extractions are cached per file, and recursion is bounded by the existing hop
    limit.
  - **The gate:** 1.5x of Phase 5's scan time.
- **Interactions:**
  - **D3:** pulled-in raw-loop nodes keep `wiring_inferred`, so the cap still applies.
  - **D17:** server units are unchanged.
  - **D19:** approval when several agents share a tool applies after pull-in, so a tool shared
    with an agent from another file needs every agent to approve it.
- **Would change the plan:** if 6a's gaps show that the method-on-dict shape (gpt-researcher) is
  common, resolving `obj.method` through a constructed object becomes its own decision.
  - **Already handled:** a method on a local instance (`w.go` with `w = Worker()`) already
    resolves.
  - **The hard part:** a dict of instances needs value tracking that the scanner doesn't do.

## 6. Questions for sign-off

1. D32-D36 as written, in the 6a/6b/6c order?
2. D34 sub-question: is a node body that calls `subgraph.invoke(...)` a delegation (proposed) or a
   gap only?
3. D37: defer (recommended), or link literal stdio clients in a step 6d?
4. Versions: D6 made Phase 6 design-only. Should implementing it ship as 1.6.0, with 1.5.0 cut
   for Phase 5 first?
5. Add the five app repos to the pinned benchmark? Recommended: they are the only evidence of
   application shapes, which the framework corpus lacks.
