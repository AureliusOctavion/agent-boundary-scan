"""Normalized intermediate representation shared across stages.

Pydantic models for the framework-agnostic node/edge IR that the extraction stage emits and
every later stage consumes. The design keeps two groups of fields deliberately separate:

- **Identity + raw evidence** (populated in Phase 2 by extraction): what the node is, where it
  came from, and the raw signals a classifier can reason over (MCP annotation hints, input/output
  schema, the list of calls a LangGraph node function makes).
- **Classification result** (populated in Phase 3): capability / source_category / confidence.

Extraction never assigns a capability. It records evidence; classification interprets it. This
keeps the extraction/classification seam clean and testable in isolation (DESIGN.md §2, §4).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

# LangGraph control sentinels. START/END are imported constants whose runtime values are these
# strings; we reference them by these ids in edges without creating Node objects for them.
START_ID = "__start__"
END_ID = "__end__"


class NodeKind(StrEnum):
    AGENT = "AGENT"
    TOOL = "TOOL"


class Language(StrEnum):
    """Source language of a node's body: selects the call tables, boundary checks and fix advice."""

    PYTHON = "python"  # also the default for body-less nodes (MCP manifests, synthetic nodes)
    JAVASCRIPT = "javascript"  # TypeScript and JavaScript


class Capability(StrEnum):
    CODE_EXEC = "CODE_EXEC"
    FILE_WRITE = "FILE_WRITE"
    FILE_READ = "FILE_READ"
    NETWORK_EGRESS = "NETWORK_EGRESS"
    CREDENTIAL_ACCESS = "CREDENTIAL_ACCESS"
    AGENT_DELEGATION = "AGENT_DELEGATION"
    # A state-changing action on an external system with real-world effect: financial transactions,
    # physical/IoT control, publishing, cloud-storage mutation. Distinct from NETWORK_EGRESS (which
    # is exfiltration-relevant outbound data). Added after the InjecAgent labelled benchmark showed
    # the shell/file/network taxonomy missed the majority of real agent-tool sinks.
    EXTERNAL_ACTION = "EXTERNAL_ACTION"
    READ_ONLY_QUERY = "READ_ONLY_QUERY"


# The one ranking of how dangerous each capability is when reached by untrusted data, worst first.
# Every place that picks "the worst capability" (capability ordering on nodes, the tool-injection
# CWE, remediation advice, tie-breaks between equally severe capabilities) uses this, so a finding's
# CWE, severity and fix advice always describe the same capability. It agrees with the severity
# tiers in rules/scoring.py (CRITICAL capabilities first; a test enforces this).
CAPABILITY_DANGER_ORDER: tuple[Capability, ...] = (
    Capability.CODE_EXEC,
    Capability.CREDENTIAL_ACCESS,
    Capability.NETWORK_EGRESS,
    Capability.EXTERNAL_ACTION,
    Capability.FILE_WRITE,
    Capability.AGENT_DELEGATION,
    Capability.FILE_READ,
    Capability.READ_ONLY_QUERY,
)


def danger_rank(cap: Capability) -> int:
    """0 for the most dangerous capability; sort ascending for worst-first."""
    return CAPABILITY_DANGER_ORDER.index(cap)


class SourceCategory(StrEnum):
    UNTRUSTED_EXTERNAL = "UNTRUSTED_EXTERNAL"
    USER_INPUT = "USER_INPUT"
    TRUSTED_INTERNAL = "TRUSTED_INTERNAL"


class Confidence(StrEnum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class EdgeKind(StrEnum):
    CALL = "CALL"
    DATA_FLOW = "DATA_FLOW"
    DELEGATION = "DELEGATION"


class Severity(StrEnum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class Provenance(BaseModel):
    """Where a node/edge was extracted from, for traceable reporting (SARIF needs a location)."""

    origin: str  # "mcp" | "langgraph" | "openai_agents" | "crewai" | "synthetic"
    file: str | None = None
    line: int | None = None


class CallEvidence(BaseModel):
    """A single statically-detected call inside a LangGraph node/tool function body.

    Raw evidence only: `qualified_name` is the best-effort dotted name of the call target (e.g.
    "subprocess.run", "requests.post", "open"). `detail` carries extra literal context the
    classifier needs but that isn't in the name — currently the resolved mode of an open() call
    (e.g. "mode=w"). Mapping names to capabilities is Phase 3's job, not extraction's.
    """

    qualified_name: str
    line: int | None = None
    detail: str | None = None
    # True if this call's arguments include a value derived (unsanitized) from a function
    # parameter — i.e. the tool's own input flows into this call. Drives intra-tool taint (the
    # tool-injection rule); only meaningful for calls in a tool's own body (extraction.common).
    tainted: bool = False


class Node(BaseModel):
    id: str
    kind: NodeKind
    name: str
    # The name only says where the node is (D21: an AI SDK `generateText` call named after the
    # function around it, e.g. a route's `POST`), not what it does: classification ignores it.
    name_is_locator: bool = False
    description: str | None = None
    provenance: Provenance
    language: Language = Language.PYTHON
    # MCP tools from source (D17): where the server object the tool is registered on is created,
    # "<file>:<line>". Tools with the same key are analyzed as one graph. None when not traced.
    server: str | None = None
    # LangGraph nodes (D33): where the builder (`StateGraph(...)`) the node was added to is created,
    # "<file>:<line>". Nodes and edges with the same key are analyzed as one graph, so two graphs
    # built in one file stay apart. None for every other node (the file's own graph).
    graph: str | None = None
    # D34: the builder key (as `graph`) of the compiled graph this node's action is; the pipeline
    # inlines that graph in place of this node.
    subgraph: str | None = None
    # D34: builder keys of compiled graphs this node's body runs (`g.invoke(...)` and friends):
    # the node delegates to them, as an agent to a tool.
    invokes_subgraphs: list[str] = Field(default_factory=list)

    # --- raw extraction evidence (Phase 2) ---
    mcp_annotations: dict[str, bool] = Field(default_factory=dict)
    input_schema: dict[str, Any] | None = None
    output_schema: dict[str, Any] | None = None
    detected_calls: list[CallEvidence] = Field(default_factory=list)
    # Boundary signals (from a scanned body; manifest tools have none). `has_rejection` = a
    # raise/assert/throw in the body (a "stop on invalid" path); `has_allowlist_check` = an
    # allowlist guard on the input (D15, D16: `if x not in ALLOWED: raise`);
    # `is_interrupt_point` = named in compile(interrupt_before/after=[...]), i.e. a
    # human-in-the-loop pause. Consumed by trust-boundary detection (DESIGN.md §3).
    has_rejection: bool = False
    has_allowlist_check: bool = False
    is_interrupt_point: bool = False
    # An OpenAI Agents SDK guardrail is attached to this node (input/output/tool guardrail) — a
    # declared, code-level reject control. Consumed by trust-boundary detection (DESIGN.md §3).
    has_sdk_guardrail: bool = False
    # Every dispatch of this tool in a hand-rolled loop is behind an `input()` confirmation that
    # skips or aborts it on refusal (D30): a human-in-the-loop boundary (DESIGN.md §3).
    confirmed_by_input: bool = False
    # The node's wiring was inferred (a hand-rolled loop, D30), not declared by a framework or SDK:
    # every finding all of whose open routes pass such a node is capped at MEDIUM confidence (D3).
    wiring_inferred: bool = False

    # --- classification result (Phase 3; left unset by extraction) ---
    # `capabilities` is a set (a single function can do several dangerous things, e.g. read a secret
    # AND post it — the lethal-trifecta rule needs all of them). Empty means "not yet classified";
    # after classification every node has at least READ_ONLY_QUERY. `confidence` is one value per
    # node = the best evidence tier that classified it (DESIGN.md §6). `classification_evidence`
    # holds short human-readable reasons ("call:subprocess.run -> CODE_EXEC") for explainability.
    capabilities: list[Capability] = Field(default_factory=list)
    source_category: SourceCategory | None = None
    confidence: Confidence | None = None
    # Per-signal confidence: the evidence tier behind each capability, and behind the source
    # category. A finding's confidence comes from these (the capability that sets its severity, the
    # signal that makes a node a source), never from `confidence`, which is the node's best signal.
    capability_confidence: dict[Capability, Confidence] = Field(default_factory=dict)
    source_confidence: Confidence | None = None
    classification_evidence: list[str] = Field(default_factory=list)
    # Dangerous capabilities whose granting call is reached (unsanitized) by this node's own input
    # parameter — i.e. the tool is directly injectable. Set by classification for TOOL nodes.
    injectable: list[Capability] = Field(default_factory=list)


class Edge(BaseModel):
    source: str  # node id
    target: str  # node id
    kind: EdgeKind
    graph: str | None = None  # the LangGraph builder the edge belongs to (D33), as on Node
    # D41: a handoff between agents (langgraph-swarm `create_handoff_tool`), not a tool loop, so
    # the D38 ReAct filter never drops a cycle through it.
    handoff: bool = False


class Unresolved(BaseModel):
    """Something the parser saw but could not statically resolve.

    Surfaced in output so a dynamic construct reads as "not analyzed" rather than "analyzed and
    clean" — the difference between a visible gap and a silent false negative (DESIGN.md §7).
    """

    kind: str  # e.g. "dynamic_node_name", "dynamic_edge", "duplicate_tool_name"
    detail: str
    file: str | None = None
    line: int | None = None


class AgentRef(BaseModel):
    """D35: a reference to an agent this file does not define, through an import: `name` as
    written (`worker`, or `mod.worker` for an imported module's attribute). Edges of this file name
    it by `key`; the pipeline resolves it to the defining file's agent and pulls that agent in."""

    name: str
    line: int | None = None
    # A position where the name may well not be an agent (Pydantic AI `x.run(...)` in a tool body:
    # `conn.run(sql)` is common). Its failure is reported only when the name resolves into the
    # scanned code; an object from outside it stays silent, like an unresolved helper call.
    weak: bool = False
    # The module `name` is resolved in, as the project index keys it, when that is not the file
    # recording the ref (Pydantic AI: an agent run by a helper defined in another scanned file).
    module: str | None = None

    @property
    def key(self) -> str:
        """The edge endpoint naming this ref: `name`, or `name@module` for one resolved in another
        module (never a Python name, so never one of the recording file's own ids)."""
        return self.name if self.module is None else f"{self.name}@{self.module}"


class ExtractionResult(BaseModel):
    """The complete output of extracting one input file."""

    nodes: list[Node] = Field(default_factory=list)
    edges: list[Edge] = Field(default_factory=list)
    unresolved: list[Unresolved] = Field(default_factory=list)
    # D35: imported agents this file's edges name (see AgentRef).
    agent_refs: list[AgentRef] = Field(default_factory=list)
    # D35: module-level variable -> the AGENT node ids its module-level bindings produced (several
    # when it is bound in branches: `if x: a = Agent(...) else: a = Agent(...)`), so another file
    # importing the variable can find every agent it may be.
    agents: dict[str, list[str]] = Field(default_factory=dict)
