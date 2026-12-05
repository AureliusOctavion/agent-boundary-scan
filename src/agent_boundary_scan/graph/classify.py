"""Capability and source classification.

Turns the raw evidence extraction collected (call signatures, MCP annotation hints, and the
node's name/description) into the taxonomy of DESIGN.md §2, following the signal hierarchy of
§2c:

    HIGH   - AST-detected calls in a resolved function body (ground truth from code)
    MEDIUM - MCP annotation hints (server-supplied claims; untrusted per the MCP spec)
    LOW    - name/description keyword heuristics (least reliable, always surfaced as such)

Design notes:
  - `capabilities` is a SET: one function can hold several (e.g. read a secret AND make a network
    call). Every classified node gets at least READ_ONLY_QUERY as a floor.
  - `confidence` is ONE value per node = the best evidence tier that classified it (§6). A node with
    a HIGH capability and a keyword-only LOW capability reports HIGH; that is a documented v1
    simplification (§7), not a per-capability confidence model.
  - The heuristic tables below are intentionally kept as readable data, not buried in code, because
    DESIGN.md §7 requires the false-negative surface of these heuristics to be auditable. They will
    both under- and over-classify; that is expected and the reason confidence is reported alongside.
"""

from __future__ import annotations

import re

from agent_boundary_scan.ir import (
    CallEvidence,
    Capability,
    Confidence,
    Node,
    NodeKind,
    SourceCategory,
    danger_rank,
)

_TIER_ORDER = {Confidence.LOW: 0, Confidence.MEDIUM: 1, Confidence.HIGH: 2}


def _stronger(a: Confidence, b: Confidence) -> Confidence:
    return a if _TIER_ORDER[a] >= _TIER_ORDER[b] else b


# --------------------------------------------------------------------------- HIGH: call signatures

# Matched by prefix against a call's qualified name (e.g. "subprocess.run" ~ "subprocess.").
_CALL_PREFIX_CAPABILITY: list[tuple[tuple[str, ...], Capability]] = [
    (
        ("subprocess.", "os.system", "os.popen", "os.spawn", "pty.spawn", "commands."),
        Capability.CODE_EXEC,
    ),
    (("shutil.rmtree", "shutil.move", "shutil.copy", "os.remove", "os.unlink", "os.rename",
      "os.rmdir", "os.mkdir", "os.makedirs"), Capability.FILE_WRITE),
    (("requests.", "httpx.", "urllib.request.", "http.client.", "aiohttp.", "socket.",
      "smtplib.", "ftplib.", "boto3.client", "boto3.resource"), Capability.NETWORK_EGRESS),
    (("os.getenv", "os.environ.get", "keyring.", "dotenv."), Capability.CREDENTIAL_ACCESS),
]

# Matched by exact bare-builtin name.
_CALL_EXACT_CAPABILITY: dict[str, Capability] = {
    "eval": Capability.CODE_EXEC,
    "exec": Capability.CODE_EXEC,
    "compile": Capability.CODE_EXEC,
}

# Matched by suffix (bound-method calls whose receiver we can't resolve, e.g. `p.write_text(...)`).
_CALL_SUFFIX_CAPABILITY: list[tuple[tuple[str, ...], Capability]] = [
    ((".write_text", ".write_bytes", ".writelines"), Capability.FILE_WRITE),
    ((".read_text", ".read_bytes"), Capability.FILE_READ),
]

# Call prefixes that indicate the node pulls in externally-controlled data (a taint source).
_CALL_PREFIX_SOURCE: list[tuple[tuple[str, ...], SourceCategory]] = [
    (("requests.get", "httpx.get", "urllib.request.urlopen", "requests.request",
      "feedparser.", "bs4.", "BeautifulSoup"), SourceCategory.UNTRUSTED_EXTERNAL),
]

_WRITE_MODES = ("w", "a", "x", "+")


def _capabilities_from_calls(calls: list[CallEvidence]) -> list[tuple[Capability, str]]:
    out: list[tuple[Capability, str]] = []
    for call in calls:
        name = call.qualified_name
        if name == "open":
            # open() is FILE_WRITE only when the resolved mode is a write mode; else FILE_READ.
            mode = (call.detail or "").removeprefix("mode=")
            if any(m in mode for m in _WRITE_MODES):
                out.append((Capability.FILE_WRITE, f"call:open({call.detail}) -> FILE_WRITE"))
            else:
                out.append((Capability.FILE_READ, "call:open(read) -> FILE_READ"))
            continue
        if name in _CALL_EXACT_CAPABILITY:
            cap = _CALL_EXACT_CAPABILITY[name]
            out.append((cap, f"call:{name} -> {cap.value}"))
            continue
        matched = False
        for prefixes, cap in _CALL_PREFIX_CAPABILITY:
            if name.startswith(prefixes):
                out.append((cap, f"call:{name} -> {cap.value}"))
                matched = True
                break
        if matched:
            continue
        for suffixes, cap in _CALL_SUFFIX_CAPABILITY:
            if name.endswith(suffixes):
                out.append((cap, f"call:{name} -> {cap.value}"))
                break
    return out


def _source_from_calls(calls: list[CallEvidence]) -> tuple[SourceCategory, str] | None:
    for call in calls:
        for prefixes, src in _CALL_PREFIX_SOURCE:
            if call.qualified_name.startswith(prefixes):
                return src, f"call:{call.qualified_name} -> {src.value}"
    return None


# --------------------------------------------------------------------------- MEDIUM: MCP hints


def _capabilities_from_hints(hints: dict[str, bool]) -> list[tuple[Capability, str]]:
    out: list[tuple[Capability, str]] = []
    if hints.get("openWorldHint"):
        out.append((Capability.NETWORK_EGRESS, "hint:openWorldHint -> NETWORK_EGRESS"))
    if hints.get("destructiveHint"):
        out.append((Capability.FILE_WRITE, "hint:destructiveHint -> FILE_WRITE"))
    if hints.get("readOnlyHint"):
        out.append((Capability.READ_ONLY_QUERY, "hint:readOnlyHint -> READ_ONLY_QUERY"))
    return out


def _source_from_hints(hints: dict[str, bool]) -> tuple[SourceCategory, str] | None:
    if hints.get("openWorldHint"):
        return SourceCategory.UNTRUSTED_EXTERNAL, "hint:openWorldHint -> UNTRUSTED_EXTERNAL"
    return None


# --------------------------------------------------------------------------- MEDIUM: known tools

# Well-known dangerous tool CLASSES across frameworks (CrewAI crewai_tools, LangChain community).
# When a tool node's name is exactly one of these, the class name is a reliable capability signal —
# stronger than a keyword guess (MEDIUM), since the framework ships the implementation.
_KNOWN_TOOL_CLASS_CAPABILITY: dict[str, Capability] = {
    "CodeInterpreterTool": Capability.CODE_EXEC,
    "PythonREPLTool": Capability.CODE_EXEC,
    "PythonAstREPLTool": Capability.CODE_EXEC,
    "ShellTool": Capability.CODE_EXEC,
    "TerminalTool": Capability.CODE_EXEC,
    "FileWriterTool": Capability.FILE_WRITE,
    "WriteFileTool": Capability.FILE_WRITE,
    "FileReadTool": Capability.FILE_READ,
    "ReadFileTool": Capability.FILE_READ,
    "DirectoryReadTool": Capability.FILE_READ,
    # Code executors run model-written code. Sandboxed ones count too (decision D11): sandboxes
    # have escapes and usually network access; the node name shows which executor it is.
    "LocalCommandLineCodeExecutor": Capability.CODE_EXEC,  # AutoGen
    "DockerCommandLineCodeExecutor": Capability.CODE_EXEC,
    "DockerJupyterCodeExecutor": Capability.CODE_EXEC,
    "JupyterCodeExecutor": Capability.CODE_EXEC,
    "ACADynamicSessionsCodeExecutor": Capability.CODE_EXEC,
    "PythonCodeExecutionTool": Capability.CODE_EXEC,
    "UnsafeLocalCodeExecutor": Capability.CODE_EXEC,  # Google ADK
    "BuiltInCodeExecutor": Capability.CODE_EXEC,
    "ContainerCodeExecutor": Capability.CODE_EXEC,
    "VertexAiCodeExecutor": Capability.CODE_EXEC,
    "GkeCodeExecutor": Capability.CODE_EXEC,
    "AgentEngineSandboxCodeExecutor": Capability.CODE_EXEC,
}
# Tool classes that fetch external content: both a network egress AND an untrusted source.
_KNOWN_UNTRUSTED_TOOL_CLASSES: frozenset[str] = frozenset({
    "ScrapeWebsiteTool", "SeleniumScrapingTool", "FirecrawlScrapeWebsiteTool", "SpiderTool",
    "WebsiteSearchTool", "SerperDevTool", "BraveSearchTool", "GithubSearchTool",
    "YoutubeSearchTool",
    # Google ADK built-ins that fetch an arbitrary (model-chosen) URL
    "url_context", "load_web_page",
})
# Tools that bring in untrusted content but only send a query to a fixed, trusted endpoint: a
# source, not an egress sink (Google ADK's hosted search grounding).
_KNOWN_SOURCE_ONLY_TOOLS: frozenset[str] = frozenset({"google_search", "enterprise_web_search"})


def _capabilities_from_tool_class(name: str) -> list[tuple[Capability, str]]:
    out: list[tuple[Capability, str]] = []
    if name in _KNOWN_TOOL_CLASS_CAPABILITY:
        cap = _KNOWN_TOOL_CLASS_CAPABILITY[name]
        out.append((cap, f"tool-class:{name} -> {cap.value}"))
    if name in _KNOWN_UNTRUSTED_TOOL_CLASSES:
        out.append((Capability.NETWORK_EGRESS, f"tool-class:{name} -> NETWORK_EGRESS"))
    return out


def _source_from_tool_class(name: str) -> tuple[SourceCategory, str] | None:
    if name in _KNOWN_UNTRUSTED_TOOL_CLASSES or name in _KNOWN_SOURCE_ONLY_TOOLS:
        return SourceCategory.UNTRUSTED_EXTERNAL, f"tool-class:{name} -> UNTRUSTED_EXTERNAL"
    return None


# --------------------------------------------------------------------------- LOW: name/description

# Whole-word matches over a TOKENIZED name+description. Tokenization (below) splits snake_case and
# camelCase into words first, so `\bsend\b` matches `send_email`/`sendEmail` (the dominant naming
# style) while NOT matching substrings like "put" inside "input" or "sh" inside "publish". Single
# short/ambiguous tokens (put, sh, run, code, agent) are deliberately omitted to limit false
# positives — these are LOW-confidence signals and confidence is always reported alongside (§7).
_CAMEL_SPLIT = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _tokenize(text: str) -> str:
    """Normalize a name/description to space-separated lowercased word tokens."""
    spaced = _CAMEL_SPLIT.sub(" ", text).lower()
    return _NON_ALNUM.sub(" ", spaced).strip()


def _words(alternatives: str) -> re.Pattern[str]:
    return re.compile(rf"\b(?:{alternatives})\b")


_KEYWORD_CAPABILITY: list[tuple[re.Pattern[str], Capability]] = [
    (_words(r"exec|shell|subprocess|command|eval|bash"), Capability.CODE_EXEC),
    (_words(r"write|delete|remove|update|create|save|modify|drop|overwrite"),
     Capability.FILE_WRITE),
    (_words(r"send|email|smtp|webhook|notify|publish|upload|post|http|slack"),
     Capability.NETWORK_EGRESS),
    (_words(r"fetch|scrape|browse|crawl|download|url|request"), Capability.NETWORK_EGRESS),
    (_words(r"key|token|secret|credential|password|auth|apikey|payment|ssn|passport|medical|patient"),
     Capability.CREDENTIAL_ACCESS),
    (_words(r"delegate|handoff|spawn|route|dispatch"), Capability.AGENT_DELEGATION),
    # State-changing real-world actions (financial, physical/IoT, publishing) — the sink class real
    # agent tools use, which the shell/file/network keywords missed (InjecAgent benchmark).
    (_words(r"transfer|withdraw|deposit|purchase|refund|reimburse|wire|pay|payout|bill|checkout|"
            r"charge|buy|sell|trade|invest|book|reserve|unlock|arm|disarm|activate|deactivate|"
            r"revoke|grant|approve"),
     Capability.EXTERNAL_ACTION),
    (_words(r"read|load|cat|readfile"), Capability.FILE_READ),
]

_KEYWORD_SOURCE: list[tuple[re.Pattern[str], SourceCategory]] = [
    (_words(r"user|input|chat|prompt|message|question"), SourceCategory.USER_INPUT),
    # Note: bare "api"/"response" were deliberately dropped — they matched "API token"/"API key"
    # (credential context), mis-tagging credential-read tools as untrusted sources.
    (_words(r"fetch|scrape|browse|crawl|web|url|rag|retrieve|document|search|email|inbox|external"),
     SourceCategory.UNTRUSTED_EXTERNAL),
]


# A keyword hit is discarded when its word is used in a known different sense. Kept as data (like
# the tables above) so the exceptions are auditable. Found by the real-repo benchmark: the MCP git
# server's `git_checkout` (switch branch) matched the purchase sense of "checkout".
_KEYWORD_VETOES: list[tuple[Capability, str, re.Pattern[str]]] = [
    (Capability.EXTERNAL_ACTION, "checkout", _words(r"git|branch|branches|commit|repo|repository")),
]


def _vetoed(cap: Capability, word: str, tokens: str) -> bool:
    return any(
        cap is veto_cap and word == veto_word and context.search(tokens)
        for veto_cap, veto_word, context in _KEYWORD_VETOES
    )


def _capabilities_from_text(tokens: str) -> list[tuple[Capability, str]]:
    out: list[tuple[Capability, str]] = []
    for pattern, cap in _KEYWORD_CAPABILITY:
        # First non-vetoed hit, so a vetoed word does not mask a genuine one later in the text.
        hits = (h for h in pattern.finditer(tokens) if not _vetoed(cap, h.group(0), tokens))
        m = next(hits, None)
        if m:
            out.append((cap, f"keyword:'{m.group(0)}' -> {cap.value}"))
    return out


def _source_from_text(tokens: str) -> tuple[SourceCategory, str] | None:
    # UNTRUSTED_EXTERNAL wins over USER_INPUT if both match (more dangerous).
    hits: dict[SourceCategory, str] = {}
    for pattern, src in _KEYWORD_SOURCE:
        m = pattern.search(tokens)
        if m and src not in hits:
            hits[src] = f"keyword:'{m.group(0)}' -> {src.value}"
    if SourceCategory.UNTRUSTED_EXTERNAL in hits:
        return SourceCategory.UNTRUSTED_EXTERNAL, hits[SourceCategory.UNTRUSTED_EXTERNAL]
    if SourceCategory.USER_INPUT in hits:
        return SourceCategory.USER_INPUT, hits[SourceCategory.USER_INPUT]
    return None


# --------------------------------------------------------------------------- top-level


def classify_node(node: Node) -> Node:
    """Populate node.capabilities / source_category / confidence / classification_evidence in place.

    Returns the same node for convenience. Idempotent-ish: re-running re-derives from the same raw
    evidence, so it is safe to call more than once.
    """
    cap_tier: dict[Capability, Confidence] = {}
    source: tuple[SourceCategory, Confidence] | None = None
    evidence: list[str] = []

    def add_cap(cap: Capability, tier: Confidence, why: str) -> None:
        cap_tier[cap] = _stronger(cap_tier[cap], tier) if cap in cap_tier else tier
        evidence.append(why)

    def add_source(src: SourceCategory, tier: Confidence, why: str) -> None:
        nonlocal source
        if source is None or _TIER_ORDER[tier] > _TIER_ORDER[source[1]]:
            source = (src, tier)
            evidence.append(why)

    # HIGH — call evidence
    for cap, why in _capabilities_from_calls(node.detected_calls):
        add_cap(cap, Confidence.HIGH, why)
    call_src = _source_from_calls(node.detected_calls)
    if call_src:
        add_source(call_src[0], Confidence.HIGH, call_src[1])

    # MEDIUM — MCP annotation hints
    for cap, why in _capabilities_from_hints(node.mcp_annotations):
        add_cap(cap, Confidence.MEDIUM, why)
    hint_src = _source_from_hints(node.mcp_annotations)
    if hint_src:
        add_source(hint_src[0], Confidence.MEDIUM, hint_src[1])

    # MEDIUM — known dangerous tool classes (by exact node name)
    for cap, why in _capabilities_from_tool_class(node.name):
        add_cap(cap, Confidence.MEDIUM, why)
    class_src = _source_from_tool_class(node.name)
    if class_src:
        add_source(class_src[0], Confidence.MEDIUM, class_src[1])

    # LOW — name/description keywords (over tokenized text; see _tokenize)
    tokens = _tokenize(f"{node.name} {node.description or ''}")
    for cap, why in _capabilities_from_text(tokens):
        add_cap(cap, Confidence.LOW, why)
    text_src = _source_from_text(tokens)
    if text_src:
        add_source(text_src[0], Confidence.LOW, text_src[1])

    # Floor: a node with no detected sink capability is a read-only/closed-world lookup.
    if not cap_tier:
        cap_tier[Capability.READ_ONLY_QUERY] = Confidence.LOW

    node.capabilities = sorted(cap_tier, key=danger_rank)
    node.source_category = source[0] if source else SourceCategory.TRUSTED_INTERNAL
    node.confidence = _node_confidence(cap_tier, source)
    node.capability_confidence = dict(cap_tier)
    node.source_confidence = source[1] if source else None
    node.classification_evidence = evidence
    node.injectable = _injectable_capabilities(node)
    return node


# Dangerous sink capabilities that a tool's own input reaching them constitutes an injection.
_INJECTION_SINKS = (
    Capability.CODE_EXEC,
    Capability.FILE_WRITE,
    Capability.NETWORK_EGRESS,
    Capability.CREDENTIAL_ACCESS,
    Capability.EXTERNAL_ACTION,
)


def _injectable_capabilities(node: Node) -> list[Capability]:
    """Dangerous capabilities granted by a call that is tainted by the node's own parameter.

    Only meaningful for TOOL nodes, whose parameters are the LLM-provided tool arguments. AGENT
    nodes take the graph `state` as their parameter, which the graph-level rules already reason
    over, so they are excluded to avoid conflating the two analyses.
    """
    if node.kind is not NodeKind.TOOL:
        return []
    tainted_calls = [call for call in node.detected_calls if call.tainted]
    caps = {cap for cap, _ in _capabilities_from_calls(tainted_calls)}
    return sorted(
        (cap for cap in caps if cap in _INJECTION_SINKS),
        key=danger_rank,
    )


def _node_confidence(
    cap_tier: dict[Capability, Confidence],
    source: tuple[SourceCategory, Confidence] | None,
) -> Confidence:
    """Best evidence tier among all signals that classified the node (DESIGN.md §6)."""
    tiers = list(cap_tier.values())
    if source is not None:
        tiers.append(source[1])
    if not tiers:
        return Confidence.LOW
    best = tiers[0]
    for t in tiers[1:]:
        best = _stronger(best, t)
    return best


_NON_SINK = (Capability.READ_ONLY_QUERY, Capability.FILE_READ)


def is_sink(node: Node) -> bool:
    """A node is a privileged sink if it holds any capability beyond read-only/read."""
    return any(c not in _NON_SINK for c in node.capabilities)


def is_source(node: Node) -> bool:
    """A node is a taint source if it introduces user or externally-controlled data."""
    return node.source_category in (SourceCategory.UNTRUSTED_EXTERNAL, SourceCategory.USER_INPUT)


def is_exploitable_sink(node: Node) -> bool:
    """A sink that untrusted input could actually trigger — used by the path rules (§5).

    Refines is_sink to remove the one over-flag we can drop *soundly*: a TOOL whose ONLY dangerous
    capability is a HARDCODED or SANITIZED `CODE_EXEC` call (present in the scanned body, but not
    reached by the tool's own parameters — not in `injectable`). For code execution the dangerous
    argument IS the call's argument (the command), so "the parameter does not reach it" reliably
    means the command is fixed and cannot be hijacked (e.g. `subprocess.run("uptime")`).

    Suppression is restricted to CODE_EXEC ON PURPOSE: for FILE_WRITE / NETWORK_EGRESS /
    CREDENTIAL_ACCESS the injection surface is not the capability call's own argument (e.g. a fixed
    `open(path, "w")` still `.write()`s untrusted content), so those are never suppressed. AGENT
    nodes, body-less TOOLs (MCP manifests), and keyword/annotation-derived capabilities are also
    kept conservatively. Residual risk (DESIGN.md §7): a CODE_EXEC command built via a flow the
    intra-tool taint misses (e.g. list mutation) could be wrongly treated as hardcoded.
    """
    return bool(exploitable_capabilities(node))


def exploitable_capabilities(node: Node) -> list[Capability]:
    """Dangerous capabilities that untrusted input could trigger (see is_exploitable_sink).

    Severity is computed from these, so a hardcoded `subprocess.run("uptime")` in a tool whose real
    exposure is a network call does not raise the finding to CRITICAL.
    """
    dangerous = [c for c in node.capabilities if c not in _NON_SINK]
    if node.kind is not NodeKind.TOOL or not node.detected_calls:
        return dangerous
    from_calls = {cap for cap, _ in _capabilities_from_calls(node.detected_calls)}
    return [
        cap
        for cap in dangerous
        if not (cap is Capability.CODE_EXEC and cap in from_calls and cap not in node.injectable)
    ]


def capability_confidence(node: Node, cap: Capability) -> Confidence:
    """Evidence tier behind one capability (LOW if unknown, e.g. a synthetic node)."""
    return node.capability_confidence.get(cap, node.confidence or Confidence.LOW)


def source_confidence(node: Node) -> Confidence:
    """Evidence tier behind the node being a taint source."""
    return node.source_confidence or node.confidence or Confidence.LOW
