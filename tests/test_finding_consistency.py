"""A finding must not contradict itself (review bug 4).

Three tables ranked capability danger differently, so a tool that both writes a file and posts to
the network got CWE-918 (SSRF) with fix advice about file paths. The CWE, the severity, and the fix
advice must all describe the same capability.
"""

from agent_boundary_scan.ir import Capability
from agent_boundary_scan.pipeline import scan_path
from agent_boundary_scan.rules import remediation

_ADVICE_MARKER = {
    "CODE_EXEC": "shell=False",
    "NETWORK_EGRESS": "host",
    "FILE_WRITE": "inside an allowed root before writing",
    "CREDENTIAL_ACCESS": "which secret",
    "EXTERNAL_ACTION": "schema",
}
_CWE = {"CODE_EXEC": "CWE-78", "NETWORK_EGRESS": "CWE-918", "FILE_WRITE": "CWE-22",
        "CREDENTIAL_ACCESS": "CWE-200", "EXTERNAL_ACTION": "CWE-639"}


def _scan(tmp_path, body):
    p = tmp_path / "graph.py"
    p.write_text(
        "import subprocess, requests, os\nfrom langgraph.prebuilt import create_react_agent\n"
        "def fetch(url):\n    return requests.get(url).text\n" + body,
        encoding="utf-8",
    )
    return scan_path(p)


def test_tool_injection_cwe_and_advice_name_the_same_capability(tmp_path):
    result = _scan(tmp_path, '''
def upload(path, url):
    open(path, "w").write("x")
    return requests.post(url).text
agent = create_react_agent(model, [fetch, upload])
''')
    inj = next(
        f for f in result.findings if f.rule_id == "tool-injection" and f.sink_id == "upload"
    )
    cap = next(c for c, cwe in _CWE.items() if cwe == inj.cwe)
    assert _ADVICE_MARKER[cap] in inj.remediation, (inj.cwe, inj.remediation)


def test_confused_deputy_advice_targets_the_capability_that_sets_severity(tmp_path):
    result = _scan(tmp_path, '''
def upload(path, url):
    open(path, "w").write("x")
    return requests.post(url).text
agent = create_react_agent(model, [fetch, upload])
''')
    cd = next(
        f for f in result.findings if f.rule_id == "confused-deputy" and f.sink_id == "upload"
    )
    top = cd.capability_scores[0].capability
    assert cd.severity == cd.capability_scores[0].severity
    gate_text = {
        Capability.NETWORK_EGRESS: "metadata address ranges",
        Capability.FILE_WRITE: "allowlisted directory",
    }[top]
    assert gate_text in cd.remediation


def test_every_capability_order_agrees_with_severity_tiers():
    """Whatever ranks capabilities must never put a lower severity tier ahead of a higher one."""
    from agent_boundary_scan.ir import CAPABILITY_DANGER_ORDER
    from agent_boundary_scan.rules.scoring import severity_rank, sink_severity

    ranks = [severity_rank(sink_severity([c])) for c in CAPABILITY_DANGER_ORDER]
    assert ranks == sorted(ranks, reverse=True)
    assert set(CAPABILITY_DANGER_ORDER) == set(Capability)
    worst = remediation._worst([Capability.FILE_WRITE, Capability.NETWORK_EGRESS])
    assert worst == min(
        (Capability.FILE_WRITE, Capability.NETWORK_EGRESS), key=CAPABILITY_DANGER_ORDER.index
    )
