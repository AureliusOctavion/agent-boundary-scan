"""MCP tools are grouped by the server object they are registered on (roadmap Phase 3.5a, D17).

A tool's server is traced back to where it is created, across files; tools of one server are
analyzed as one graph. A server that cannot be traced is reported, never guessed.
"""

from pathlib import Path

import pytest

from agent_boundary_scan.extraction import parse_python_source, typescript
from agent_boundary_scan.extraction.project import ProjectIndex
from agent_boundary_scan.ir import (
    Edge,
    EdgeKind,
    ExtractionResult,
    Node,
    NodeKind,
    Provenance,
)
from agent_boundary_scan.pipeline import _graph_units, scan_path

needs_ts = pytest.mark.skipif(not typescript.available(), reason="needs the ts extra")


def _tree(root: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(source, encoding="utf-8")
    return root


def _py_tools(root: Path) -> dict[str, Node]:
    """Every FastMCP tool in a Python tree, by name, with its server key."""
    files = sorted(root.rglob("*.py"))
    project = ProjectIndex(root, files)
    out = {}
    for f in files:
        for node in parse_python_source(f, project).nodes:
            out[node.name] = node
    return out


def _py_unresolved(root: Path) -> list:
    files = sorted(root.rglob("*.py"))
    project = ProjectIndex(root, files)
    return [u for f in files for u in parse_python_source(f, project).unresolved]


def _trifectas(result) -> list[list[str]]:
    return [sorted(f.nodes_involved) for f in result.findings if f.rule_id == "lethal-trifecta"]


_FETCH = '''
@{server}.tool()
def fetch_page(url: str) -> str:
    """Fetch a web page."""
    return httpx.get(url).text
'''
_KEY = '''
@{server}.tool()
def read_key() -> str:
    """Return the API key."""
    return os.getenv("API_KEY", "")
'''


# --------------------------------------------------------------------------- Python tracing


def test_python_split_server_is_one_graph(tmp_path):
    _tree(tmp_path, {
        "server.py": 'from mcp.server.fastmcp import FastMCP\nmcp = FastMCP("x")\n',
        "web.py": "import httpx\nfrom .server import mcp\n" + _FETCH.format(server="mcp"),
        "keys.py": "import os\nfrom server import mcp\n" + _KEY.format(server="mcp"),
    })
    tools = _py_tools(tmp_path)
    assert tools["fetch_page"].server == tools["read_key"].server == f"{tmp_path / 'server.py'}:2"
    assert _trifectas(scan_path(tmp_path)) == [["fetch_page", "read_key"]]


def test_python_annotated_server_is_found(tmp_path):
    # `mcp: FastMCP = FastMCP(...)` was not recognized at all before D17 (silent miss).
    _tree(tmp_path, {"s.py": (
        "import httpx\nfrom fastmcp import FastMCP\nmcp: FastMCP = FastMCP('x')\n"
        + _FETCH.format(server="mcp")
    )})
    assert _py_tools(tmp_path)["fetch_page"].server == f"{tmp_path / 's.py'}:3"


def test_python_server_through_two_functions(tmp_path):
    _tree(tmp_path, {
        "server.py": (
            "from mcp.server.fastmcp import FastMCP\nfrom tools import register_all\n"
            "mcp = FastMCP('x')\nregister_all(mcp)\n"
        ),
        "tools.py": "from web import register_web\n\ndef register_all(m):\n    register_web(m)\n",
        "web.py": "import httpx\n\ndef register_web(server):\n" + "\n".join(
            "    " + line for line in _FETCH.format(server="server").splitlines()
        ) + "\n",
    })
    assert _py_tools(tmp_path)["fetch_page"].server == f"{tmp_path / 'server.py'}:3"


def test_python_server_returned_by_a_factory(tmp_path):
    _tree(tmp_path, {
        "factory.py": "from fastmcp import FastMCP\n\ndef create():\n    return FastMCP('x')\n",
        "s.py": "import httpx\nfrom factory import create\nmcp = create()\n"
        + _FETCH.format(server="mcp"),
    })
    assert _py_tools(tmp_path)["fetch_page"].server == f"{tmp_path / 'factory.py'}:4"


def test_python_server_through_a_module_alias(tmp_path):
    _tree(tmp_path, {
        "server.py": "from fastmcp import FastMCP\nmcp = FastMCP('x')\n",
        "web.py": "import httpx\nimport server\n" + _FETCH.format(server="server.mcp"),
    })
    assert _py_tools(tmp_path)["fetch_page"].server == f"{tmp_path / 'server.py'}:2"


def test_python_two_servers_are_not_merged(tmp_path):
    _tree(tmp_path, {
        "a.py": "import httpx\nfrom fastmcp import FastMCP\na = FastMCP('a')\n"
        + _FETCH.format(server="a"),
        "b.py": "import os\nfrom fastmcp import FastMCP\nb = FastMCP('b')\n"
        + _KEY.format(server="b"),
    })
    tools = _py_tools(tmp_path)
    assert tools["fetch_page"].server != tools["read_key"].server
    assert _trifectas(scan_path(tmp_path)) == []


def test_python_untraceable_server_is_reported_and_kept(tmp_path):
    # Typed as a server, but nothing in the scan calls `register`: analyzed alone, and reported.
    _tree(tmp_path, {"s.py": (
        "import httpx\nfrom fastmcp import FastMCP\n\ndef register(mcp: FastMCP):\n"
        + "\n".join("    " + line for line in _FETCH.format(server="mcp").splitlines()) + "\n"
    )})
    tools = _py_tools(tmp_path)
    assert tools["fetch_page"].server is None
    assert [u.kind for u in _py_unresolved(tmp_path)] == ["server_not_traced"]
    assert any(f.sink_id == "fetch_page" for f in scan_path(tmp_path).findings)


def test_python_registration_shared_by_two_servers_is_reported(tmp_path):
    _tree(tmp_path, {"s.py": (
        "import httpx\nfrom fastmcp import FastMCP\n\ndef register(mcp):\n"
        + "\n".join("    " + line for line in _FETCH.format(server="mcp").splitlines())
        + "\n\nregister(FastMCP('a'))\nregister(FastMCP('b'))\n"
    )})
    assert _py_tools(tmp_path)["fetch_page"].server is None
    gaps = _py_unresolved(tmp_path)
    assert [u.kind for u in gaps] == ["server_not_traced"]
    assert "2 different servers" in gaps[0].detail


def test_python_untyped_untraced_parameter_is_not_a_tool(tmp_path):
    # `.tool` is also Pydantic AI's decorator: without a traced FastMCP it is not an MCP tool.
    _tree(tmp_path, {"s.py": (
        "from pydantic_ai import Agent\nagent = Agent('test')\n\n@agent.tool\n"
        "def look(ctx, q: str) -> str:\n    return q\n"
    )})
    assert [n for n in _py_tools(tmp_path).values() if n.provenance.origin == "mcp"] == []
    assert _py_unresolved(tmp_path) == []


def test_same_name_on_two_servers_in_one_file_is_not_a_duplicate(tmp_path):
    _tree(tmp_path, {"s.py": (
        "import httpx\nfrom fastmcp import FastMCP\na = FastMCP('a')\nb = FastMCP('b')\n"
        + _FETCH.format(server="a") + _FETCH.format(server="b")
    )})
    assert _py_unresolved(tmp_path) == []


def test_duplicate_name_across_files_of_one_server_is_reported(tmp_path):
    _tree(tmp_path, {
        "server.py": "from fastmcp import FastMCP\nmcp = FastMCP('x')\n",
        "one.py": "import httpx\nfrom server import mcp\n" + _FETCH.format(server="mcp"),
        "two.py": "import httpx\nfrom server import mcp\n" + _FETCH.format(server="mcp"),
    })
    result = scan_path(tmp_path)
    duplicates = [u for u in result.unresolved if u.kind == "duplicate_tool_name"]
    assert [(Path(u.file).name, u.detail) for u in duplicates] == [("two.py", "fetch_page")]
    assert len([f for f in result.findings if f.rule_id == "tool-injection"]) == 1


# --------------------------------------------------------------------------- graph units


def _tool(name: str, server: str | None, file: str = "f.py") -> Node:
    return Node(
        id=name, kind=NodeKind.TOOL, name=name, server=server,
        provenance=Provenance(origin="mcp", file=file, line=1),
    )


def test_graph_units_move_traced_tools_and_keep_the_rest():
    one = ExtractionResult(nodes=[_tool("a", "s:1", "one.py"), _tool("b", None, "one.py")])
    two = ExtractionResult(nodes=[_tool("c", "s:1", "two.py")])
    units = _graph_units([("one.py", one), ("two.py", two)], [])
    assert [sorted(n.id for n in u.nodes) for u in units] == [["b"], ["a", "c"]]


def test_graph_units_keep_a_tool_its_file_wires_to():
    wired = ExtractionResult(
        nodes=[_tool("a", "s:1")],
        edges=[Edge(source="agent", target="a", kind=EdgeKind.CALL)],
    )
    units = _graph_units([("w.py", wired)], [])
    assert [[n.id for n in u.nodes] for u in units] == [["a"]]
    assert units[0].edges == wired.edges


def test_graph_units_are_deterministic():
    extractions = [(f"{n}.py", ExtractionResult(nodes=[_tool(n, f"s:{n}")])) for n in "cab"]
    first = _graph_units(extractions, [])
    again = _graph_units(list(reversed(extractions)), [])
    assert [[n.id for n in u.nodes] for u in first] == [[n.id for n in u.nodes] for u in again]


# --------------------------------------------------------------------------- TypeScript tracing

_TS_HEAD = 'import { McpServer } from "@modelcontextprotocol/server";\n'
_TS_FETCH = '''{server}.registerTool("fetch_url", {{ inputSchema: {{ url: z.string() }} }},
  async ({{ url }}) => ({{
    content: [{{ type: "text", text: await (await fetch(url)).text() }}] }}));
'''
_TS_TOKEN = '''{server}.registerTool("get_token", {{}}, async () => ({{
  content: [{{ type: "text", text: process.env.SERVICE_API_TOKEN ?? "" }}] }}));
'''


def _ts_tools(root: Path) -> tuple[dict[str, Node], list]:
    files = sorted(f for f in root.rglob("*.ts"))
    project = typescript.JsProject(files)
    tools, gaps = {}, []
    for f in files:
        result = typescript.parse_javascript_source(f, project)
        tools.update({n.name: n for n in result.nodes})
        gaps += result.unresolved
    return tools, gaps


@needs_ts
def test_ts_this_server_field(tmp_path):
    _tree(tmp_path, {"s.ts": _TS_HEAD + 'import { z } from "zod";\nclass App {\n'
          "  server = new McpServer({ name: 'x', version: '1' });\n"
          "  setup() {\n" + _TS_FETCH.format(server="this.server") + "  }\n}\n"})
    tools, gaps = _ts_tools(tmp_path)
    assert tools["fetch_url"].server == f"{tmp_path / 's.ts'}:4" and gaps == []


@needs_ts
def test_ts_this_server_assigned_in_constructor(tmp_path):
    _tree(tmp_path, {"s.ts": _TS_HEAD + 'import { z } from "zod";\nclass App {\n'
          "  private server: McpServer;\n  constructor() {\n"
          "    this.server = new McpServer({ name: 'x', version: '1' });\n"
          + _TS_FETCH.format(server="this.server") + "  }\n}\n"})
    tools, gaps = _ts_tools(tmp_path)
    assert tools["fetch_url"].server == f"{tmp_path / 's.ts'}:6" and gaps == []


@needs_ts
def test_ts_server_returned_by_a_factory(tmp_path):
    _tree(tmp_path, {
        "factory.ts": _TS_HEAD + "export function createServer() {\n"
        "  return new McpServer({ name: 'x', version: '1' });\n}\n",
        "s.ts": _TS_HEAD + 'import { z } from "zod";\n'
        'import { createServer } from "./factory.js";\n'
        "const server = createServer();\n" + _TS_FETCH.format(server="server"),
    })
    tools, gaps = _ts_tools(tmp_path)
    assert tools["fetch_url"].server == f"{tmp_path / 'factory.ts'}:3" and gaps == []


@needs_ts
def test_ts_two_servers_are_not_merged(tmp_path):
    _tree(tmp_path, {
        "a.ts": _TS_HEAD + 'import { z } from "zod";\n'
        "const a = new McpServer({ name: 'a', version: '1' });\n" + _TS_FETCH.format(server="a"),
        "b.ts": _TS_HEAD + "const b = new McpServer({ name: 'b', version: '1' });\n"
        + _TS_TOKEN.format(server="b"),
    })
    tools, _ = _ts_tools(tmp_path)
    assert tools["fetch_url"].server != tools["get_token"].server
    assert _trifectas(scan_path(tmp_path)) == []


@needs_ts
def test_ts_untraceable_server_is_reported(tmp_path):
    _tree(tmp_path, {"s.ts": _TS_HEAD + 'import { z } from "zod";\n'
          "export function register(server: McpServer) {\n"
          + _TS_FETCH.format(server="server") + "}\n"})
    tools, gaps = _ts_tools(tmp_path)
    assert tools["fetch_url"].server is None
    assert [u.kind for u in gaps] == ["server_not_traced"]


@needs_ts
def test_ts_registration_shared_by_two_servers_is_reported(tmp_path):
    _tree(tmp_path, {"s.ts": _TS_HEAD + 'import { z } from "zod";\n'
          "function register(server: McpServer) {\n" + _TS_FETCH.format(server="server") + "}\n"
          "register(new McpServer({ name: 'a', version: '1' }));\n"
          "register(new McpServer({ name: 'b', version: '1' }));\n"})
    tools, gaps = _ts_tools(tmp_path)
    assert tools["fetch_url"].server is None
    assert [u.kind for u in gaps] == ["server_not_traced"]
    assert "2 different servers" in gaps[0].detail


# --------------------------------------------------------------------------- termination


def test_python_registration_cycle_terminates(tmp_path):
    # f passes the server to g, g back to f, and nothing creates one: untraced, not a hang.
    _tree(tmp_path, {
        "a.py": "import httpx\nfrom b import g\n\ndef f(m):\n    g(m)\n"
        + "\n".join("    " + line for line in _FETCH.format(server="m").splitlines()) + "\n",
        "b.py": "from a import f\nfrom fastmcp import FastMCP\n\ndef g(m: FastMCP):\n    f(m)\n",
    })
    assert _py_tools(tmp_path) == {}  # an untyped, untraced receiver is not taken as a server


@needs_ts
def test_ts_registration_cycle_terminates(tmp_path):
    _tree(tmp_path, {"s.ts": _TS_HEAD + 'import { z } from "zod";\n'
          "function f(server: McpServer) {\n  g(server);\n" + _TS_FETCH.format(server="server")
          + "}\nfunction g(server: McpServer) {\n  f(server);\n}\n"})
    tools, gaps = _ts_tools(tmp_path)
    assert tools["fetch_url"].server is None
    assert [u.kind for u in gaps] == ["server_not_traced"]


# --------------------------------------------------------------------------- call-site mapping

_REGISTER = "def register(name, server):\n" + "\n".join(
    "    " + line for line in _FETCH.format(server="server").splitlines()
) + "\n"


def test_python_keyword_argument_is_followed(tmp_path):
    _tree(tmp_path, {"s.py": "import httpx\nfrom fastmcp import FastMCP\n" + _REGISTER
          + "mcp = FastMCP('x')\nregister('n', server=mcp)\n"})
    assert _py_tools(tmp_path)["fetch_page"].server is not None


def test_python_starred_call_is_not_mapped_by_position(tmp_path):
    # `register(*pair, x)`: x's position is unknown, so it is not taken as the server.
    _tree(tmp_path, {"s.py": "import httpx\nfrom fastmcp import FastMCP\n" + _REGISTER
          + "mcp = FastMCP('x')\nregister('n', mcp)\nregister(*pair, FastMCP('other'))\n"})
    assert _py_tools(tmp_path)["fetch_page"].server == f"{tmp_path / 's.py'}:9"


def test_python_same_named_function_elsewhere_is_not_a_caller(tmp_path):
    _tree(tmp_path, {
        "web.py": "import httpx\n" + _REGISTER,
        "other.py": "from fastmcp import FastMCP\n\ndef register(name, server):\n    pass\n\n"
        "register('n', FastMCP('other'))\n",
        "server.py": "from fastmcp import FastMCP\nfrom web import register\n"
        "mcp = FastMCP('x')\nregister('n', mcp)\n",
    })
    assert _py_tools(tmp_path)["fetch_page"].server == f"{tmp_path / 'server.py'}:3"


def test_python_method_parameters_are_not_mapped_by_position(tmp_path):
    # `self` shifts the arguments of a method call, so method parameters are not traced.
    _tree(tmp_path, {"s.py": "import httpx\nfrom fastmcp import FastMCP\n\nclass App:\n"
          "    def register(self, server: FastMCP):\n" + "\n".join(
              "        " + line for line in _FETCH.format(server="server").splitlines())
          + "\n\nregister(FastMCP('a'), FastMCP('b'))\n"})
    assert _py_tools(tmp_path)["fetch_page"].server is None


@needs_ts
def test_ts_same_named_function_elsewhere_is_not_a_caller(tmp_path):
    register = ("export function register(server: McpServer) {\n"
                + _TS_FETCH.format(server="server") + "}\n")
    _tree(tmp_path, {
        "web.ts": _TS_HEAD + 'import { z } from "zod";\n' + register,
        "other.ts": _TS_HEAD + "function register(server: McpServer) {}\n"
        "register(new McpServer({ name: 'other', version: '1' }));\n",
        "server.ts": _TS_HEAD + 'import { register } from "./web.js";\n'
        "register(new McpServer({ name: 'x', version: '1' }));\n",
    })
    tools, gaps = _ts_tools(tmp_path)
    assert tools["fetch_url"].server == f"{tmp_path / 'server.ts'}:3" and gaps == []


def test_python_assignment_in_a_nested_function_is_not_the_server(tmp_path):
    # `mcp` assigned only inside `make()` does not bind the module-level `mcp` the tool uses.
    _tree(tmp_path, {"s.py": (
        "import httpx\nfrom fastmcp import FastMCP\n\ndef make():\n    mcp = FastMCP('x')\n"
        + _FETCH.format(server="mcp")
    )})
    # Still extracted (a FastMCP assignment anywhere in the file marks the name, as before), but
    # its server is not traced to that assignment, and that is reported.
    assert _py_tools(tmp_path)["fetch_page"].server is None
    assert [u.kind for u in _py_unresolved(tmp_path)] == ["server_not_traced"]


def test_python_return_in_a_nested_function_is_not_returned(tmp_path):
    _tree(tmp_path, {"s.py": (
        "import httpx\nfrom fastmcp import FastMCP\n\ndef create():\n"
        "    def inner():\n        return FastMCP('x')\n    return None\n\n"
        "mcp: FastMCP = create()\n" + _FETCH.format(server="mcp")
    )})
    assert _py_tools(tmp_path) == {}  # neither traced nor typed as a server
