"""Per-language call tables: which statically-detected call grants which capability.

Selected by `Node.language`, so adding a language can never change how another one is classified.
Kept as readable data because DESIGN.md §7 requires the false-negative surface of these tables to
be auditable.

JavaScript names are *canonical*: the TypeScript extractor rewrites a call through its import
(`import { execSync } from "node:child_process"` -> `child_process.execSync`), so a table prefix
only ever matches the real module, never a local object that happens to share a method name
(`pattern.exec(text)` stays `pattern.exec`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agent_boundary_scan.ir import Capability, Language, SourceCategory


@dataclass(frozen=True)
class CallTable:
    # Matched by prefix against a call's qualified name (e.g. "subprocess.run" ~ "subprocess.").
    prefixes: tuple[tuple[tuple[str, ...], Capability], ...]
    # Matched against the whole qualified name.
    exact: dict[str, Capability] = field(default_factory=dict)
    # Matched by suffix (bound-method calls whose receiver we can't resolve, e.g. `p.write_text()`).
    suffixes: tuple[tuple[tuple[str, ...], Capability], ...] = ()
    # Calls that pull in externally-controlled data (a taint source): by prefix, or whole name.
    source_prefixes: tuple[tuple[tuple[str, ...], SourceCategory], ...] = ()
    source_exact: dict[str, SourceCategory] = field(default_factory=dict)
    # Calls that are FILE_WRITE or FILE_READ depending on the mode in `CallEvidence.detail`.
    open_calls: frozenset[str] = frozenset()


_PYTHON = CallTable(
    prefixes=(
        (
            ("subprocess.", "os.system", "os.popen", "os.spawn", "pty.spawn", "commands."),
            Capability.CODE_EXEC,
        ),
        (
            ("shutil.rmtree", "shutil.move", "shutil.copy", "os.remove", "os.unlink", "os.rename",
             "os.rmdir", "os.mkdir", "os.makedirs"),
            Capability.FILE_WRITE,
        ),
        (
            ("requests.", "httpx.", "urllib.request.", "http.client.", "aiohttp.", "socket.",
             "smtplib.", "ftplib.", "boto3.client", "boto3.resource"),
            Capability.NETWORK_EGRESS,
        ),
        (("os.getenv", "os.environ.get", "keyring.", "dotenv."), Capability.CREDENTIAL_ACCESS),
    ),
    exact={
        "eval": Capability.CODE_EXEC,
        "exec": Capability.CODE_EXEC,
        "compile": Capability.CODE_EXEC,
    },
    suffixes=(
        ((".write_text", ".write_bytes", ".writelines"), Capability.FILE_WRITE),
        ((".read_text", ".read_bytes"), Capability.FILE_READ),
    ),
    source_prefixes=(
        (
            ("requests.get", "httpx.get", "urllib.request.urlopen", "requests.request",
             "feedparser.", "bs4.", "BeautifulSoup"),
            SourceCategory.UNTRUSTED_EXTERNAL,
        ),
    ),
    open_calls=frozenset({"open"}),
)


def _fs(*methods: str) -> tuple[str, ...]:
    """Each fs method under its callback, sync and promise spellings (all canonicalize to `fs.`)."""
    return tuple(f"fs.{m}{suffix}" for m in methods for suffix in ("", "Sync"))


_FS_WRITE = _fs(
    "writeFile", "appendFile", "unlink", "rm", "rmdir", "rename", "mkdir", "copyFile", "cp",
    "truncate", "chmod", "chown", "symlink", "link", "write", "writev",
) + ("fs.createWriteStream",)
_FS_READ = _fs("readFile", "readdir", "readlink", "read", "opendir") + ("fs.createReadStream",)

_JS_NETWORK = ("fetch", "axios", "got", "ky", "superagent", "request", "node-fetch")

_JAVASCRIPT = CallTable(
    prefixes=(
        (("child_process.", "execa.", "shelljs.exec", "vm.runIn", "vm.Script",
          "vm.compileFunction", "node-pty.spawn", "zx.$"), Capability.CODE_EXEC),
        (("axios.", "got.", "ky.", "superagent.", "undici.", "http.request", "http.get",
          "https.request", "https.get", "http2.connect", "net.connect", "net.createConnection",
          "tls.connect", "dgram.", "nodemailer.", "node-fetch."), Capability.NETWORK_EGRESS),
        (("keytar.", "dotenv."), Capability.CREDENTIAL_ACCESS),
    ),
    exact={
        "eval": Capability.CODE_EXEC,
        "Function": Capability.CODE_EXEC,
        "execa": Capability.CODE_EXEC,
        "WebSocket": Capability.NETWORK_EGRESS,
        "ws": Capability.NETWORK_EGRESS,
        **dict.fromkeys(_JS_NETWORK, Capability.NETWORK_EGRESS),
        **dict.fromkeys(_FS_WRITE, Capability.FILE_WRITE),
        **dict.fromkeys(_FS_READ, Capability.FILE_READ),
        # Not a call: the extractor records a read of a secret-looking (or caller-chosen)
        # environment variable under this name (extraction/typescript).
        "process.env": Capability.CREDENTIAL_ACCESS,
    },
    suffixes=(
        ((".writeFile", ".writeFileSync", ".appendFile", ".appendFileSync"), Capability.FILE_WRITE),
        ((".readFile", ".readFileSync"), Capability.FILE_READ),
    ),
    source_prefixes=(
        (("axios.get", "axios.request", "got.", "ky.get", "superagent.get", "http.get",
          "https.get", "undici.request", "undici.fetch", "cheerio."),
         SourceCategory.UNTRUSTED_EXTERNAL),
    ),
    source_exact=dict.fromkeys(_JS_NETWORK, SourceCategory.UNTRUSTED_EXTERNAL),
    open_calls=frozenset({"fs.open", "fs.openSync"}),
)

CALL_TABLES: dict[Language, CallTable] = {
    Language.PYTHON: _PYTHON,
    Language.JAVASCRIPT: _JAVASCRIPT,
}
