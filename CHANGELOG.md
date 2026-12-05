# Changelog

## Unreleased

- Remediation advice now leads with removing, containing or validating a capability; human approval
  is offered last, since approval prompts are easy to rubber-stamp.
- Golden snapshot test pins every fixture's full output.
- CI runs on Linux, macOS and Windows, and runs the GitHub Action itself against fixtures.
- Benchmark repos pinned to exact commits, with a recorded baseline.
- `docs/ROADMAP.md`: plan and signed-off decisions for v1.3–v1.4.

## 1.2.0

### Detection
- Resolve tool lists held in a variable (`tools = [...]`, `a + b`, `*splat`, tuples) for LangGraph,
  OpenAI Agents and CrewAI. A mutated or reassigned list links its visible part and reports the rest
  as unresolved. Previously these scanned clean even with a shell tool attached.
- Analyze class-based tools (`BaseTool` / `StructuredTool` subclasses) from their `_run` / `_arun`
  body, and tool instances held in variables (`t = MyTool()`); `self` is no longer treated as input.
- `git checkout` is no longer classified as a purchase (keyword veto).

### Output
- Every finding has a `fix:` line (`remediation` in JSON, `properties.remediation` in SARIF).
- The console cross-references a tool's `confused-deputy` and `tool-injection` findings and no longer
  prints the internal `__mcp_client__` id.
- Unresolved constructs are listed with file and line; an empty scan says so.

### CLI and config
- `--min-confidence` (CI gate ignores findings below a confidence floor; they are still reported).
- `--strict` (also fail on no files scanned, unresolved constructs, or truncated enumeration).
- `--include-tests`: directory scans now skip test code by default.
- `--version`. A missing/unreadable `--config` is a clean exit 2; unknown config keys warn.
- GitHub Action gains `min-confidence` and `strict` inputs.

### Fixes
- A scan root under any directory named `env`, `build`, `dist` or `venv` scanned zero files.
- README benchmark claim corrected with re-measured results.
