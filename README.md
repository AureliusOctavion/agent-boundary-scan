# agent-boundary-scan

Static analyzer that detects **confused-deputy vulnerabilities** in multi-agent and MCP-based
AI systems — unvalidated paths where attacker-influenced data can reach a privileged action
(shell exec, file write, credential access, network egress, agent delegation) with no trust
boundary in between.

> **Status: Phase 1 — scaffolding.** Architecture is defined in [`DESIGN.md`](./DESIGN.md);
> the analysis pipeline is not implemented yet. This README is a placeholder; the full README
> (problem statement, research citations, architecture diagram, usage, future work) is written
> in Phase 8.

## Development

```bash
pip install -e ".[dev]"   # install with dev tools
ruff check .              # lint
pytest -q                 # run tests
```

Requires Python 3.11+.

## License

MIT
