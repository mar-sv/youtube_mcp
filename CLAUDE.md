# youtube_mcp

Be extremely concise. Sacrifice grammar for the sake of concision.

## Agent skills

### Issue tracker

Issues live in GitHub Issues on `mar-sv/youtube_mcp`, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Commands

- Tests: `uv run pytest` (offline; live tests excluded). Live smoke: `uv run pytest -m live`.
- Lint/format: `uv run ruff check .` and `uv run ruff format --check .`
- Typecheck: `uv run pyright`
- Run server: `uv run youtube-mcp` (stdio). Never print to stdout in server code.
