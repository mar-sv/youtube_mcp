# youtube_mcp

Local MCP server (stdio) that gives Claude your YouTube taste data and public video details,
so it can suggest what to watch next. All data stays on your machine; the Store is a SQLite
file at `~/.youtube_mcp/youtube_mcp.db`.

## Tools

| Tool | What it does |
|---|---|
| `get_video(id_or_url)` | Title, channel, tags, description, duration and URL for a video ID or watch / youtu.be / shorts URL. Cached locally. |

## Setup

Needs [uv](https://docs.astral.sh/uv/). Clone the repo, then `uv sync`.

### Create a YouTube Data API key

1. Open the [Google Cloud console](https://console.cloud.google.com/) and create (or pick) a project. No billing is needed.
2. **APIs & Services → Library** → search "YouTube Data API v3" → **Enable**.
3. **APIs & Services → Credentials → Create credentials → API key**.
4. Optional but recommended: **Edit API key → API restrictions → Restrict key → YouTube Data API v3**.
5. Put the key in the server's `env` as `YOUTUBE_API_KEY` (below). The free quota is 10,000 units/day; video details cost 1 unit per 50 videos and are cached.

### Register in Claude Desktop

Edit `claude_desktop_config.json` (Windows: `%APPDATA%\Claude\claude_desktop_config.json`, macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`), then restart Claude Desktop:

```json
{
  "mcpServers": {
    "youtube": {
      "command": "uv",
      "args": ["--directory", "C:\\path\\to\\youtube_mcp", "run", "youtube-mcp"],
      "env": { "YOUTUBE_API_KEY": "your-key" }
    }
  }
}
```

### Register in Claude Code

```sh
claude mcp add --scope user youtube --env YOUTUBE_API_KEY=your-key -- uv --directory C:\path\to\youtube_mcp run youtube-mcp
```

Check with `claude mcp list`.

## Development

| Check | Command |
|---|---|
| Tests (offline, default) | `uv run pytest` |
| Live smoke test (opt-in, needs `YOUTUBE_API_KEY` + network) | `uv run pytest -m live` |
| Lint | `uv run ruff check .` |
| Format check | `uv run ruff format --check .` |
| Typecheck | `uv run pyright` |

Tests drive the tools through FastMCP's in-memory client against a server built by
`create_server(store=..., session=..., data_api=..., clock=...)` with fake adapters
(`tests/fakes.py`) or the real Data API adapter over recorded HTTP responses (`tests/recorded/`).
Store is real SQLite in a temp dir. Never write to stdout in server code: it is the MCP channel;
log to stderr.
