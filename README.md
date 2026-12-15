# youtube_mcp

Local MCP server (stdio) that gives Claude your YouTube taste data and public video details,
so it can suggest what to watch next. All data stays on your machine; the Store is a SQLite
file at `~/.youtube_mcp/youtube_mcp.db`.

## Tools

| Tool | What it does |
|---|---|
| `get_video(id_or_url)` | Title, channel, tags, description, duration and URL for a video ID or watch / youtu.be / shorts URL. Cached locally. |
| `search_history(query, limit=10)` | Keyword search over your Watch history (titles and channels). Works offline from the Store. |
| `refresh()` | Fetch new Watch history entries now. Tools that read your history already do this when it is over an hour old. |

Your Watch history comes from your logged-in YouTube session in Firefox (see
`docs/adr/0001-firefox-cookies-as-history-source.md`). YouTube Music plays are left out.

- **First refresh** imports all the history YouTube shows. With years of history this can take
  minutes, and it runs inside whichever call triggers it (usually the first `search_history`), so
  consider calling `refresh` once right after setup.
- **Later refreshes** stop after 20 videos in a row that are already stored (about one feed page),
  not at the first stored one: a rewatch puts an old video on top of the feed, above videos watched
  since the last refresh, and stopping there would lose them. Rewatched videos move to the top.
- `watched_at` is when a refresh first saw the entry (or saw it rewatched); YouTube's feed carries
  no watch time, so everything from the first import shares the import time.
- If an automatic refresh fails (for example an expired session), tools serve stored data with a
  notice and wait 5 minutes before trying again.

## Setup

Needs [uv](https://docs.astral.sh/uv/). Clone the repo, then `uv sync`.

### Create a YouTube Data API key

1. Open the [Google Cloud console](https://console.cloud.google.com/) and create (or pick) a project. No billing is needed.
2. **APIs & Services → Library** → search "YouTube Data API v3" → **Enable**.
3. **APIs & Services → Credentials → Create credentials → API key**.
4. Optional but recommended: **Edit API key → API restrictions → Restrict key → YouTube Data API v3**.
5. Put the key in the server's `env` as `YOUTUBE_API_KEY` (below). The free quota is 10,000 units/day; video details cost 1 unit per 50 videos and are cached.

### Set up Firefox (for your Watch history)

1. Install [Firefox](https://www.firefox.com/). A dedicated profile is recommended
   (`about:profiles` → **Create a New Profile**), but the default profile works too.
2. In that profile, open youtube.com and log in once.
3. Keep cookies when Firefox closes: **Settings → Privacy & Security → Cookies and Site Data**,
   make sure **Delete cookies and site data when Firefox is closed** is off (or add an exception
   for `https://www.youtube.com` and `https://accounts.google.com`).
4. Optional: to use a profile other than the default, set `YOUTUBE_MCP_FIREFOX_PROFILE` in the
   server's `env` to the profile's name or folder path (as shown in `about:profiles`).

If a tool says to "open Firefox and visit YouTube", the session has expired: open that profile,
visit youtube.com (log in again if asked), then retry. Stored history keeps working meanwhile.
If it says it "could not read YouTube cookies", Firefox or the profile wasn't found: check
`YOUTUBE_MCP_FIREFOX_PROFILE`.

### Register in Claude Desktop

Edit `claude_desktop_config.json` (Windows: `%APPDATA%\Claude\claude_desktop_config.json`, macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`), then restart Claude Desktop:

```json
{
  "mcpServers": {
    "youtube": {
      "command": "uv",
      "args": ["--directory", "C:\\path\\to\\youtube_mcp", "run", "youtube-mcp"],
      "env": {
        "YOUTUBE_API_KEY": "your-key",
        "YOUTUBE_MCP_FIREFOX_PROFILE": "optional-profile-name"
      }
    }
  }
}
```

### Register in Claude Code

```sh
claude mcp add --scope user youtube --env YOUTUBE_API_KEY=your-key --env YOUTUBE_MCP_FIREFOX_PROFILE=optional-profile-name -- uv --directory C:\path\to\youtube_mcp run youtube-mcp
```

Leave out `YOUTUBE_MCP_FIREFOX_PROFILE` to use the default Firefox profile. Check with `claude mcp list`.

## Development

| Check | Command |
|---|---|
| Tests (offline, default) | `uv run pytest` |
| Live smoke tests (opt-in, need `YOUTUBE_API_KEY`, a logged-in Firefox profile and network) | `uv run pytest -m live` |
| Lint | `uv run ruff check .` |
| Format check | `uv run ruff format --check .` |
| Typecheck | `uv run pyright` |

Tests drive the tools through FastMCP's in-memory client against a server built by
`create_server(store=..., session=..., data_api=..., clock=...)` with fake adapters
(`tests/fakes.py`), or the real adapters over recorded responses (`tests/recorded/`): HTTP for the
Data API, yt-dlp feed entries for the session.
Store is real SQLite in a temp dir. Never write to stdout in server code: it is the MCP channel;
log to stderr.
