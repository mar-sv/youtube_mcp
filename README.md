# youtube_mcp

MCP server (stdio by default, or Streamable HTTP for remote clients) that gives Claude your YouTube taste data and public video details,
so it can suggest what to watch next. All data stays on your machine; the Store is a SQLite
file at `~/.youtube_mcp/youtube_mcp.db`.

## Remote use (e.g. Claude phone app)

Set `YOUTUBE_MCP_HTTP_PORT` to serve Streamable HTTP on `127.0.0.1:<port>` instead of stdio, at
`YOUTUBE_MCP_HTTP_PATH` (default `/mcp`). Publish it with a tunnel (e.g. cloudflared) and list the
public hostname in `YOUTUBE_MCP_ALLOWED_HOSTS` (comma-separated); other Host headers are refused.
There is no other auth: make the path a long random secret, e.g. `/mcp-$(openssl rand -hex 24)`.

## Tools

| Tool | What it does |
|---|---|
| `get_taste_profile()` | Top channels and Themes (groups of videos about the same subject, across channels) from your Watch history and Liked videos, weighted towards recent viewing; Shorts and barely watched videos (10% or less) don't count. Each Theme lists sample videos with their IDs, e.g. for `get_up_next`. Call it first when asking for suggestions. |
| `search_youtube(query, include_seen=false, include_shorts=false, limit=10)` | YouTube search (Data API, 100 quota units per call). Seen videos and Shorts left out unless asked for. |
| `get_up_next(video, include_seen=false, include_shorts=false, limit=10)` | YouTube's personalised Up next list for a video. Falls back to a search for its title and channel (100 units) when Up next can't be read. |
| `get_home_feed(include_seen=false, include_shorts=false, limit=10)` | Your YouTube home feed, top first. Seen videos and Shorts left out unless asked for. |
| `get_video(id_or_url)` | Title, channel, tags, topics (YouTube's topic categories), description, duration, publish date, view count and URL for a video ID or watch / youtu.be / shorts URL. Cached locally; details cached before view counts were fetched show none until a `suggest_videos` call with `popular` fetches them again. |
| `search_history(query, limit=10)` | Search your Watch history (titles and channels) by keyword, then by meaning, Shorts included. Works offline from the Store. |
| `get_recent_watch_history(limit=10, offset=0, include_shorts=false)` | What you watched most recently, newest first, with each video's Watch day. One entry per video (its latest watch); Shorts hidden unless asked for; page back with `offset`. Works offline from the Store. |
| `get_liked(limit=10)` | Your Liked videos, most recently liked first, Shorts left out. Works offline from the Store. |
| `refresh()` | Fetch new Watch history entries and replace the stored Liked videos with the current ones now (videos no longer liked are dropped). Tools that read your Taste signals already do this when they are over an hour old. |
| `suggest_videos(request?, max_minutes?, searches?, familiarity?, max_age_days?, popular?)` | **Off by default**; set `YOUTUBE_MCP_SUGGESTIONS=1` in the server's `env` to turn it on. 10 Suggestions ranked by your taste and, with a Request (e.g. "nice running videos") or searches Claude makes from it, by fit to it, each with a reason (see below). |
| `give_feedback(kind, target, sentiment)` | **With `suggest_videos` only.** Saves Feedback you give in chat on a video, channel or subject, positive or negative (see below). Claude is told to call it only when you say it. |
| `undo_feedback(kind?, target?)` | **With `suggest_videos` only.** Undoes Feedback on a target, or the latest one; suggestions behave as before it. |

`search_youtube`, `get_up_next` and `get_home_feed` list each video's ID, title, channel,
duration, URL, publish date (`published_on`) and a short description: the first 200 characters
of its description without links, sponsor reads or channel promotion (empty if nothing is left).
Video details cached by a version before publish dates were fetched are fetched again when a
tool next needs that video (1 quota unit per 50), never all at once; if that fails, the cached
details serve without a date.

Your Watch history, Liked videos, home feed and Up next all come from your logged-in YouTube
session in Firefox (see `docs/adr/0001-firefox-cookies-as-history-source.md`). YouTube Music plays
are left out of the Watch history. Video details and searches use the YouTube Data API.
The Watch history is read from YouTube's internal history page (see
`docs/adr/0002-watch-history-from-internal-browse-api.md`), in English and in your computer's
current UTC offset, so Watch days are your local days.

- **Embedding model**: Themes and search by meaning use a small multilingual model
  (`paraphrase-multilingual-MiniLM-L12-v2`, ONNX via fastembed) that runs on your machine; nothing
  is sent anywhere. On first start it is downloaded once (~220 MB) to `~/.youtube_mcp/models`,
  then every Watch history entry and Liked video is embedded in the background (about a minute
  per few thousand videos on a laptop CPU). Meanwhile `get_taste_profile` says Themes are still
  being built and `search_history` matches keywords only. New videos are embedded after each
  refresh. With `YOUTUBE_API_KEY` set, each video's topics and tags are fetched first (1 quota
  unit per 50 videos, once per video) and embedded with its title and channel, which places
  videos with terse titles in the right Theme; without a key, only title and channel are used.
  If the model can't be loaded (e.g. no network on first start), Themes are reported as
  unavailable until the server restarts; everything else works.
- **First refresh** imports all the Watch history and Liked videos YouTube shows. With years of
  history this can take minutes, and it runs inside whichever call triggers it (usually the first
  `get_taste_profile`), so consider calling `refresh` once right after setup.
- **Upgrading** from a version that read the Watch history through yt-dlp: the first refresh
  re-reads the whole Watch history once and repairs the stored copy (channels, Watch days, missing
  Shorts, YouTube's order). Stored videos you since deleted on YouTube are kept, below the rest.
  If it fails, the next refresh tries again.
- **Later refreshes** stop after 20 videos in a row that are already stored (about one feed page),
  not at the first stored one: a rewatch puts an old video on top of the feed, above videos watched
  since the last refresh, and stopping there would lose them. Rewatched videos move to the top.
- `search_history` and `get_recent_watch_history` return `watched_on`, the **Watch day** of the latest watch (YouTube gives days, not
  times), or null when unknown. The taste profile's `last_seen` per channel is its latest Watch day.
- Each refresh replaces the stored Liked videos with the whole Liked videos feed, so unliked
  videos disappear.
- If an automatic refresh fails (for example an expired session), tools serve stored data with a
  notice and wait 5 minutes before trying again. `get_up_next` falls back to a search instead.

### `suggest_videos` (experimental)

Stays off until it beats YouTube's own order in a blind rating test
(`docs/adr/0005-rank-suggestions-in-the-server.md`). It gathers Candidates from your home feed
and from Up next of the 3 latest videos you watched most of (Watch progress 50% or more) and
from YouTube searches (100 Data API quota units each, below), read in parallel.
The call answers within about 30 seconds (only the one-time first import of the Watch history
takes longer): a Taste signal refresh still running after 10 seconds is left to finish while
stored data serves; a source that fails or hasn't answered by 25 seconds is
skipped; Candidates whose details are still missing at 30 seconds are left out; and if
embedding them isn't done by then, they come in YouTube's order. Each is named in the
`notice`; the call fails only when no source answers. Seen and Liked videos,
Shorts, and videos and channels given negative Feedback (below) are left out; with `max_minutes`, so are longer videos and those of unknown length.

Each Candidate is embedded like a Taste signal and scored by its similarity to the nearest
videos you watched most of or liked, recent ones counting more (Barely watched ones don't
count), plus small boosts for your top channels and for being listed by several sources.

Claude translates what you ask into the tool's inputs (the tool description tells it how):

- `request`: your own words. It is what the Suggestion log keeps.
- `searches`: up to 3 short YouTube queries made from your words; each is one YouTube search
  (100 quota units), and more than 3 is an error before any quota is spent. They replace the
  Request for searching and for judging fit. Without them, the Request itself is searched.
- `familiarity`: `usual` (default) ranks what is closest to what you watched first.
  `adjacent` ranks related videos (similarity 0.4 to 0.8 to the nearest video you watched most
  of or liked) above both near-duplicates (0.8 or more) and unrelated ones. `new` ranks
  unrelated ones first, then related ones, then near-duplicates, with no advantage for closeness
  or your top channels; it needs searches on subjects outside your Themes, since the home feed
  and Up next echo your taste. With `adjacent` and `new`, a Candidate's place in the search
  results also counts (up to 0.1), so the oddest one doesn't win. Reasons follow the mode:
  `new` never calls a Candidate close to a video you watched. Without vectors or taste these
  modes can't be applied, and a notice says so.
- `max_age_days`: passed to YouTube's search (`publishedAfter`) and applied to every other
  source once details are known. Videos of unknown publish date are left out, and the list is
  never filled with older ones: it can hold fewer than 10.
- `popular`: adds up to 0.1 by view count, log-scaled (10 million views or more get it all),
  so the biggest video doesn't always win. Without the embedding model (YouTube's order),
  Candidates are instead sorted by view count, fit first; views stop counting above
  `popular_views` (10 million), and ties fall back to YouTube's order. View counts come with
  the video details; details cached before view counts were fetched are fetched again only when a call with `popular`
  needs them (as for publish dates: never all at once, and a failed refetch serves the cache).

Candidates that fit come first, ordered by taste (or by the familiarity); the rest only fill
the list. A Candidate fits when, for one of the searches (or the Request), its similarity to
it plus a bonus for its place in that search's results (0.4 for the top result, falling to 0
at place 20) reaches 0.4: short queries match weakly by similarity alone. Without vectors, the
searched Candidates fit. With several searches, each one that has fitting Candidates has one
among the first 5: before anything else, each search not yet represented keeps its first
fitting Candidate whose channel has room among those kept, or, if none has, its first one
past the channel limit. If a search fails (quota used up, no key), it is named in the notice and
the other sources and searches still answer.

The list is varied: at most 2 per channel, at most 3 per Theme (no Theme limit with a
Request or searches), and 2 slots for channels you have never watched; a limit is lifted only
when 10 can't be filled otherwise. If the embedding model is unavailable, Candidates come in
YouTube's order (by view count first with `popular`), with a notice. The tool description tells
Claude to show about 5 and apply nuances (e.g. "no race recaps") itself. Every tunable number
is in `SuggestSettings` (`src/youtube_mcp/suggest.py`); the ranking itself (`suggest.rank`)
does no I/O, so scripts can rerun it on stored Candidates.

A video offered on 3 different days without being watched or given Feedback **rests**: it is
left out for 30 days from its last offer, then its count starts again. Several offers on one
local day (the zone Watch days are filed in) count as one. Resting is not a dislike: its channel
and similar videos are unaffected. Every Suggestion returned is logged in the Store (the
**Suggestion log**) with its Request (a call with searches but no `request` is logged with
no Request text), its place in the list and when it was offered; it stays
local, in `~/.youtube_mcp/`, and is what the after-launch report (below) reads.

**Feedback** is what you say in chat about a video, a channel or a subject ("never show this
channel", "less race recaps", "loved that one"). `give_feedback` saves it in the Store with
when it was given; nothing is inferred from what you watch or skip. Effects on
`suggest_videos`:

- Video, negative: never suggested again; very similar videos (similarity 0.75 or more) rank a
  bit lower.
- Channel, negative: none of its videos is suggested again. Channels are matched by the name the
  Store has (case ignored).
- Subject, negative: videos about it (similarity 0.5 or more) rank lower but still appear. It is
  ignored when the Request itself asks for that subject (Request similarity 0.5 or more).
- Positive: similar videos, or the channel's videos, rank a bit higher.

New Feedback on a target replaces the earlier one; `undo_feedback` takes it back, and the
earlier one, if any, applies again. A video given Feedback never rests (its offers count again
once the Feedback is undone). Feedback never changes the taste profile, the Watch history, Themes
or their vectors. Videos and subjects are embedded when saved; if the embedding model is
unavailable then, they are saved anyway, with a notice, and embedded by a later
`suggest_videos` call. Similarity effects apply only when the list is ranked by taste.

### Blind rating set (measuring `suggest_videos`)

Two scripts build the blind rating test of ADR 0005 and a third scores it. Everything they write stays in
`~/.youtube_mcp/rating_set/` (they refuse a folder inside the repo): it is personal data.

1. Write your Requests to `~/.youtube_mcp/rating_requests.txt`, one per line, e.g. 6 of
   them. A line holds the Request's words as you would say them (`-` alone for no
   Request), then optionally ` | ` and the other `suggest_videos` inputs, separated by
   `;`:

   | Input | Value |
   | --- | --- |
   | `search=<query>` | one YouTube search; repeat for more, at most 3, each at most 100 characters |
   | `familiarity=<f>` | `usual` (default), `adjacent` or `new` |
   | `max_age_days=<n>` | only videos published at most n days ago (1 to 36500) |
   | `popular` | prefer much-viewed videos; takes no value |
   | `max_minutes=<n>` | only videos at most n minutes long (n ≥ 1) |

   Blank lines and `#` lines are ignored. The words can't hold `|` and are at most 200
   characters. Invented examples:

   ```
   # words only: one search for them
   cozy rainy day cooking videos
   # no Request: the home feed is the baseline
   -
   # searches replace the words for searching and fit
   short recent clips about kite surfing | search=kite surfing; search=kitesurf tricks; max_age_days=14; max_minutes=10
   # no Request words, but inputs
   - | search=woodworking; familiarity=new; popular
   ```

   A bad line (unknown input, wrong value, a line asking the same as another) stops the
   script before any quota is spent, naming the line number and the problem but none of
   its text.
2. Collect: `uv run python -m scripts.collect_rating_set`. It first prints the quota it
   will use: 100 units per YouTube search, plus 1 per 50 Candidates whose details aren't
   cached. For each Request it gathers Candidates exactly as `suggest_videos` does with
   those inputs (home feed, Up next, a YouTube search for each `search`, else one for the
   words; the maximum age and length applied to every source; Seen and Liked videos,
   Shorts, resting videos and those hidden by Feedback left out) and keeps about 20:
   YouTube's own top 5, the current ranking's picks, then random others. YouTube's own
   order is that of the same searches, within the same limits; with several searches,
   their results taken in turns; without searches or words, the home feed's. It stores
   the inputs (searches with their vectors) and the Candidates' details,
   sources and vectors in `set.json`, and a frozen copy of the Store as
   `store-<token>.db`, named in `set.json`. The live Store is only read, through a
   read-only connection, so the server can keep running; collecting logs no Suggestion.
   It needs the logged-in Firefox profile, `YOUTUBE_API_KEY` and the embedding model, as
   the server does. An existing set is never replaced unless you pass `--overwrite`; then
   the old set, its frozen Store and its Ratings are moved to a `backup-<time>/` folder
   inside the set folder (the script prints which), and a failed run leaves the old set
   as it was. It names Requests by id (`r1`, `r2`, ...) only, in its progress and its
   errors: their text, the gathering notices and logged warnings (which can name watched
   videos) are printed only with `--show-text`; without it, only the number of warnings
   is. Options: `--requests`, `--store`, `--out`,
   `--per-request`, `--baseline`, `--show-text`.
3. Rate: `uv run python -m scripts.rate --port 8765`, then open the printed URL
   (`http://127.0.0.1:8765/`). Each page shows a Request's words (never its other
   inputs), then one Candidate's thumbnail,
   title, channel, length and short description, never where it came from, in a shuffled
   order. Answer with a tap or keys 1-4 (would watch / wouldn't, new to me / knew it);
   ← and → move between items. Each answer is saved at once to `ratings.json`; stop
   whenever you like (Ctrl+C), and the next start continues where you stopped, in the same
   order. To change an answer, go back to it and answer again. The page listens on
   127.0.0.1 only; without `--port` it picks a free port. `ratings.json` names the set it
   rates: Ratings of another set (or naming none) are refused and left as they are, and a
   page left running while `--overwrite` replaced its set saves nothing more; restart it.

4. Replay: `uv run python -m scripts.replay`. Offline and without quota, it reruns the
   server's ranking (`suggest.rank`, with the Taste of the frozen Store and each Request's
   stored inputs) on each Request's Candidates and counts Finds (would watch, didn't
   know) in its top 5, against YouTube's top 5 as collected (the baseline column says
   `home feed`, `YouTube search` or `YouTube searches`). The Feedback in effect when the
   set was collected applies as in the server (hidden videos and channels left out, the
   rest moving similar Candidates, with the server's `feedback_*` settings, not tuned);
   Feedback that has no stored vector can't be embedded offline and is reported as not
   applied. It refuses a set whose frozen Store is missing or holds no vectors of the
   set's model, rather than falling back to YouTube's order. For each Request the settings are
   tuned on the other Requests only, then tested on it: the most Finds over those, then
   the fewest unrated picks, then the earliest in a fixed grid that starts at the server's
   settings (729 combinations of `favourite_channel_boost` 0/0.05/0.1, `source_boost`
   0/0.03/0.06, `neighbours` 1/5/20, `recency_half_life` 100/250/1000, `request_fit`
   0.3/0.4/0.5, `search_fit` 0.2/0.4/0.6). Variety limits are those of the server: a
   top 5 is the first 5 `rank` returns. Settings only some Requests' inputs use
   (`near_duplicate_similarity`, `related_similarity`, `search_place_boost`,
   `popular_boost`, `popular_views`, `searches_in_top`) stay at the server's values and
   the report says so: a held-out Request may be the only one using them, so tuning them
   on the others would mean nothing. It prints Finds per Request with the settings it
   was tested with, the total, the verdict and the settings tuned on all Requests. PASS
   takes at least 5 more Finds than YouTube's order over the 30 held-out picks.
   **Limit:** the set holds only YouTube's top 5, the ranking's picks at collection and a
   random sample, so other settings are scored only within that pool. Candidates in a
   top 5 without a Rating are listed (as items of the rating page), never counted as
   Finds or misses: the verdict is PASS or FAIL only if it holds however they are rated,
   else UNDECIDED. **One rating session is weak evidence:** it can stop a bad ranking, not
   prove a good one. The settings tuned on all Requests are 729 combinations fitted to
   about 30 picks, so they mostly fit noise: not a recommendation to adopt. Same set,
   same result. It prints no Request or title unless you pass
   `--show-text`. Exit status 0 only on PASS.

From your phone or laptop when the scripts run on another machine (e.g. the VM), use an
SSH tunnel instead of opening the port: `ssh -L 8765:127.0.0.1:8765 user@vm`, start
`uv run python -m scripts.rate --port 8765` there, and open `http://localhost:8765/`
locally. On a phone, an SSH client with port forwarding (e.g. Termius) does the same.

### After-launch report on Suggestions

`uv run python -m scripts.suggestion_report` reports what happened to the Suggestions
`suggest_videos` logged: counts of three groups, never a combined score, since not watching
a Suggestion says nothing about it. Each video counts once, however often it was offered,
in exactly one group:

- **Watched**: Watch progress at least 50% on a Watch day 0-14 days after the day of one of
  its offers. Watch days have no time of day, so a watch on the day of an offer counts as
  after it (Seen videos are never suggested, so a watch recorded before the offer would have
  kept it out). The Store keeps only a video's latest watch: a rewatch after the window, or a
  later partial rewatch that lowers its progress, replaces a watch inside it, and the video
  counts as unknown.
- **Negative Feedback**: negative Feedback on the video or its channel, given after its
  first offer and still in effect (undone Feedback doesn't count). A video both watched and
  given negative Feedback counts here only: Feedback is what you said about it, a watch only
  says it was played. Negative Feedback on a subject isn't counted: a subject can't be tied
  to one video.
- **Unknown**: neither, and its last offer at least 14 days ago.
- **Still open**: neither yet, and its last offer less than 14 days ago; listed apart, with
  the days left, and not counted in the groups above.

Offer days are taken in the zone the server files Watch days in: your local zone with a
whole-hour UTC offset, else UTC. It prints video ids but no titles, channels or Requests
unless you pass `--titles`; `--list` lists every group's videos, not just the open ones.
`--now` (ISO time) fixes the report's time: offers, Feedback and Watch days after it are
ignored, and watches are as of the Store's last refresh. `--store` names the Store read.
The Store is only read, through a read-only connection, never written or migrated, so the
server can keep running; a Store from a different version is refused with a message.

### Known limitations

- Incremental refresh stops after 20 consecutive already-stored entries. If, between two
  refreshes, you watch something new and then rewatch 20 or more stored videos, the new videos
  below them are missed.
- A YouTube layout change makes the Watch history unreadable until youtube_mcp's parser is fixed:
  `refresh` fails with a message, and the other tools serve stored data with a notice.
- Watch days use your current whole-hour UTC offset; with a half-hour offset (e.g. India) they are
  UTC days. Videos watched before a daylight-saving change can land on the neighbouring day.
- Shorts from YouTube's Shorts shelf in the Watch history have no channel.
- Live tests against YouTube are opt-in (`uv run pytest -m live`); the default suite runs offline.

## Setup

Needs [uv](https://docs.astral.sh/uv/). Clone the repo, then `uv sync`.

### Create a YouTube Data API key

1. Open the [Google Cloud console](https://console.cloud.google.com/) and create (or pick) a project. No billing is needed.
2. **APIs & Services → Library** → search "YouTube Data API v3" → **Enable**.
3. **APIs & Services → Credentials → Create credentials → API key**.
4. Optional but recommended: **Edit API key → API restrictions → Restrict key → YouTube Data API v3**.
5. Put the key in the server's `env` as `YOUTUBE_API_KEY` (below). The free quota is 10,000 units/day; video details cost 1 unit per 50 videos and are cached; each search costs 100 units (`search_youtube`, and `get_up_next` when it falls back to search).

### Set up Firefox (for your Watch history, Liked videos, home feed and Up next)

1. Install [Firefox](https://www.firefox.com/). A dedicated profile is recommended
   (`about:profiles` → **Create a New Profile**), but the default profile works too.
2. In that profile, open youtube.com and log in once.
3. Keep cookies when Firefox closes: **Settings → Privacy & Security → Cookies and Site Data**,
   make sure **Delete cookies and site data when Firefox is closed** is off (or add an exception
   for `https://www.youtube.com` and `https://accounts.google.com`).
4. Optional: to use a profile other than the default, set `YOUTUBE_MCP_FIREFOX_PROFILE` in the
   server's `env` to the profile's name or folder path (as shown in `about:profiles`).

If a tool says to "open Firefox and visit YouTube", the session has expired: open that profile,
visit youtube.com (log in again if asked), then retry. Stored Watch history and Liked videos keep
working meanwhile (`search_history`, `get_recent_watch_history`, `get_liked`, `get_taste_profile`); `get_home_feed` needs the
session, and `get_up_next` falls back to search.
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
| Live smoke tests (opt-in, need `YOUTUBE_API_KEY`, a logged-in Firefox profile and network; the embedder test downloads the model once) | `uv run pytest -m live` |
| Lint | `uv run ruff check .` |
| Format check | `uv run ruff format --check .` |
| Typecheck | `uv run pyright` |

Tests drive the tools through FastMCP's in-memory client against a server built by
`create_server(store=..., session=..., data_api=..., clock=...)` with fake adapters
(`tests/fakes.py`), or the real adapters over recorded responses (`tests/recorded/`): HTTP for the
Data API, yt-dlp feed entries for the session.
Store is real SQLite in a temp dir. Never write to stdout in server code: it is the MCP channel;
log to stderr.
