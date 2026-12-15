"""refresh and search_history through the MCP interface, backed by the real session
adapter reading recorded yt-dlp feed entries instead of YouTube."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from yt_dlp.cookies import CookieLoadError
from yt_dlp.utils import DownloadError, ExtractorError

from tests.conftest import MakeServer
from youtube_mcp.session import FirefoxSession

RECORDED = Path(__file__).parent / "recorded"


def replay(name: str, feeds: list[str]):
    entries = json.loads((RECORDED / name).read_text(encoding="utf-8"))

    def extract(feed: str) -> Iterator[dict[str, Any]]:
        feeds.append(feed)
        yield from entries

    return extract


def failing(error: Exception):
    def extract(feed: str) -> Iterator[dict[str, Any]]:
        raise error
        yield {}

    return extract


async def test_imports_recorded_history_feed(make_server: MakeServer):
    feeds: list[str] = []
    session = FirefoxSession(extract=replay("history_entries.json", feeds))

    async with Client(make_server(session_=session)) as c:
        result = await c.call_tool("refresh", {})
        rust = await c.call_tool("search_history", {"query": "gjengset"})
        short = await c.call_tool("search_history", {"query": "shortest"})
        music = await c.call_tool("search_history", {"query": "bohemian"})

    assert feeds == [":ythis"]
    assert result.structured_content == {"watch_history_added": 3, "watch_history_total": 3}
    assert rust.structured_content is not None
    assert rust.structured_content["items"] == [
        {
            "id": "8KkKuTCFvzI",
            "title": "Crust of Rust: async/await",
            "channel": "Jon Gjengset",
            "url": "https://www.youtube.com/watch?v=8KkKuTCFvzI",
            "watched_at": "2026-01-01T00:00:00Z",
        }
    ]
    assert short.structured_content is not None
    (item,) = short.structured_content["items"]
    assert item["url"] == "https://www.youtube.com/shorts/tPEE9ZwTmy0"
    assert item["channel"] == ""
    assert music.structured_content is not None
    assert music.structured_content["items"] == []


@pytest.mark.parametrize(
    "error",
    [
        DownloadError(
            "ERROR: [youtube:history] :ythis: Login details are needed to download this "
            "content. Use --cookies-from-browser or --cookies for the authentication."
        ),
        ExtractorError("Sign in to confirm you're not a bot", expected=True),
        CookieLoadError("failed to load cookies"),
    ],
)
async def test_session_errors_become_open_firefox_hint(make_server: MakeServer, error: Exception):
    session = FirefoxSession(extract=failing(error))

    async with Client(make_server(session_=session)) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})


async def test_other_yt_dlp_errors_are_masked(make_server: MakeServer):
    session = FirefoxSession(extract=failing(DownloadError("ERROR: HTTP Error 500: secret")))

    async with Client(make_server(session_=session)) as c:
        with pytest.raises(ToolError) as raised:
            await c.call_tool("refresh", {})

    assert "secret" not in str(raised.value)
    assert "Firefox" not in str(raised.value)
