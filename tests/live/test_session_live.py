"""Manual live smoke test of the real YouTube session adapter.

Opt-in and excluded from the default run. Needs a Firefox profile logged into YouTube
(YOUTUBE_MCP_FIREFOX_PROFILE, or the default profile) and network:
    uv run pytest -m live
"""

import os
from itertools import islice

import pytest

from youtube_mcp.session import FirefoxSession, SessionUnavailable

pytestmark = pytest.mark.live


def test_reads_the_newest_watch_history_entries():
    session = FirefoxSession(os.environ.get("YOUTUBE_MCP_FIREFOX_PROFILE") or None)

    try:
        entries = list(islice(session.watch_history(), 5))
    except SessionUnavailable as e:
        pytest.fail(str(e))

    assert entries, "Watch history is empty: is the Firefox session logged in?"
    for entry in entries:
        assert len(entry.id) == 11
        assert entry.title
        assert entry.url.startswith("https://www.youtube.com/")


def test_reads_the_newest_liked_videos():
    session = FirefoxSession(os.environ.get("YOUTUBE_MCP_FIREFOX_PROFILE") or None)

    try:
        entries = list(islice(session.liked_videos(), 5))
    except SessionUnavailable as e:
        pytest.fail(str(e))

    assert entries, "No Liked videos: is the Firefox session logged in, with something liked?"
    for entry in entries:
        assert len(entry.id) == 11
        assert entry.title
        assert entry.url.startswith("https://www.youtube.com/")


def test_reads_up_next_from_the_internal_endpoint():
    session = FirefoxSession(os.environ.get("YOUTUBE_MCP_FIREFOX_PROFILE") or None)

    try:
        entries = session.up_next("dQw4w9WgXcQ")
    except SessionUnavailable as e:
        pytest.fail(str(e))

    assert entries, "Up next is empty"
    for entry in entries:
        assert len(entry.id) == 11
