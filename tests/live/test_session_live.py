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


def test_reads_the_top_of_the_home_feed():
    session = FirefoxSession(os.environ.get("YOUTUBE_MCP_FIREFOX_PROFILE") or None)

    try:
        entries = list(islice(session.home_feed(), 5))
    except SessionUnavailable as e:
        pytest.fail(str(e))

    assert entries, "Home feed is empty: is the Firefox session logged in?"
    for entry in entries:
        assert len(entry.id) == 11
        assert entry.title
        # Watch or /shorts/ links: get_home_feed tells Shorts apart by link and duration.
        assert entry.url in (
            f"https://www.youtube.com/watch?v={entry.id}",
            f"https://www.youtube.com/shorts/{entry.id}",
        ), entry.url
    assert any(e.duration_seconds for e in entries), "No home feed entry has a duration"


def test_home_feed_raw_entries_have_the_shape_the_adapter_relies_on():
    """Checks hand-written tests/recorded/home_entries.json against the real ':ytrec' feed."""
    session = FirefoxSession(os.environ.get("YOUTUBE_MCP_FIREFOX_PROFILE") or None)

    raw = list(islice(session._feed(":ytrec", check_login=True), 20))  # pyright: ignore[reportPrivateUsage]

    videos = [r for r in raw if r.get("ie_key") == "Youtube"]
    assert videos, f"No 'Youtube' ie_key entries; ie_keys seen: {[r.get('ie_key') for r in raw]}"
    for r in videos:
        assert r.get("_type") == "url"
        assert len(r["id"]) == 11
        assert r.get("title")
        assert r.get("url", "").startswith("https://www.youtube.com/"), r.get("url")
    assert any(r.get("duration") for r in videos), "No raw home feed entry has a duration"
