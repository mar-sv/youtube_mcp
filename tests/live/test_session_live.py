"""Manual live smoke test of the real YouTube session adapter.

Opt-in and excluded from the default run. Needs a Firefox profile logged into YouTube
(YOUTUBE_MCP_FIREFOX_PROFILE, or the default profile) and network:
    uv run pytest -m live
"""

import os
from datetime import datetime, timedelta, timezone
from itertools import islice

import pytest

from youtube_mcp.session import FirefoxSession, HistoryEntry, SessionUnavailable

pytestmark = pytest.mark.live


def newest_history(count: int, now: datetime | None = None) -> list[HistoryEntry]:
    """The newest `count` Watch history entries, read with the clock `now`."""
    profile = os.environ.get("YOUTUBE_MCP_FIREFOX_PROFILE") or None
    session = FirefoxSession(profile, now=lambda: now) if now else FirefoxSession(profile)
    try:
        return list(islice(session.watch_history(), count))
    except SessionUnavailable as e:
        pytest.fail(str(e))


def test_reads_the_first_watch_history_page():
    entries = newest_history(20)

    assert entries, "Watch history is empty: is the Firefox session logged in?"
    for entry in entries:
        assert len(entry.id) == 11
        assert entry.title
        assert entry.url.startswith("https://www.youtube.com/")
    videos = [e for e in entries if not e.short]
    assert any(e.channel for e in videos), "No Watch history video has a channel"
    days = [e.watch_day for e in entries if e.watch_day]
    assert days, "No Watch day resolved from the day headers"
    today = datetime.now().astimezone().date()
    assert all(d <= today for d in days), days
    # Watch something first for a "Today"/"Yesterday" header to show up.
    assert entries[0].watch_day in (today, today - timedelta(days=1)), entries[0].watch_day


def test_watch_days_follow_the_requested_timezone():
    """A video watched more than a week ago sits under a dated header ("Dec 8"), which
    doesn't depend on our own clock. At UTC+14 and UTC-12 (26 hours apart) that date
    differs only if YouTube files the history in the timezone we send."""
    # Pages are full of Shorts: reach back past the relative headers (a week).
    ahead = newest_history(400, datetime.now(timezone(timedelta(hours=14))))
    behind = newest_history(400, datetime.now(timezone(timedelta(hours=-12))))

    dated = datetime.now(timezone(timedelta(hours=-12))).date() - timedelta(days=8)
    ahead_days = {e.id: e.watch_day for e in ahead if e.watch_day and e.watch_day < dated}
    moved = [
        e.id
        for e in behind
        if e.id in ahead_days and e.watch_day and e.watch_day < ahead_days[e.id]
    ]
    assert ahead_days, "No entry over a week old in the newest 400: watch history too short"
    assert moved, "Dated headers are the same at UTC+14 and UTC-12: timeZone ignored"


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
