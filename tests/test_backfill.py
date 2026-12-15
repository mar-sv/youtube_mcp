"""One-time Watch history backfill through the MCP interface (#13).

A Store from before the raw Watch history source has blank channels, no Watch days and no
Shorts. The first refresh re-reads the whole feed and repairs it.
"""

import sqlite3
from datetime import date
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeSession, entry
from tests.test_history import NO_LIKES, PREVIOUS_SCHEMA
from youtube_mcp.store import Store

DAY1 = date(2025, 12, 30)
DAY2 = date(2025, 12, 31)


def legacy_store(path: Path, ids: list[str]) -> None:
    """A Store from the previous version holding `ids` (newest first), with blank
    channels, last refreshed a day before the test clock (so stale)."""
    db = sqlite3.connect(path)
    with db:
        db.executescript(PREVIOUS_SCHEMA)
        db.executemany(
            "INSERT INTO watch_history VALUES (?, ?, ?, '', ?, 600, '2025-06-01T00:00:00+00:00')",
            [
                (len(ids) - n, i, f"Talk {i}", f"https://www.youtube.com/watch?v={i}")
                for n, i in enumerate(ids)
            ],
        )
        db.execute("INSERT INTO watch_history_fts (watch_history_fts) VALUES ('rebuild')")
        db.execute(
            "INSERT INTO refreshes VALUES "
            "('watch_history', '2025-12-31T00:00:00+00:00'), "
            "('liked_videos', '2025-12-31T00:00:00+00:00')"
        )
    db.close()


def stored(tmp_path: Path) -> list[tuple[str, str, str | None]]:
    """The stored Watch history, newest first: (id, channel, Watch day)."""
    watched = Store(tmp_path / "youtube_mcp.db").all_watched()
    return [(w.id, w.channel, w.watched_on and w.watched_on.isoformat()) for w in watched]


async def test_first_refresh_fills_channels_days_and_shorts_in_feed_order(
    make_server: MakeServer, session: FakeSession, tmp_path: Path
):
    legacy_store(tmp_path / "youtube_mcp.db", ["aaaaaaaaaaa", "bbbbbbbbbbb", "ccccccccccc"])
    # The feed's order differs from the stored one, and holds a Short yt-dlp dropped.
    session.watch(
        entry("bbbbbbbbbbb", "Talk bbbbbbbbbbb", "Chan B", watch_day=DAY2),
        entry("shortvideo1", "A short", "Chan S", watch_day=DAY2, short=True),
        entry("aaaaaaaaaaa", "Talk aaaaaaaaaaa", "Chan A", watch_day=DAY1),
        entry("ccccccccccc", "Talk ccccccccccc", "Chan C", watch_day=DAY1),
    )
    async with Client(make_server()) as c:
        result = await c.call_tool("refresh", {})

    assert result.structured_content == {
        "watch_history_added": 1,
        "watch_history_total": 4,
        **NO_LIKES,
    }
    assert stored(tmp_path) == [
        ("bbbbbbbbbbb", "Chan B", "2025-12-31"),
        ("shortvideo1", "Chan S", "2025-12-31"),
        ("aaaaaaaaaaa", "Chan A", "2025-12-30"),
        ("ccccccccccc", "Chan C", "2025-12-30"),
    ]


async def test_first_refresh_reads_past_a_run_of_stored_entries(
    make_server: MakeServer, session: FakeSession, tmp_path: Path
):
    old = [f"old{n:08d}" for n in range(30)]
    legacy_store(tmp_path / "youtube_mcp.db", old)
    session.watch(
        *(entry(i, f"Talk {i}", "Chan", watch_day=DAY1) for i in old[:25]),
        entry("shortvideo1", "A short", "Chan S", watch_day=DAY1, short=True),
        *(entry(i, f"Talk {i}", "Chan", watch_day=DAY1) for i in old[25:]),
    )
    async with Client(make_server()) as c:
        result = await c.call_tool("refresh", {})

    assert session.entries_read == 31
    assert result.structured_content == {
        "watch_history_added": 1,
        "watch_history_total": 31,
        **NO_LIKES,
    }
    assert stored(tmp_path) == [
        *((i, "Chan", "2025-12-30") for i in old[:25]),
        ("shortvideo1", "Chan S", "2025-12-30"),
        *((i, "Chan", "2025-12-30") for i in old[25:]),
    ]


async def test_stored_entries_missing_from_the_feed_stay_below_it_in_their_old_order(
    make_server: MakeServer, session: FakeSession, tmp_path: Path
):
    legacy_store(
        tmp_path / "youtube_mcp.db",
        ["deleted0001", "aaaaaaaaaaa", "deleted0002", "bbbbbbbbbbb", "deleted0003"],
    )
    session.watch(
        entry("bbbbbbbbbbb", "Talk bbbbbbbbbbb", "Chan B", watch_day=DAY2),
        entry("aaaaaaaaaaa", "Talk aaaaaaaaaaa", "Chan A", watch_day=DAY1),
    )
    async with Client(make_server()) as c:
        result = await c.call_tool("refresh", {})

    assert result.structured_content == {
        "watch_history_added": 0,
        "watch_history_total": 5,
        **NO_LIKES,
    }
    assert stored(tmp_path) == [
        ("bbbbbbbbbbb", "Chan B", "2025-12-31"),
        ("aaaaaaaaaaa", "Chan A", "2025-12-30"),
        ("deleted0001", "", None),
        ("deleted0002", "", None),
        ("deleted0003", "", None),
    ]


async def test_refreshes_after_the_backfill_stop_early_again(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, tmp_path: Path
):
    old = [f"old{n:08d}" for n in range(30)]
    legacy_store(tmp_path / "youtube_mcp.db", old)
    session.watch(*(entry(i, f"Talk {i}", "Chan", watch_day=DAY1) for i in old))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        clock.advance(minutes=5)
        session.watch(entry("newvideo001", "New talk", "Chan", watch_day=DAY2))
        session.entries_read = 0
        second = await c.call_tool("refresh", {})
    # The backfill survives a restart.
    async with Client(make_server()) as c:
        session.entries_read = 0
        third = await c.call_tool("refresh", {})

    assert second.structured_content == {
        "watch_history_added": 1,
        "watch_history_total": 31,
        **NO_LIKES,
    }
    assert third.structured_content == {
        "watch_history_added": 0,
        "watch_history_total": 31,
        **NO_LIKES,
    }
    assert session.entries_read == 20


async def test_failed_backfill_leaves_stored_data_and_is_retried(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, tmp_path: Path
):
    legacy_store(tmp_path / "youtube_mcp.db", ["aaaaaaaaaaa", "bbbbbbbbbbb"])
    session.watch(
        entry("newvideo001", "Talk new", "Chan N", watch_day=DAY2),
        entry("aaaaaaaaaaa", "Talk aaaaaaaaaaa", "Chan A", watch_day=DAY1),
        entry("bbbbbbbbbbb", "Talk bbbbbbbbbbb", "Chan B", watch_day=DAY1),
    )
    session.history_fails_after = 2  # the session drops out mid-feed
    before = stored(tmp_path)
    async with Client(make_server()) as c:
        failed = await c.call_tool("search_history", {"query": "talk"})
        assert stored(tmp_path) == before
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})
        assert stored(tmp_path) == before
        session.history_fails_after = None
        clock.advance(minutes=6)
        retried = await c.call_tool("search_history", {"query": "talk"})

    assert failed.structured_content is not None
    assert "open Firefox and visit YouTube" in failed.structured_content["notice"]
    assert retried.structured_content is not None
    assert retried.structured_content["notice"] is None
    assert stored(tmp_path) == [
        ("newvideo001", "Chan N", "2025-12-31"),
        ("aaaaaaaaaaa", "Chan A", "2025-12-30"),
        ("bbbbbbbbbbb", "Chan B", "2025-12-30"),
    ]


async def test_entry_the_backfill_left_without_a_watch_day_takes_one_when_the_feed_gives_it(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, tmp_path: Path
):
    """`_later_day` treats a stored entry with no Watch day as rewatched when the feed
    gives one. After the backfill only entries under an unparsed day header lack one, so
    this re-records just those (and what is above them), once."""
    old = [f"old{n:08d}" for n in range(25)]
    session.watch(
        entry("aaaaaaaaaaa", "Talk alpha", "Chan A"),  # under an unparsed day header
        *(entry(i, f"Talk {i}", "Chan", watch_day=DAY1) for i in old),
    )
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        clock.advance(minutes=5)
        session.history[0] = entry("aaaaaaaaaaa", "Talk alpha", "Chan A", watch_day=DAY2)
        second = await c.call_tool("refresh", {})

    assert second.structured_content == {
        "watch_history_added": 0,
        "watch_history_total": 26,
        **NO_LIKES,
    }
    assert stored(tmp_path)[:2] == [
        ("aaaaaaaaaaa", "Chan A", "2025-12-31"),
        ("old00000000", "Chan", "2025-12-30"),
    ]


async def test_backfill_from_a_cleared_history_keeps_stored_entries_and_completes(
    make_server: MakeServer, session: FakeSession, tmp_path: Path, clock: FakeClock
):
    """A cleared Watch history on YouTube reads as an empty feed: not an expired session."""
    legacy_store(tmp_path / "youtube_mcp.db", ["aaaaaaaaaaa", "bbbbbbbbbbb"])
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})

    assert [i for i, _, _ in stored(tmp_path)] == ["aaaaaaaaaaa", "bbbbbbbbbbb"]
    assert Store(tmp_path / "youtube_mcp.db").watch_history_backfilled()


async def test_backfill_keeps_a_stored_channel_the_feed_entry_lacks(
    make_server: MakeServer, session: FakeSession, tmp_path: Path
):
    """Shorts shelf items name no channel; the backfill must not blank a known one."""
    path = tmp_path / "youtube_mcp.db"
    legacy_store(path, ["shortvideo1"])
    db = sqlite3.connect(path)
    with db:
        db.execute("UPDATE watch_history SET channel = 'Chan S'")
        db.execute("INSERT INTO watch_history_fts (watch_history_fts) VALUES ('rebuild')")
    db.close()
    session.watch(entry("shortvideo1", "A short", "", watch_day=DAY2, short=True))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})

    assert stored(tmp_path) == [("shortvideo1", "Chan S", DAY2.isoformat())]
