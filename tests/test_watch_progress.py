"""Watch progress (#17) through the MCP interface: stored per Watch history entry, shown by
the history tools, and barely-watched videos hidden from recent history by default."""

import sqlite3
from pathlib import Path

from fastmcp import Client

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeSession, entry
from tests.test_backfill import legacy_store
from youtube_mcp.store import Store


async def call(c: Client, tool: str, **args: object) -> dict:
    result = await c.call_tool(tool, args)
    assert result.structured_content is not None
    return result.structured_content


async def test_history_tools_show_watched_percent(make_server: MakeServer, session: FakeSession):
    session.watch(
        entry("aaaaaaaaaaa", "Rust talk", watched_percent=64),
        entry("bbbbbbbbbbb", "Rust stream"),
    )
    async with Client(make_server()) as c:
        recent = await call(c, "get_recent_watch_history")
        found = await call(c, "search_history", query="rust")

    assert {i["id"]: i["watched_percent"] for i in recent["items"]} == {
        "aaaaaaaaaaa": 64,
        "bbbbbbbbbbb": None,
    }
    assert {i["id"]: i["watched_percent"] for i in found["items"]} == {
        "aaaaaaaaaaa": 64,
        "bbbbbbbbbbb": None,
    }


async def test_recent_history_hides_videos_watched_ten_percent_or_less_by_default(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("aaaaaaaaaaa", "Talk alpha", watched_percent=11),
        entry("bbbbbbbbbbb", "Talk beta", watched_percent=10),
        entry("ccccccccccc", "Talk gamma"),  # unknown progress: kept
        entry("ddddddddddd", "Talk delta", watched_percent=3),
        entry("eeeeeeeeeee", "Talk epsilon", watched_percent=100),
    )
    async with Client(make_server()) as c:
        first = await call(c, "get_recent_watch_history", limit=2)
        second = await call(c, "get_recent_watch_history", limit=2, offset=2)
        everything = await call(c, "get_recent_watch_history", include_barely_watched=True)

    assert [i["id"] for i in first["items"]] == ["aaaaaaaaaaa", "ccccccccccc"]
    assert first["hint"] and "offset=2" in first["hint"]
    assert [i["id"] for i in second["items"]] == ["eeeeeeeeeee"]
    assert second["hint"] is None
    assert [i["id"] for i in everything["items"]] == [
        "aaaaaaaaaaa",
        "bbbbbbbbbbb",
        "ccccccccccc",
        "ddddddddddd",
        "eeeeeeeeeee",
    ]


async def test_search_history_still_finds_barely_watched_videos(
    make_server: MakeServer, session: FakeSession
):
    session.watch(entry("aaaaaaaaaaa", "Sourdough basics", watched_percent=10))
    async with Client(make_server()) as c:
        found = await call(c, "search_history", query="sourdough")

    assert [i["id"] for i in found["items"]] == ["aaaaaaaaaaa"]


async def test_refresh_updates_progress_of_a_resumed_video_that_did_not_move(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(
        entry("aaaaaaaaaaa", "Long talk", watched_percent=10),
        entry("bbbbbbbbbbb", "Older talk", watched_percent=50),
    )
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        # Resumed the newest video: it stays on top, same day, further along.
        session.history[0] = entry("aaaaaaaaaaa", "Long talk", watched_percent=80)
        clock.advance(minutes=5)
        result = await call(c, "refresh")
        recent = await call(c, "get_recent_watch_history")

    assert result["watch_history_added"] == 0
    assert {i["id"]: i["watched_percent"] for i in recent["items"]} == {
        "aaaaaaaaaaa": 80,
        "bbbbbbbbbbb": 50,
    }


async def test_a_feed_entry_without_progress_keeps_the_stored_progress(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(entry("aaaaaaaaaaa", "Talk", watched_percent=40))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        session.history[0] = entry("aaaaaaaaaaa", "Talk")
        clock.advance(minutes=5)
        await c.call_tool("refresh", {})
        recent = await call(c, "get_recent_watch_history")

    assert recent["items"][0]["watched_percent"] == 40


async def test_store_without_progress_rereads_the_whole_history_once(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, tmp_path: Path
):
    path = tmp_path / "youtube_mcp.db"
    ids = [f"vid{n:08d}" for n in range(30)]
    legacy_store(path, ids)
    # Backfilled by the version before watch progress existed.
    Store(path).backfill_watched([entry(i, f"Talk {i}") for i in ids], watched_at=clock())
    db = sqlite3.connect(path)
    with db:
        db.execute("ALTER TABLE watch_history DROP COLUMN watched_percent")
    db.close()
    session.watch(*(entry(i, f"Talk {i}", watched_percent=60) for i in ids))

    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        reads_first = session.entries_read
        clock.advance(minutes=5)
        await c.call_tool("refresh", {})
        oldest = await call(c, "get_recent_watch_history", offset=29)

    assert reads_first == 30  # past the run of 20 stored entries
    assert session.entries_read - reads_first == 20  # then stops early again
    assert oldest["items"][0]["watched_percent"] == 60
