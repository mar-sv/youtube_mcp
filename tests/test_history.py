"""Watch history: refresh and search_history through the MCP interface."""

import asyncio
from collections.abc import Iterator

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeSession, entry
from youtube_mcp.session import HistoryEntry


async def search(c: Client, query: str, **args: object) -> dict:
    result = await c.call_tool("search_history", {"query": query, **args})
    assert result.structured_content is not None
    return result.structured_content


async def test_refresh_imports_history_and_search_finds_it(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("aaaaaaaaaaa", "Rust ownership explained", "No Boilerplate"),
        entry("bbbbbbbbbbb", "Sourdough for beginners", "Joshua Weissman"),
    )
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        found = await search(c, "sourdough")

    assert found["items"] == [
        {
            "id": "bbbbbbbbbbb",
            "title": "Sourdough for beginners",
            "channel": "Joshua Weissman",
            "url": "https://www.youtube.com/watch?v=bbbbbbbbbbb",
            "watched_at": "2026-01-01T00:00:00Z",
        }
    ]


async def test_later_refresh_stops_at_first_stored_entry_without_duplicates(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(*(entry(f"old{n:08d}", f"Old video {n}") for n in range(5)))
    async with Client(make_server()) as c:
        first = await c.call_tool("refresh", {})
        clock.advance(minutes=5)
        session.watch(entry("newvideo001", "New video one"))
        session.entries_read = 0
        second = await c.call_tool("refresh", {})
        third = await c.call_tool("refresh", {})
        found = await search(c, "video", limit=50)

    assert first.structured_content == {"watch_history_added": 5, "watch_history_total": 5}
    assert second.structured_content == {"watch_history_added": 1, "watch_history_total": 6}
    assert third.structured_content == {"watch_history_added": 0, "watch_history_total": 6}
    assert session.entries_read == 2 + 1  # new + first stored, then just the stored top
    ids = [i["id"] for i in found["items"]]
    assert sorted(ids) == sorted({*ids}) and len(ids) == 6
    new = next(i for i in found["items"] if i["id"] == "newvideo001")
    assert new["watched_at"] == "2026-01-01T00:05:00Z"


async def test_video_listed_twice_in_the_feed_is_stored_once(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("aaaaaaaaaaa", "Rewatched talk"),
        entry("bbbbbbbbbbb", "Other"),
        entry("aaaaaaaaaaa", "Rewatched talk"),
    )
    async with Client(make_server()) as c:
        result = await c.call_tool("refresh", {})
        found = await search(c, "rewatched")

    assert result.structured_content == {"watch_history_added": 2, "watch_history_total": 2}
    assert [i["id"] for i in found["items"]] == ["aaaaaaaaaaa"]


async def test_music_plays_are_not_imported(make_server: MakeServer, session: FakeSession):
    session.watch(
        entry("musicplay01", "Bohemian Rhapsody", "Queen - Topic", music_play=True),
        entry("bbbbbbbbbbb", "Queen live at Wembley documentary", "Docs"),
    )
    async with Client(make_server()) as c:
        result = await c.call_tool("refresh", {})
        found = await search(c, "queen")

    assert result.structured_content == {"watch_history_added": 1, "watch_history_total": 1}
    assert [i["id"] for i in found["items"]] == ["bbbbbbbbbbb"]


async def test_search_matches_channel_and_word_prefixes_and_all_words(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("aaaaaaaaaaa", "Async Rust in depth", "Jon Gjengset"),
        entry("bbbbbbbbbbb", "Async Python", "mCoding"),
        entry("ccccccccccc", "Lifetimes", "Jon Gjengset"),
    )
    async with Client(make_server()) as c:
        by_channel = await search(c, "gjengset")
        by_prefix = await search(c, "asyn rus")
        no_match = await search(c, "haskell")
        punctuation_only = await search(c, '"*)(')

    assert {i["id"] for i in by_channel["items"]} == {"aaaaaaaaaaa", "ccccccccccc"}
    assert [i["id"] for i in by_prefix["items"]] == ["aaaaaaaaaaa"]
    assert no_match["items"] == [] and no_match["hint"] is None
    assert punctuation_only["items"] == []


async def test_search_has_small_default_limit_and_hints_when_truncated(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(entry(f"cook{n:07d}", f"Cooking show {n}") for n in range(12)))
    async with Client(make_server()) as c:
        default = await search(c, "cooking")
        three = await search(c, "cooking", limit=3)
        everything = await search(c, "cooking", limit=50)

    assert len(default["items"]) == 10
    assert default["hint"] and "more" in default["hint"]
    assert len(three["items"]) == 3 and three["hint"]
    assert len(everything["items"]) == 12 and everything["hint"] is None


async def test_search_refreshes_first_only_when_last_refresh_is_over_an_hour_old(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    async with Client(make_server()) as c:
        await search(c, "anything")  # never refreshed: refreshes
        assert session.history_reads == 1

        session.watch(entry("aaaaaaaaaaa", "Fresh upload"))
        clock.advance(minutes=60)
        stale_not_yet = await search(c, "fresh")
        assert session.history_reads == 1
        assert stale_not_yet["items"] == []

        clock.advance(seconds=1)
        stale = await search(c, "fresh")
        assert session.history_reads == 2
        assert [i["id"] for i in stale["items"]] == ["aaaaaaaaaaa"]


async def test_manual_refresh_resets_the_staleness_clock(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        clock.advance(minutes=30)
        await search(c, "x")

    assert session.history_reads == 1


async def test_expired_session_refresh_is_a_tool_error_saying_how_to_fix(
    make_server: MakeServer, session: FakeSession
):
    session.expired = True
    async with Client(make_server()) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})


async def test_expired_session_search_still_serves_stored_data_with_notice(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(entry("aaaaaaaaaaa", "Stored talk"))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        session.expired = True
        clock.advance(hours=2)
        stale = await search(c, "talk")
        clock.advance(hours=2)
        again = await search(c, "talk")
        session.expired = False
        clock.advance(hours=2)
        fresh_ok = await search(c, "talk")

    assert [i["id"] for i in stale["items"]] == ["aaaaaaaaaaa"]
    assert "open Firefox and visit YouTube" in stale["notice"]
    assert "open Firefox and visit YouTube" in again["notice"]
    assert fresh_ok["notice"] is None


async def test_refresh_survives_a_server_restart(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(entry("aaaaaaaaaaa", "Persisted"))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
    clock.advance(minutes=10)
    async with Client(make_server()) as c:
        found = await search(c, "persisted")

    assert session.history_reads == 1
    assert [i["id"] for i in found["items"]] == ["aaaaaaaaaaa"]


async def test_concurrent_calls_share_one_refresh(make_server: MakeServer, session: FakeSession):
    session.watch(*(entry(f"conc{n:07d}", f"Concurrent {n}") for n in range(30)))
    async with Client(make_server()) as c:
        results = await asyncio.gather(*(search(c, "concurrent", limit=50) for _ in range(20)))

    assert session.history_reads == 1
    assert all(len(r["items"]) == 30 for r in results)


class BrokenSession(FakeSession):
    def watch_history(self) -> Iterator[HistoryEntry]:
        raise RuntimeError("secret internal detail")


async def test_unexpected_refresh_failure_still_serves_stored_data(make_server: MakeServer):
    async with Client(make_server(session_=BrokenSession())) as c:
        found = await search(c, "anything")

    assert found["items"] == []
    assert found["notice"] and "secret" not in found["notice"]
