"""Watch history: refresh and search_history through the MCP interface."""

import asyncio
from collections.abc import Iterator

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeSession, entry
from youtube_mcp.session import HistoryEntry

NO_LIKES = {"liked_added": 0, "liked_removed": 0, "liked_total": 0}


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


async def test_later_refresh_stops_after_twenty_stored_entries_without_duplicates(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(*(entry(f"old{n:08d}", f"Old video {n}") for n in range(30)))
    async with Client(make_server()) as c:
        first = await c.call_tool("refresh", {})
        clock.advance(minutes=5)
        session.watch(entry("newvideo001", "New video one"))
        session.entries_read = 0
        second = await c.call_tool("refresh", {})
        third = await c.call_tool("refresh", {})
        found = await search(c, "video", limit=50)

    assert first.structured_content == {
        "watch_history_added": 30,
        "watch_history_total": 30,
        **NO_LIKES,
    }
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
    assert session.entries_read == (1 + 20) + 20  # new + a stored run, then just a stored run
    ids = [i["id"] for i in found["items"]]
    assert len(ids) == len(set(ids)) == 31
    watched = {i["id"]: i["watched_at"] for i in found["items"]}
    assert watched["newvideo001"] == "2026-01-01T00:05:00Z"
    assert watched["old00000000"] == "2026-01-01T00:00:00Z"


async def test_rewatch_does_not_hide_videos_watched_before_it(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    a = entry("aaaaaaaaaaa", "Talk alpha")
    session.watch(a, *(entry(f"old{n:08d}", f"Old {n}") for n in range(25)))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        clock.advance(minutes=10)
        # Watch B, then rewatch A: the feed now shows A on top, then B.
        session.history.remove(a)
        session.watch(a, entry("bbbbbbbbbbb", "Talk beta"))
        result = await c.call_tool("refresh", {})
        found = await search(c, "talk")

    assert result.structured_content == {
        "watch_history_added": 1,
        "watch_history_total": 27,
        **NO_LIKES,
    }
    assert {i["id"]: i["watched_at"] for i in found["items"]} == {
        "aaaaaaaaaaa": "2026-01-01T00:10:00Z",
        "bbbbbbbbbbb": "2026-01-01T00:10:00Z",
    }


async def test_rewatch_alone_moves_the_video_to_the_top(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    a = entry("aaaaaaaaaaa", "Talk alpha")
    c_ = entry("ccccccccccc", "Talk gamma")
    session.watch(c_, a)
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        clock.advance(minutes=10)
        session.history = [a, c_]
        result = await c.call_tool("refresh", {})
        found = await search(c, "talk")

    assert result.structured_content == {
        "watch_history_added": 0,
        "watch_history_total": 2,
        **NO_LIKES,
    }
    assert {i["id"]: i["watched_at"] for i in found["items"]} == {
        "aaaaaaaaaaa": "2026-01-01T00:10:00Z",
        "ccccccccccc": "2026-01-01T00:00:00Z",
    }


async def test_empty_feed_with_stored_history_means_the_session_expired(
    make_server: MakeServer, session: FakeSession
):
    session.watch(entry("aaaaaaaaaaa", "Stored talk"))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        session.history = []
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})


async def test_empty_feed_on_first_refresh_is_just_empty(make_server: MakeServer):
    async with Client(make_server()) as c:
        result = await c.call_tool("refresh", {})

    assert result.structured_content == {
        "watch_history_added": 0,
        "watch_history_total": 0,
        **NO_LIKES,
    }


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

    assert result.structured_content == {
        "watch_history_added": 2,
        "watch_history_total": 2,
        **NO_LIKES,
    }
    assert [i["id"] for i in found["items"]] == ["aaaaaaaaaaa"]


async def test_music_plays_are_not_imported(make_server: MakeServer, session: FakeSession):
    session.watch(
        entry("musicplay01", "Bohemian Rhapsody", "Queen - Topic", music_play=True),
        entry("bbbbbbbbbbb", "Queen live at Wembley documentary", "Docs"),
    )
    async with Client(make_server()) as c:
        result = await c.call_tool("refresh", {})
        found = await search(c, "queen")

    assert result.structured_content == {
        "watch_history_added": 1,
        "watch_history_total": 1,
        **NO_LIKES,
    }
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


async def test_failed_refresh_is_not_retried_for_five_minutes(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.expired = True
    async with Client(make_server()) as c:
        first = await search(c, "x")
        clock.advance(minutes=5)
        soon = await search(c, "x")
        clock.advance(seconds=1)
        later = await search(c, "x")

    assert session.history_reads == 2
    assert "open Firefox" in first["notice"]
    assert "open Firefox" in soon["notice"]
    assert "open Firefox" in later["notice"]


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
