"""get_recent_watch_history through the MCP interface."""

from datetime import date

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeSession, entry

DAY1 = date(2026, 1, 1)


async def recent(c: Client, **args: object) -> dict:
    result = await c.call_tool("get_recent_watch_history", args)
    assert result.structured_content is not None
    return result.structured_content


async def test_lists_newest_first_with_details_and_watch_day(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("bbbbbbbbbbb", "Newer talk", "Chan B", watch_day=DAY1),
        entry("aaaaaaaaaaa", "Older talk", "Chan A"),
    )
    async with Client(make_server()) as c:
        found = await recent(c)

    assert found == {
        "items": [
            {
                "id": "bbbbbbbbbbb",
                "title": "Newer talk",
                "channel": "Chan B",
                "duration_seconds": 600,
                "url": "https://www.youtube.com/watch?v=bbbbbbbbbbb",
                "watched_on": "2026-01-01",
                "watched_percent": None,
            },
            {
                "id": "aaaaaaaaaaa",
                "title": "Older talk",
                "channel": "Chan A",
                "duration_seconds": 600,
                "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa",
                "watched_on": None,
                "watched_percent": None,
            },
        ],
        "hint": None,
        "notice": None,
    }


async def test_limit_and_offset_page_through_with_a_hint_when_more_exist(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(entry(f"vid{n:08d}", f"Video {n}") for n in range(12)))
    async with Client(make_server()) as c:
        default = await recent(c)
        page2 = await recent(c, limit=5, offset=5)
        last = await recent(c, limit=5, offset=10)
        past_end = await recent(c, offset=20)

    assert [i["id"] for i in default["items"]] == [f"vid{n:08d}" for n in range(10)]
    assert default["hint"] and "offset=10" in default["hint"]
    assert [i["id"] for i in page2["items"]] == [f"vid{n:08d}" for n in range(5, 10)]
    assert page2["hint"] and "offset=10" in page2["hint"]
    assert [i["id"] for i in last["items"]] == ["vid00000010", "vid00000011"]
    assert last["hint"] is None
    assert past_end["items"] == [] and past_end["hint"] is None


async def test_shorts_hidden_by_default_and_paging_counts_only_shown_entries(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("aaaaaaaaaaa", "Talk alpha"),
        entry("shortvideo1", "Short one", short=True),
        entry("bbbbbbbbbbb", "Talk beta"),
        entry("shortvideo2", "Short two", short=True),
        entry("ccccccccccc", "Talk gamma"),
    )
    async with Client(make_server()) as c:
        first = await recent(c, limit=2)
        second = await recent(c, limit=2, offset=2)
        with_shorts = await recent(c, limit=2, offset=2, include_shorts=True)

    assert [i["id"] for i in first["items"]] == ["aaaaaaaaaaa", "bbbbbbbbbbb"]
    assert first["hint"] and "offset=2" in first["hint"]
    assert [i["id"] for i in second["items"]] == ["ccccccccccc"]
    assert second["hint"] is None
    assert [i["id"] for i in with_shorts["items"]] == ["bbbbbbbbbbb", "shortvideo2"]
    assert with_shorts["hint"] and "offset=4" in with_shorts["hint"]


async def test_music_plays_never_appear(make_server: MakeServer, session: FakeSession):
    session.watch(
        entry("musicplay01", "Song", "Band - Topic", music_play=True),
        entry("aaaaaaaaaaa", "Talk alpha"),
    )
    async with Client(make_server()) as c:
        found = await recent(c)

    assert [i["id"] for i in found["items"]] == ["aaaaaaaaaaa"]


async def test_refreshes_first_only_when_last_refresh_is_over_an_hour_old(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    async with Client(make_server()) as c:
        await recent(c)  # never refreshed: refreshes
        assert session.history_reads == 1

        session.watch(entry("aaaaaaaaaaa", "Fresh upload"))
        clock.advance(minutes=60)
        not_yet = await recent(c)
        assert session.history_reads == 1
        assert not_yet["items"] == []

        clock.advance(seconds=1)
        stale = await recent(c)
        assert session.history_reads == 2
        assert [i["id"] for i in stale["items"]] == ["aaaaaaaaaaa"]


async def test_failed_refresh_serves_stored_entries_with_notice(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(entry("aaaaaaaaaaa", "Stored talk"))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        session.expired = True
        clock.advance(hours=2)
        found = await recent(c)

    assert [i["id"] for i in found["items"]] == ["aaaaaaaaaaa"]
    assert "open Firefox and visit YouTube" in found["notice"]


@pytest.mark.parametrize("args", [{"limit": 0}, {"limit": 51}, {"offset": -1}])
async def test_out_of_range_paging_is_rejected(client: Client, args: dict):
    with pytest.raises(ToolError):
        await client.call_tool("get_recent_watch_history", args)
