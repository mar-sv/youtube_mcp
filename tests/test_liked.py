"""Liked videos: refresh and get_liked through the MCP interface."""

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeDataApi, FakeSession, HeldRunner, entry


async def liked(c: Client, **args: object) -> dict:
    result = await c.call_tool("get_liked", args)
    assert result.structured_content is not None
    return result.structured_content


async def test_refresh_imports_liked_videos_and_get_liked_lists_them_newest_first(
    make_server: MakeServer, session: FakeSession
):
    session.like(
        entry("aaaaaaaaaaa", "Rust ownership explained", "No Boilerplate"),
        entry("bbbbbbbbbbb", "Sourdough for beginners", "Joshua Weissman"),
    )
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        found = await liked(c)

    assert found["items"] == [
        {
            "id": "aaaaaaaaaaa",
            "title": "Rust ownership explained",
            "channel": "No Boilerplate",
            "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa",
        },
        {
            "id": "bbbbbbbbbbb",
            "title": "Sourdough for beginners",
            "channel": "Joshua Weissman",
            "url": "https://www.youtube.com/watch?v=bbbbbbbbbbb",
        },
    ]
    assert found["hint"] is None and found["notice"] is None


async def test_refresh_adds_new_likes_once_and_drops_unliked_videos(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    a = entry("aaaaaaaaaaa", "Liked first")
    b = entry("bbbbbbbbbbb", "Liked second")
    session.like(b, a)
    async with Client(make_server()) as c:
        first = await c.call_tool("refresh", {})
        clock.advance(minutes=5)
        session.liked.remove(a)  # unliked
        session.like(entry("ccccccccccc", "Liked third"))
        second = await c.call_tool("refresh", {})
        third = await c.call_tool("refresh", {})
        found = await liked(c)

    assert first.structured_content is not None
    assert second.structured_content is not None
    assert third.structured_content is not None
    assert first.structured_content["liked_added"] == 2
    assert (
        second.structured_content["liked_added"],
        second.structured_content["liked_removed"],
        second.structured_content["liked_total"],
    ) == (1, 1, 2)
    assert (
        third.structured_content["liked_added"],
        third.structured_content["liked_removed"],
        third.structured_content["liked_total"],
    ) == (0, 0, 2)
    assert [i["id"] for i in found["items"]] == ["ccccccccccc", "bbbbbbbbbbb"]


async def test_video_listed_twice_in_the_liked_feed_is_stored_once(
    make_server: MakeServer, session: FakeSession
):
    a = entry("aaaaaaaaaaa", "Liked twice")
    session.like(a, entry("bbbbbbbbbbb", "Other"), a)
    async with Client(make_server()) as c:
        result = await c.call_tool("refresh", {})
        found = await liked(c)

    assert result.structured_content is not None
    assert result.structured_content["liked_total"] == 2
    assert [i["id"] for i in found["items"]] == ["aaaaaaaaaaa", "bbbbbbbbbbb"]


async def test_get_liked_has_small_default_limit_and_hints_when_truncated(
    make_server: MakeServer, session: FakeSession
):
    session.like(*(entry(f"like{n:07d}", f"Liked {n}") for n in range(12)))
    async with Client(make_server()) as c:
        default = await liked(c)
        three = await liked(c, limit=3)
        everything = await liked(c, limit=50)

    assert [i["id"] for i in default["items"]] == [f"like{n:07d}" for n in range(10)]
    assert default["hint"] and "more" in default["hint"]
    assert len(three["items"]) == 3 and three["hint"]
    assert len(everything["items"]) == 12 and everything["hint"] is None


async def test_get_liked_refreshes_first_only_when_last_refresh_is_over_an_hour_old(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    async with Client(make_server()) as c:
        await liked(c)  # never refreshed: refreshes
        assert session.liked_reads == 1

        session.like(entry("aaaaaaaaaaa", "Fresh like"))
        clock.advance(minutes=60)
        not_yet = await liked(c)
        assert session.liked_reads == 1
        assert not_yet["items"] == []

        clock.advance(seconds=1)
        stale = await liked(c)
        assert session.liked_reads == 2
        assert [i["id"] for i in stale["items"]] == ["aaaaaaaaaaa"]


async def test_expired_session_get_liked_still_serves_stored_likes_with_notice(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.like(entry("aaaaaaaaaaa", "Stored like"))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        session.expired = True
        clock.advance(hours=2)
        stale = await liked(c)
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})
        session.expired = False
        clock.advance(hours=2)
        fresh_ok = await liked(c)

    assert [i["id"] for i in stale["items"]] == ["aaaaaaaaaaa"]
    assert "open Firefox and visit YouTube" in stale["notice"]
    assert fresh_ok["notice"] is None


async def test_empty_liked_feed_with_stored_likes_means_the_session_expired(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(entry("wwwwwwwwwww", "Watched"))
    session.like(entry("aaaaaaaaaaa", "Stored like"))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        session.liked = []
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})
        clock.advance(hours=2)
        found = await liked(c)

    assert [i["id"] for i in found["items"]] == ["aaaaaaaaaaa"]
    assert "open Firefox" in found["notice"]


async def test_empty_liked_feed_on_first_refresh_is_just_empty(make_server: MakeServer):
    async with Client(make_server()) as c:
        result = await c.call_tool("refresh", {})
        found = await liked(c)

    assert result.structured_content is not None
    assert result.structured_content["liked_total"] == 0
    assert found == {"items": [], "hint": None, "notice": None}


async def test_get_liked_leaves_out_shorts_without_spending_quota(
    make_server: MakeServer, session: FakeSession
):
    short_url = entry("sssssssssss", "Liked Short").model_copy(
        update={"url": "https://www.youtube.com/shorts/sssssssssss", "duration_seconds": None}
    )
    short_duration = entry("ttttttttttt", "Quick clip").model_copy(update={"duration_seconds": 45})
    session.like(short_url, entry("aaaaaaaaaaa", "Full video"), short_duration)
    data_api = FakeDataApi()
    # Held: the background job fetches Taste signals' details, which is not the tool's spend.
    async with Client(make_server(data_api, runner=HeldRunner())) as c:
        one = await liked(c, limit=1)
        everything = await liked(c)

    assert [i["id"] for i in one["items"]] == ["aaaaaaaaaaa"]
    assert one["hint"] is None
    assert [i["id"] for i in everything["items"]] == ["aaaaaaaaaaa"]
    assert data_api.calls == [] and data_api.searches == []
