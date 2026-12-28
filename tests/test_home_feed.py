"""get_home_feed through the MCP interface."""

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.fakes import FakeDataApi, FakeSession, entry, video


async def home(c: Client, **args: object) -> dict:
    result = await c.call_tool("get_home_feed", args)
    assert result.structured_content is not None
    return result.structured_content


def ids(result: dict) -> list[str]:
    return [i["id"] for i in result["items"]]


async def test_home_feed_returns_concise_enriched_items_in_feed_order(
    make_server: MakeServer, session: FakeSession
):
    session.home = [
        entry("bbbbbbbbbbb", "Async Rust explained"),
        entry("aaaaaaaaaaa", "Tokio deep dive"),
    ]
    api = FakeDataApi(
        [
            video("aaaaaaaaaaa", "Tokio deep dive", "Tokio", 3600),
            video("bbbbbbbbbbb", "Async Rust explained", "Rust Talks", 754),
        ]
    )
    async with Client(make_server(api)) as c:
        found = await home(c)

    assert found["items"] == [
        {
            "id": "bbbbbbbbbbb",
            "title": "Async Rust explained",
            "channel": "Rust Talks",
            "duration_seconds": 754,
            "url": "https://www.youtube.com/watch?v=bbbbbbbbbbb",
            "published_on": None,
            "description": "",
        },
        {
            "id": "aaaaaaaaaaa",
            "title": "Tokio deep dive",
            "channel": "Tokio",
            "duration_seconds": 3600,
            "url": "https://www.youtube.com/watch?v=aaaaaaaaaaa",
            "published_on": None,
            "description": "",
        },
    ]
    assert found["hint"] is None and found["notice"] is None
    assert api.calls == [["bbbbbbbbbbb", "aaaaaaaaaaa"]]


async def test_seen_videos_are_left_out_unless_include_seen(
    make_server: MakeServer, session: FakeSession
):
    session.watch(entry("aaaaaaaaaaa", "Already watched"))
    session.home = [entry("aaaaaaaaaaa", "Already watched"), entry("bbbbbbbbbbb", "New")]
    api = FakeDataApi([video("aaaaaaaaaaa"), video("bbbbbbbbbbb")])
    async with Client(make_server(api)) as c:
        default = await home(c)
        included = await home(c, include_seen=True)

    assert ids(default) == ["bbbbbbbbbbb"]
    assert "include_seen" in default["hint"]
    assert ids(included) == ["aaaaaaaaaaa", "bbbbbbbbbbb"]


async def test_shorts_by_link_or_duration_are_left_out_unless_include_shorts(
    make_server: MakeServer, session: FakeSession
):
    # A /shorts/ link is a Short even when its details report a longer duration.
    by_link = entry("sssssssssss", "Vertical clip").model_copy(
        update={"url": "https://www.youtube.com/shorts/sssssssssss"}
    )
    session.home = [by_link, entry("short000059", "Quick"), entry("long0000061", "Long")]
    api = FakeDataApi(
        [
            video("sssssssssss", duration=90),
            video("short000059", duration=59),
            video("long0000061", duration=61),
        ]
    )
    async with Client(make_server(api)) as c:
        default = await home(c)
        included = await home(c, include_shorts=True)

    assert ids(default) == ["long0000061"]
    assert api.calls[0] == ["short000059", "long0000061"]  # no quota spent on linked Shorts
    assert "2 Shorts" in default["hint"] and "include_shorts" in default["hint"]
    assert ids(included) == ["sssssssssss", "short000059", "long0000061"]


async def test_limit_cuts_results_with_a_hint(make_server: MakeServer, session: FakeSession):
    feed = [entry(f"home{n:07d}", f"Home {n}") for n in range(12)]
    session.home = feed
    api = FakeDataApi([video(e.id) for e in feed])
    async with Client(make_server(api)) as c:
        default = await home(c)
        three = await home(c, limit=3)

    assert ids(default) == [e.id for e in feed[:10]]
    assert default["hint"] and "more" in default["hint"]
    assert ids(three) == [e.id for e in feed[:3]]


async def test_expired_session_gives_open_firefox_error(
    make_server: MakeServer, session: FakeSession
):
    session.expired = True
    async with Client(make_server()) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("get_home_feed", {})


async def test_empty_home_feed_means_the_session_expired(
    make_server: MakeServer, session: FakeSession
):
    # A logged-in home feed is never empty; an empty one means the session is logged out.
    session.home = []
    async with Client(make_server()) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("get_home_feed", {})
