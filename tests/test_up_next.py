"""get_up_next through the MCP interface, with the fake session adapter."""

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.fakes import RICK, FakeDataApi, FakeSession, entry, up_next, video
from youtube_mcp.data_api import QuotaExceeded
from youtube_mcp.session import UpNextUnavailable

SOURCE = RICK.id
FALLBACK_QUERY = "Never Gonna Give You Up Rick Astley"


def fallback_api(*videos, error=None) -> FakeDataApi:
    """A Data API that knows the source video and answers the fallback search with `videos`."""
    return FakeDataApi(
        [RICK, *videos], error=error, results={FALLBACK_QUERY: [RICK.id, *(v.id for v in videos)]}
    )


async def get_up_next(server: FastMCP, **args):
    async with Client(server) as c:
        result = await c.call_tool("get_up_next", {"video": SOURCE, **args})
    assert result.structured_content is not None
    return result.structured_content


def ids(result) -> list[str]:
    return [i["id"] for i in result["items"]]


@pytest.mark.parametrize(
    "video_arg",
    [SOURCE, f"https://www.youtube.com/watch?v={SOURCE}", f"https://youtu.be/{SOURCE}"],
)
async def test_returns_up_next_as_concise_items_in_order(
    make_server: MakeServer, session: FakeSession, video_arg: str
):
    session.up_next_lists[SOURCE] = [up_next("bbbbbbbbbbb"), up_next("aaaaaaaaaaa")]
    api = FakeDataApi(
        [video("aaaaaaaaaaa", "Tokio deep dive", "Tokio", 3600), video("bbbbbbbbbbb")]
    )

    result = await get_up_next(make_server(api), video=video_arg)

    assert result["items"] == [
        {
            "id": "bbbbbbbbbbb",
            "title": "Video bbbbbbbbbbb",
            "channel": "Some Channel",
            "duration_seconds": 600,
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
    assert result["fallback"] is None
    assert session.up_next_reads == [SOURCE]
    assert api.searches == []


async def test_shorts_by_link_or_duration_are_left_out_unless_include_shorts(
    make_server: MakeServer, session: FakeSession
):
    session.up_next_lists[SOURCE] = [
        up_next("shortLink01", short=True),
        up_next("short000060"),
        up_next("long0000061"),
    ]
    api = FakeDataApi(
        [
            video("shortLink01", duration=300),  # long, but linked as /shorts/
            video("short000060", duration=60),
            video("long0000061", duration=61),
        ]
    )

    default = await get_up_next(make_server(api))
    included = await get_up_next(make_server(api), include_shorts=True)

    assert ids(default) == ["long0000061"]
    assert "2 Shorts" in default["hint"]
    assert ids(included) == ["shortLink01", "short000060", "long0000061"]


async def test_seen_videos_are_left_out_unless_include_seen(
    make_server: MakeServer, session: FakeSession
):
    session.watch(entry("aaaaaaaaaaa", "Seen"))
    session.up_next_lists[SOURCE] = [up_next("aaaaaaaaaaa"), up_next("bbbbbbbbbbb")]
    api = FakeDataApi([video("aaaaaaaaaaa"), video("bbbbbbbbbbb")])

    default = await get_up_next(make_server(api))
    included = await get_up_next(make_server(api), include_seen=True)

    assert ids(default) == ["bbbbbbbbbbb"]
    assert "include_seen" in default["hint"]
    assert ids(included) == ["aaaaaaaaaaa", "bbbbbbbbbbb"]


async def test_the_video_itself_and_repeats_are_left_out(
    make_server: MakeServer, session: FakeSession
):
    session.up_next_lists[SOURCE] = [
        up_next(SOURCE),
        up_next("aaaaaaaaaaa"),
        up_next("aaaaaaaaaaa"),
    ]
    api = FakeDataApi([RICK, video("aaaaaaaaaaa")])

    assert ids(await get_up_next(make_server(api))) == ["aaaaaaaaaaa"]


async def test_limit_cuts_results_with_a_hint(make_server: MakeServer, session: FakeSession):
    session.up_next_lists[SOURCE] = [up_next(f"vid{n:08d}") for n in range(5)]
    api = FakeDataApi([video(f"vid{n:08d}") for n in range(5)])

    result = await get_up_next(make_server(api), limit=2)

    assert ids(result) == ["vid00000000", "vid00000001"]
    assert "limit" in result["hint"]


@pytest.mark.parametrize(
    "error",
    [UpNextUnavailable("unreadable response"), RuntimeError("bug in parsing")],
)
async def test_failing_endpoint_falls_back_to_search_for_title_and_channel(
    make_server: MakeServer, session: FakeSession, error: Exception
):
    session.up_next_error = error
    api = fallback_api(video("aaaaaaaaaaa"), video("short000030", duration=30))

    result = await get_up_next(make_server(api))

    assert api.searches == [(FALLBACK_QUERY, 50)]
    assert ids(result) == ["aaaaaaaaaaa"]  # not the video itself, not the Short
    assert "search" in result["fallback"]
    assert result["notice"] is None


@pytest.mark.parametrize("found", [[], [up_next(SOURCE)]], ids=["empty", "only-itself"])
async def test_empty_up_next_falls_back_to_search(
    make_server: MakeServer, session: FakeSession, found: list
):
    session.up_next_lists[SOURCE] = found
    api = fallback_api(video("aaaaaaaaaaa"))

    result = await get_up_next(make_server(api))

    assert api.searches == [(FALLBACK_QUERY, 50)]
    assert ids(result) == ["aaaaaaaaaaa"]
    assert "search" in result["fallback"]


async def test_fallback_without_data_api_is_a_tool_error(
    make_server: MakeServer, session: FakeSession
):
    session.up_next_error = UpNextUnavailable("unreadable response")

    with pytest.raises(ToolError, match="quota"):
        await get_up_next(make_server(fallback_api(error=QuotaExceeded())))


async def test_fallback_for_an_unknown_video_is_a_tool_error(
    make_server: MakeServer, session: FakeSession
):
    session.up_next_error = UpNextUnavailable("unreadable response")

    with pytest.raises(ToolError, match="No video found"):
        await get_up_next(make_server(FakeDataApi()))


async def test_expired_session_gives_open_firefox_notice_with_fallback_results(
    make_server: MakeServer, session: FakeSession
):
    session.expired = True
    api = fallback_api(video("aaaaaaaaaaa"))

    result = await get_up_next(make_server(api))

    assert ids(result) == ["aaaaaaaaaaa"]
    assert result["fallback"]
    assert "open Firefox and visit YouTube" in result["notice"]
    assert result["notice"].count("open Firefox") == 1


async def test_expired_session_with_include_seen_still_gives_the_notice(
    make_server: MakeServer, session: FakeSession
):
    session.expired = True

    result = await get_up_next(make_server(fallback_api(video("aaaaaaaaaaa"))), include_seen=True)

    assert "open Firefox and visit YouTube" in result["notice"]


async def test_expired_session_without_search_is_an_open_firefox_error(
    make_server: MakeServer, session: FakeSession
):
    session.expired = True

    with pytest.raises(ToolError, match="open Firefox and visit YouTube") as raised:
        await get_up_next(make_server(fallback_api(error=QuotaExceeded())))
    assert "quota" in str(raised.value)
