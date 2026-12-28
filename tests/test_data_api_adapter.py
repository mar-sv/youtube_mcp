"""get_video through the MCP interface, backed by the real Data API adapter
talking to a fake HTTP transport that replays recorded responses."""

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from tests.fakes import FakeClock, FakeSession, entry
from youtube_mcp.data_api import HttpDataApi
from youtube_mcp.suggest import SuggestSettings

RECORDED = Path(__file__).parent / "recorded"


def replay(status: int, name: str, seen: list[httpx.Request]) -> httpx.MockTransport:
    body = json.loads((RECORDED / name).read_text(encoding="utf-8"))

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handle)


async def get_video(server: FastMCP, id_or_url: str):
    async with Client(server) as c:
        return await c.call_tool("get_video", {"id_or_url": id_or_url})


async def test_parses_recorded_video_details(make_server: Callable[..., FastMCP]):
    seen: list[httpx.Request] = []
    api = HttpDataApi("k3y", transport=replay(200, "videos_list.json", seen))

    result = await get_video(make_server(api), "https://youtu.be/dQw4w9WgXcQ")

    assert result.structured_content == {
        "id": "dQw4w9WgXcQ",
        "title": "Rick Astley - Never Gonna Give You Up (Official Video) (4K Remaster)",
        "channel": "Rick Astley",
        "tags": ["rick astley", "Never Gonna Give You Up", "rickroll"],
        "description": "The official video for \u201cNever Gonna Give You Up\u201d by Rick Astley.",
        "duration_seconds": 214,
        "topics": ["Music", "Pop music", "Rock & roll"],
        "published_at": "2009-10-25T06:57:33Z",
        "view_count": 1700000000,
        "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    }
    (request,) = seen
    assert request.url.path == "/youtube/v3/videos"
    assert request.url.params["id"] == "dQw4w9WgXcQ"
    assert request.url.params["key"] == "k3y"
    assert request.url.params["part"] == "snippet,contentDetails,topicDetails,statistics"


async def test_video_without_tags(make_server: Callable[..., FastMCP]):
    api = HttpDataApi("k3y", transport=replay(200, "videos_list.json", []))

    result = await get_video(make_server(api), "jNQXAC9IVRw")

    assert result.structured_content is not None
    assert result.structured_content["tags"] == []
    assert result.structured_content["topics"] == []
    assert result.structured_content["duration_seconds"] == 19
    assert result.structured_content["published_at"] is None
    assert result.structured_content["view_count"] is None


@pytest.mark.parametrize(
    ("status", "recording", "hint"),
    [
        (400, "error_key_invalid.json", "rejected YOUTUBE_API_KEY"),
        (403, "error_api_disabled.json", "rejected YOUTUBE_API_KEY"),
        (403, "error_quota.json", "daily quota is used up"),
    ],
)
async def test_maps_api_errors_to_fixable_tool_errors(
    make_server: Callable[..., FastMCP], status: int, recording: str, hint: str
):
    api = HttpDataApi("k3y", transport=replay(status, recording, []))

    with pytest.raises(ToolError, match=hint):
        await get_video(make_server(api), "dQw4w9WgXcQ")


@pytest.mark.parametrize("key", [None, "", "  "])
async def test_missing_key_is_a_fixable_tool_error(
    make_server: Callable[..., FastMCP], key: str | None
):
    seen: list[httpx.Request] = []
    api = HttpDataApi(key, transport=replay(200, "videos_list.json", seen))

    with pytest.raises(ToolError, match="YOUTUBE_API_KEY is not set"):
        await get_video(make_server(api), "dQw4w9WgXcQ")
    assert seen == []


def test_batches_video_ids_fifty_per_request():
    seen: list[httpx.Request] = []
    api = HttpDataApi("k3y", transport=replay(200, "videos_list.json", seen))

    api.get_videos([f"id{n:09d}" for n in range(120)])

    assert [len(r.url.params["id"].split(",")) for r in seen] == [50, 50, 20]


@pytest.mark.parametrize("video_id", ["liveStream1", "oddDuration"])
async def test_live_or_unparseable_duration_is_unknown_not_zero(
    make_server: Callable[..., FastMCP], video_id: str
):
    api = HttpDataApi("k3y", transport=replay(200, "videos_list.json", []))

    result = await get_video(make_server(api), video_id)

    assert result.structured_content is not None
    assert result.structured_content["duration_seconds"] is None


def route(seen: list[httpx.Request]) -> httpx.MockTransport:
    """Replays search_list.json for /search and videos_list.json for /videos."""
    bodies = {
        path: json.loads((RECORDED / name).read_text(encoding="utf-8"))
        for path, name in [("search", "search_list.json"), ("videos", "videos_list.json")]
    }

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=bodies[request.url.path.rsplit("/", 1)[-1]])

    return httpx.MockTransport(handle)


async def test_search_parses_recorded_results_and_enriches_them(
    make_server: Callable[..., FastMCP],
):
    seen: list[httpx.Request] = []
    api = HttpDataApi("k3y", transport=route(seen))

    async with Client(make_server(api)) as c:
        result = await c.call_tool(
            "search_youtube", {"query": "first video", "include_shorts": True}
        )

    assert result.structured_content is not None
    assert [i["id"] for i in result.structured_content["items"]] == [
        "jNQXAC9IVRw",
        "dQw4w9WgXcQ",
    ]
    search, videos = seen
    assert search.url.path == "/youtube/v3/search"
    assert search.url.params["q"] == "first video"
    assert search.url.params["type"] == "video"
    assert search.url.params["maxResults"] == "50"
    assert search.url.params["key"] == "k3y"
    assert videos.url.params["id"] == "jNQXAC9IVRw,dQw4w9WgXcQ"


async def test_a_maximum_age_reaches_the_search_as_published_after(
    make_server: Callable[..., FastMCP], clock: FakeClock
):
    seen: list[httpx.Request] = []
    api = HttpDataApi("k3y", transport=route(seen))
    session = FakeSession()
    session.home = [entry("home0000001", "Home")]

    async with Client(make_server(api, session_=session, suggest=SuggestSettings())) as c:
        await c.call_tool("suggest_videos", {"searches": ["first video"], "max_age_days": 7})

    (search,) = [r for r in seen if r.url.path.endswith("/search")]
    assert search.url.params["q"] == "first video"
    assert search.url.params["publishedAfter"] == "2025-12-25T00:00:00Z"  # the clock: Jan 1


@pytest.mark.parametrize(
    ("status", "recording", "hint"),
    [
        (400, "error_key_invalid.json", "rejected YOUTUBE_API_KEY"),
        (403, "error_quota.json", "daily quota is used up"),
    ],
)
async def test_search_maps_api_errors_to_fixable_tool_errors(
    make_server: Callable[..., FastMCP], status: int, recording: str, hint: str
):
    api = HttpDataApi("k3y", transport=replay(status, recording, []))

    async with Client(make_server(api)) as c:
        with pytest.raises(ToolError, match=hint):
            await c.call_tool("search_youtube", {"query": "rust"})


async def test_search_without_key_is_a_fixable_tool_error(make_server: Callable[..., FastMCP]):
    seen: list[httpx.Request] = []
    api = HttpDataApi(None, transport=route(seen))

    async with Client(make_server(api)) as c:
        with pytest.raises(ToolError, match="YOUTUBE_API_KEY is not set"):
            await c.call_tool("search_youtube", {"query": "rust"})
    assert seen == []


@pytest.mark.parametrize(
    "transport",
    [
        httpx.MockTransport(lambda request: httpx.Response(503, text="Backend Error")),
        httpx.MockTransport(lambda request: (_ for _ in ()).throw(httpx.ConnectError("down"))),
    ],
    ids=["server error", "unreachable"],
)
async def test_other_failures_are_tool_errors_that_never_show_the_key(
    make_server: Callable[..., FastMCP], transport: httpx.MockTransport, caplog
):
    api = HttpDataApi("SECRETKEY", transport=transport)

    with pytest.raises(ToolError, match="YouTube Data API") as raised:
        await get_video(make_server(api), "dQw4w9WgXcQ")

    assert "SECRETKEY" not in str(raised.value)
    assert "SECRETKEY" not in caplog.text
