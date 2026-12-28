from collections.abc import Callable

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from tests.fakes import FakeDataApi


async def test_get_video_by_bare_id_returns_details(client: Client):
    result = await client.call_tool("get_video", {"id_or_url": "dQw4w9WgXcQ"})

    assert result.structured_content == {
        "id": "dQw4w9WgXcQ",
        "title": "Never Gonna Give You Up",
        "channel": "Rick Astley",
        "tags": ["rick astley", "80s"],
        "description": "The official video.",
        "duration_seconds": 213,
        "topics": ["Music", "Pop music"],
        "published_at": None,
        "view_count": None,
        "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    }


@pytest.mark.parametrize(
    "id_or_url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
        "www.youtube.com/watch?feature=share&v=dQw4w9WgXcQ",
        "https://m.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?si=abc",
        "https://www.youtube.com/shorts/dQw4w9WgXcQ",
        "  dQw4w9WgXcQ  ",
    ],
)
async def test_get_video_accepts_url_forms(client: Client, id_or_url: str):
    result = await client.call_tool("get_video", {"id_or_url": id_or_url})

    assert result.structured_content is not None
    assert result.structured_content["title"] == "Never Gonna Give You Up"


@pytest.mark.parametrize(
    "id_or_url",
    ["", "hello", "https://example.com/watch?v=dQw4w9WgXcQ", "https://youtube.com/watch"],
)
async def test_get_video_rejects_unrecognised_input(client: Client, id_or_url: str):
    with pytest.raises(ToolError, match="video ID or URL"):
        await client.call_tool("get_video", {"id_or_url": id_or_url})


async def test_get_video_unknown_video_is_a_clear_error(client: Client):
    with pytest.raises(ToolError, match="No video found.*aaaaaaaaaaa"):
        await client.call_tool("get_video", {"id_or_url": "aaaaaaaaaaa"})


async def test_second_call_is_served_from_cache(client: Client, data_api: FakeDataApi):
    first = await client.call_tool("get_video", {"id_or_url": "dQw4w9WgXcQ"})
    second = await client.call_tool("get_video", {"id_or_url": "https://youtu.be/dQw4w9WgXcQ"})

    assert second.structured_content == first.structured_content
    assert data_api.calls == [["dQw4w9WgXcQ"]]


async def test_cache_survives_a_server_restart(
    make_server: Callable[..., FastMCP], data_api: FakeDataApi
):
    async with Client(make_server(data_api)) as c:
        await c.call_tool("get_video", {"id_or_url": "dQw4w9WgXcQ"})
    async with Client(make_server(FakeDataApi())) as c:
        result = await c.call_tool("get_video", {"id_or_url": "dQw4w9WgXcQ"})

    assert result.structured_content is not None
    assert result.structured_content["title"] == "Never Gonna Give You Up"
