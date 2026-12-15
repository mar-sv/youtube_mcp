from collections.abc import Callable

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from tests.fakes import FakeDataApi
from youtube_mcp.data_api import ApiKeyInvalid, ApiKeyMissing, DataApiError, QuotaExceeded


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (ApiKeyMissing(), "YOUTUBE_API_KEY"),
        (ApiKeyInvalid(), "YOUTUBE_API_KEY"),
        (QuotaExceeded(), "quota"),
    ],
)
async def test_data_api_setup_errors_say_how_to_fix(
    make_server: Callable[..., FastMCP], error: DataApiError, hint: str
):
    async with Client(make_server(FakeDataApi(error=error))) as c:
        with pytest.raises(ToolError, match=hint) as raised:
            await c.call_tool("get_video", {"id_or_url": "dQw4w9WgXcQ"})

    assert str(error) in str(raised.value)


class ExplodingDataApi:
    def get_videos(self, ids: list[str]):
        raise RuntimeError("secret internal detail")


async def test_unexpected_errors_are_masked(make_server: Callable[..., FastMCP]):
    async with Client(make_server(ExplodingDataApi())) as c:
        with pytest.raises(ToolError) as raised:
            await c.call_tool("get_video", {"id_or_url": "dQw4w9WgXcQ"})

    assert "secret internal detail" not in str(raised.value)


@pytest.mark.parametrize(
    ("error", "hint"),
    [(ApiKeyMissing(), "YOUTUBE_API_KEY is not set"), (QuotaExceeded(), "quota")],
)
async def test_search_setup_errors_say_how_to_fix(
    make_server: Callable[..., FastMCP], error: DataApiError, hint: str
):
    async with Client(make_server(FakeDataApi(error=error))) as c:
        with pytest.raises(ToolError, match=hint):
            await c.call_tool("search_youtube", {"query": "rust"})
