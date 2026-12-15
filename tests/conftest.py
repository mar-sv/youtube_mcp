from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastmcp import Client, FastMCP

from tests.fakes import RICK, FakeDataApi, FakeSession
from youtube_mcp.server import create_server
from youtube_mcp.store import Store


@pytest.fixture
def data_api() -> FakeDataApi:
    return FakeDataApi([RICK])


@pytest.fixture
def make_server(tmp_path: Path) -> Callable[..., FastMCP]:
    def make(data_api: object) -> FastMCP:
        return create_server(
            store=Store(tmp_path / "youtube_mcp.db"),
            session=FakeSession(),
            data_api=data_api,  # type: ignore[arg-type]
            clock=lambda: datetime(2026, 1, 1, tzinfo=UTC),
        )

    return make


@pytest.fixture
async def client(make_server: Callable[..., FastMCP], data_api: FakeDataApi):
    async with Client(make_server(data_api)) as c:
        yield c
