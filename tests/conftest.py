from collections.abc import Callable
from pathlib import Path

import pytest
from fastmcp import Client, FastMCP

from tests.fakes import RICK, FakeClock, FakeDataApi, FakeSession
from youtube_mcp.data_api import DataApi
from youtube_mcp.server import Clock, create_server
from youtube_mcp.session import YouTubeSession
from youtube_mcp.store import Store

MakeServer = Callable[..., FastMCP]


@pytest.fixture
def data_api() -> FakeDataApi:
    return FakeDataApi([RICK])


@pytest.fixture
def session() -> FakeSession:
    return FakeSession()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def make_server(tmp_path: Path, session: FakeSession, clock: FakeClock) -> MakeServer:
    def make(
        data_api: DataApi | None = None,
        session_: YouTubeSession = session,
        clock_: Clock = clock,
    ) -> FastMCP:
        return create_server(
            store=Store(tmp_path / "youtube_mcp.db"),
            session=session_,
            data_api=data_api or FakeDataApi(),
            clock=clock_,
        )

    return make


@pytest.fixture
async def client(make_server: MakeServer, data_api: FakeDataApi):
    async with Client(make_server(data_api)) as c:
        yield c
