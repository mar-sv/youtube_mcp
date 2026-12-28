from collections.abc import Callable
from pathlib import Path

import pytest
from fastmcp import Client, FastMCP

from tests.fakes import RICK, FakeClock, FakeDataApi, FakeEmbedder, FakeSession, run_now
from youtube_mcp.data_api import DataApi
from youtube_mcp.embedder import Embedder, Runner
from youtube_mcp.server import Clock, create_server
from youtube_mcp.session import YouTubeSession
from youtube_mcp.store import Store
from youtube_mcp.suggest import SuggestSettings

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
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def make_server(
    tmp_path: Path, session: FakeSession, clock: FakeClock, embedder: FakeEmbedder
) -> MakeServer:
    def make(
        data_api: DataApi | None = None,
        session_: YouTubeSession = session,
        clock_: Clock = clock,
        embedder_: Embedder = embedder,
        runner: Runner = run_now,
        suggest: SuggestSettings | None = None,
        store: Callable[[Path], Store] = Store,
    ) -> FastMCP:
        return create_server(
            store=store(tmp_path / "youtube_mcp.db"),
            session=session_,
            data_api=data_api or FakeDataApi(),
            clock=clock_,
            embedder=embedder_,
            runner=runner,
            suggest=suggest,
        )

    return make


@pytest.fixture
async def client(make_server: MakeServer, data_api: FakeDataApi):
    async with Client(make_server(data_api)) as c:
        yield c
