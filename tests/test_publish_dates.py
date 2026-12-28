"""Details cached before publish dates were fetched (#29) are fetched again when the
video is next needed, never all at once."""

import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from fastmcp import Client

from tests.conftest import MakeServer
from tests.fakes import FakeDataApi, FakeEmbedder, FakeSession, entry, video
from youtube_mcp.data_api import QuotaExceeded, VideoDetails
from youtube_mcp.store import Store

PUBLISHED = datetime(2024, 6, 1, 12, tzinfo=UTC)
QUERY = "trail running"


def dated(id: str, title: str = "", channel: str = "Some Channel") -> VideoDetails:
    return video(id, title, channel).model_copy(
        update={"published_at": PUBLISHED, "topics": ["Running"]}
    )


def cache_undated(path: Path, *videos: VideoDetails) -> None:
    """Cache `videos` as a version before #29 did: without a publish date."""
    Store(path)  # create the schema
    db = sqlite3.connect(path)
    with db:
        db.executemany(
            "INSERT INTO video_details (id, details, fetched_at) VALUES (?, ?, '2025-01-01')",
            [(v.id, v.model_dump_json(exclude={"published_at"})) for v in videos],
        )
    db.close()


async def search(c: Client) -> dict:
    result = await c.call_tool("search_youtube", {"query": QUERY, "include_seen": True})
    assert result.structured_content is not None
    return result.structured_content


class CountingRunner:
    """Runner that runs each job straight away and counts them."""

    def __init__(self) -> None:
        self.jobs = 0

    def __call__(self, job: Callable[[], None]) -> None:
        self.jobs += 1
        job()


async def test_a_video_cached_without_a_publish_date_is_fetched_again_once_when_listed(
    tmp_path: Path, make_server: MakeServer
):
    cache_undated(tmp_path / "youtube_mcp.db", dated("undated0001"))
    api = FakeDataApi([dated("undated0001")], results={QUERY: ["undated0001"]})
    async with Client(make_server(api)) as c:
        first = await search(c)
        second = await search(c)

    assert api.calls == [["undated0001"]]
    assert first["items"][0]["published_on"] == "2024-06-01"
    assert second["items"][0]["published_on"] == "2024-06-01"


async def test_only_listed_videos_are_fetched_again_never_every_taste_signal(
    tmp_path: Path, make_server: MakeServer, session: FakeSession
):
    session.watch(*(entry(f"watched{n:04d}", f"Trail running {n}") for n in range(3)))
    cache_undated(tmp_path / "youtube_mcp.db", *(dated(f"watched{n:04d}") for n in range(3)))
    api = FakeDataApi(
        [dated(f"watched{n:04d}") for n in range(3)], results={QUERY: ["watched0001"]}
    )
    async with Client(make_server(api)) as c:
        await c.call_tool("refresh", {})
        refreshed = list(api.calls)
        await search(c)

    assert refreshed == []
    assert api.calls == [["watched0001"]]


async def test_a_failed_refetch_still_serves_the_cached_details(
    tmp_path: Path, make_server: MakeServer
):
    cache_undated(tmp_path / "youtube_mcp.db", dated("undated0001", "Cached title"))
    api = FakeDataApi(results={QUERY: ["undated0001"]})
    api.error = QuotaExceeded()
    async with Client(make_server(api)) as c:
        found = await c.call_tool("get_video", {"id_or_url": "undated0001"})
        api.error = None  # search works; the details refetch fails
        api.get_videos = failing  # type: ignore[method-assign]
        listed = await search(c)

    assert found.structured_content is not None
    assert found.structured_content["title"] == "Cached title"
    assert [(i["title"], i["published_on"]) for i in listed["items"]] == [("Cached title", None)]


def failing(ids: list[str]) -> list[VideoDetails]:
    raise QuotaExceeded()


async def test_a_video_gone_on_refetch_keeps_its_cached_details_and_is_not_asked_again(
    tmp_path: Path, make_server: MakeServer
):
    cache_undated(tmp_path / "youtube_mcp.db", dated("deleted0001", "Cached title"))
    api = FakeDataApi(results={QUERY: ["deleted0001"]})
    async with Client(make_server(api)) as c:
        first = await search(c)
        await search(c)

    assert [i["title"] for i in first["items"]] == ["Cached title"]
    assert api.calls == [["deleted0001"]]


async def test_refetching_a_taste_signal_with_unchanged_topics_and_tags_embeds_nothing_again(
    tmp_path: Path, make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(entry("watched0001", "Trail running"))
    cache_undated(tmp_path / "youtube_mcp.db", dated("watched0001"))
    api = FakeDataApi([dated("watched0001")], results={QUERY: ["watched0001"]})
    runner = CountingRunner()
    async with Client(make_server(api, runner=runner)) as c:
        await c.call_tool("refresh", {})
        jobs, embedded = runner.jobs, list(embedder.embedded)
        await search(c)

    assert api.calls == [["watched0001"]]
    assert runner.jobs == jobs
    assert embedder.embedded == embedded


async def test_refetched_details_with_new_topics_are_embedded(
    tmp_path: Path, make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(entry("watched0001", "Trail running", "Runner"))
    cache_undated(tmp_path / "youtube_mcp.db", dated("watched0001"))
    retagged = dated("watched0001").model_copy(update={"topics": ["Running", "Hiking"]})
    api = FakeDataApi([retagged], results={QUERY: ["watched0001"]})
    async with Client(make_server(api)) as c:
        await c.call_tool("refresh", {})
        await search(c)

    assert embedder.embedded[-1] == "Trail running — Runner. Running, Hiking"
