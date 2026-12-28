"""Themes from richer text (#24): Taste signals' details (topics, tags) are fetched in the
background and embedded with title and channel; groups about one subject are merged."""

import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path

import httpx
from fastmcp import Client

from tests.conftest import MakeServer
from tests.fakes import FakeDataApi, FakeEmbedder, FakeSession, entry, video
from youtube_mcp.data_api import ApiKeyMissing, HttpDataApi, QuotaExceeded, VideoDetails
from youtube_mcp.store import Store


async def profile(c: Client) -> dict:
    result = await c.call_tool("get_taste_profile", {})
    assert result.structured_content is not None
    return result.structured_content


def details(id: str, topics: list[str], tags: list[str]) -> VideoDetails:
    return video(id).model_copy(update={"topics": topics, "tags": tags})


def terse(n: int):
    """A Watch history entry whose title names no subject."""
    return entry(f"terse{n:06d}", f"King of the desert {n}", f"Film {n}")


async def test_a_signals_topics_and_tags_are_embedded_with_its_title_and_channel(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(terse(0))
    tags = [f"tag{n}" for n in range(12)]
    api = FakeDataApi([details("terse000000", ["Physical fitness", "Running"], tags)])
    async with Client(make_server(api)) as c:
        await c.call_tool("refresh", {})

    assert embedder.embedded == [
        "King of the desert 0 — Film 0. Physical fitness, Running. "
        + ", ".join(f"tag{n}" for n in range(10))
    ]


async def test_terse_titles_join_their_subjects_theme_through_their_topics(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(terse(n) for n in range(6)))
    api = FakeDataApi([details(f"terse{n:06d}", ["Running"], []) for n in range(6)])
    async with Client(make_server(FakeDataApi(error=QuotaExceeded()))) as c:
        without = await profile(c)
    async with Client(make_server(api)) as c:
        with_details = await profile(c)

    assert without["themes"] == []
    assert [t["videos"] for t in with_details["themes"]] == [6]


async def test_without_a_key_signals_are_embedded_from_title_and_channel(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(*(entry(f"run{n:08d}", f"Trail running {n}", f"Runner {n}") for n in range(5)))
    async with Client(make_server(FakeDataApi(error=ApiKeyMissing()))) as c:
        found = await profile(c)

    assert sorted(embedder.embedded) == [f"Trail running {n} — Runner {n}" for n in range(5)]
    assert [t["videos"] for t in found["themes"]] == [5]
    assert found["notice"] is None


async def test_only_signals_whose_details_arrive_later_are_embedded_again(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(terse(0), terse(1))
    async with Client(make_server(FakeDataApi(error=QuotaExceeded()))) as c:
        await c.call_tool("refresh", {})
    first = list(embedder.embedded)
    api = FakeDataApi([details("terse000001", ["Running"], [])])
    async with Client(make_server(api)) as c:
        await profile(c)

    assert sorted(first) == ["King of the desert 0 — Film 0", "King of the desert 1 — Film 1"]
    assert embedder.embedded[len(first) :] == ["King of the desert 1 — Film 1. Running"]


async def test_details_are_fetched_once_in_batches_and_unavailable_videos_not_asked_again(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(terse(n) for n in range(60)))
    api = FakeDataApi([details(f"terse{n:06d}", ["Film"], []) for n in range(1, 60)])
    async with Client(make_server(api)) as c:
        await c.call_tool("refresh", {})
    asked = list(api.calls)
    async with Client(make_server(api)) as c:
        await profile(c)

    assert [len(batch) for batch in asked] == [50, 10]
    assert "terse000059" in asked[1]  # last in the feed: the newest are fetched first
    assert api.calls == asked  # nothing asked again, not even the unavailable video


async def test_a_quota_error_leaves_themes_built_from_title_and_channel(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(entry(f"run{n:08d}", f"Trail running {n}", f"Runner {n}") for n in range(5)))
    async with Client(make_server(FakeDataApi(error=QuotaExceeded()))) as c:
        found = await profile(c)

    assert [t["videos"] for t in found["themes"]] == [5]


async def test_groups_about_one_subject_are_merged_into_one_theme(
    make_server: MakeServer, session: FakeSession
):
    # Two dense groups sharing 4 of 5 subject words: centroid cosine ~0.79, one subject.
    shared = "running subject10 subject11 subject12"
    bread = "bread subject20 subject21"
    session.watch(
        *(entry(f"aaa{n:08d}", f"{shared} subject13 {n}", f"A {n}") for n in range(5)),
        *(entry(f"bbb{n:08d}", f"{shared} subject14 {n}", f"B {n}") for n in range(5)),
        # Sharing 3 of 4 words with each other: ~0.73, two subjects.
        *(entry(f"ccc{n:08d}", f"{bread} subject22 {n}", f"C {n}") for n in range(5)),
        *(entry(f"ddd{n:08d}", f"{bread} subject23 {n}", f"D {n}") for n in range(5)),
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    assert sorted(t["videos"] for t in found["themes"]) == [5, 5, 10]


async def test_vectors_stored_before_texts_were_recorded_are_redone_as_their_title_may_have_changed(
    tmp_path: Path, make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(entry("retitled001", "Old title", "Runner"))
    async with Client(make_server(FakeDataApi(error=ApiKeyMissing()))) as c:
        await c.call_tool("refresh", {})
    db = sqlite3.connect(tmp_path / "youtube_mcp.db")
    with db:  # as stored by the version before #24, after the video was retitled
        db.execute("ALTER TABLE embeddings DROP COLUMN text")
        db.execute("UPDATE watch_history SET title = 'New title'")
    db.close()

    assert Store(tmp_path / "youtube_mcp.db").missing_embeddings(embedder.model) == [
        ("retitled001", "New title — Runner")
    ]
    assert Store(tmp_path / "youtube_mcp.db").embeddings(embedder.model).keys() == {"retitled001"}


async def test_details_cached_before_topics_existed_are_fetched_again(
    tmp_path: Path, make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    path = tmp_path / "youtube_mcp.db"
    session.watch(terse(0))
    old = video("terse000000").model_dump_json(exclude={"topics"})
    db = sqlite3.connect(path)
    Store(path)  # create the schema, then make it a Store from before #24
    with db:
        db.execute("ALTER TABLE embeddings DROP COLUMN text")
        db.execute(
            "INSERT INTO video_details (id, details, fetched_at) VALUES (?, ?, '2025-01-01')",
            ("terse000000", old),
        )
    db.close()
    api = FakeDataApi([details("terse000000", ["Running"], [])])
    async with Client(make_server(api)) as c:
        await c.call_tool("refresh", {})

    assert api.calls == [["terse000000"]]
    assert embedder.embedded == ["King of the desert 0 — Film 0. Running"]


async def test_details_cached_before_vectors_existed_are_fetched_again_and_kept_meanwhile(
    tmp_path: Path, make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    path = tmp_path / "youtube_mcp.db"
    session.watch(terse(0))
    old = video("terse000000").model_dump_json(exclude={"topics"})
    db = sqlite3.connect(path)
    Store(path)  # create the schema, then make it a Store from before the embeddings table
    with db:
        db.execute("DROP TABLE embeddings")
        db.execute(
            "INSERT INTO video_details (id, details, fetched_at) VALUES (?, ?, '2025-01-01')",
            ("terse000000", old),
        )
    db.close()
    async with Client(make_server(FakeDataApi(error=QuotaExceeded()))) as c:
        await c.call_tool("refresh", {})
        kept = await c.call_tool("get_video", {"id_or_url": "terse000000"})
    api = FakeDataApi([details("terse000000", ["Running"], [])])
    async with Client(make_server(api)) as c:
        await profile(c)

    assert kept.structured_content is not None
    assert kept.structured_content["title"] == "Video terse000000"
    assert api.calls == [["terse000000"]]
    assert embedder.embedded[-1] == "King of the desert 0 — Film 0. Running"


async def test_details_of_liked_shorts_never_watched_are_not_fetched(
    make_server: MakeServer, session: FakeSession
):
    session.watch(entry("watched0001", "Trail running", "Runner"))
    session.watch(entry("watchshort1", "Quick tip", "Runner", short=True))
    session.like(entry("likedshort1", "Funny clip", "Clips", short=True))
    session.like(entry("liked000001", "Loved bagels", "Baker"))
    api = FakeDataApi()
    async with Client(make_server(api)) as c:
        await c.call_tool("refresh", {})

    assert sorted(i for batch in api.calls for i in batch) == [
        "liked000001",
        "watched0001",
        "watchshort1",
    ]


class QuotaAfter(FakeDataApi):
    """Answers `calls` batches, then reports the quota used up."""

    def __init__(self, videos: list[VideoDetails], calls: int):
        super().__init__(videos)
        self.left = calls

    def get_videos(self, ids: list[str]) -> list[VideoDetails]:
        if self.left == 0:
            raise QuotaExceeded()
        self.left -= 1
        return super().get_videos(ids)


async def test_details_fetched_before_the_quota_ran_out_are_kept_and_the_rest_fetched_later(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(*(terse(n) for n in range(60)))
    known = [details(f"terse{n:06d}", ["Running"], []) for n in range(60)]
    async with Client(make_server(QuotaAfter(known, calls=1))) as c:
        await c.call_tool("refresh", {})
    with_topics = sum(t.endswith(". Running") for t in embedder.embedded)
    later = FakeDataApi(known)
    async with Client(make_server(later)) as c:
        await profile(c)

    assert with_topics == 50
    assert [len(batch) for batch in later.calls] == [10]
    assert sum(t.endswith(". Running") for t in embedder.embedded) == 60


async def test_a_failing_data_api_never_puts_the_key_in_the_log(
    make_server: MakeServer, session: FakeSession, caplog
):
    session.watch(*(entry(f"run{n:08d}", f"Trail running {n}", f"Runner {n}") for n in range(5)))
    api = HttpDataApi(
        "SECRETKEY", transport=httpx.MockTransport(lambda request: httpx.Response(503))
    )
    with caplog.at_level(logging.DEBUG):
        async with Client(make_server(api)) as c:
            found = await profile(c)

    assert [t["videos"] for t in found["themes"]] == [5]
    assert "HTTP 503" in caplog.text
    assert "SECRETKEY" not in caplog.text


class CountingRunner:
    """Runner that runs each job straight away and counts them."""

    def __init__(self) -> None:
        self.jobs = 0

    def __call__(self, job: Callable[[], None]) -> None:
        self.jobs += 1
        job()


async def test_details_a_tool_fetches_for_a_taste_signal_are_embedded_without_a_refresh(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(terse(0))
    api = FakeDataApi([details("terse000000", ["Running"], [])], error=QuotaExceeded())
    async with Client(make_server(api)) as c:
        await c.call_tool("refresh", {})  # the background fetch fails: title only
        api.error = None
        await c.call_tool("get_video", {"id_or_url": "terse000000"})

    assert embedder.embedded[-1] == "King of the desert 0 — Film 0. Running"


async def test_tools_start_no_background_job_when_no_taste_signal_got_new_details(
    make_server: MakeServer, session: FakeSession
):
    session.watch(terse(0))
    api = FakeDataApi([details("terse000000", ["Running"], []), video("other000001")])
    runner = CountingRunner()
    async with Client(make_server(api, runner=runner)) as c:
        await c.call_tool("refresh", {})
        jobs = runner.jobs
        await c.call_tool("get_video", {"id_or_url": "terse000000"})  # cached
        await c.call_tool("get_video", {"id_or_url": "other000001"})  # not a Taste signal

    assert runner.jobs == jobs
