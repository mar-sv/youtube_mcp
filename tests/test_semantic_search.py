"""Hybrid search_history: keyword matches first, then matches by meaning (via FakeEmbedder)."""

from fastmcp import Client

from tests.conftest import MakeServer
from tests.fakes import FakeEmbedder, FakeSession, HeldRunner, entry
from youtube_mcp.embedder import EmbedderUnavailable


async def search(c: Client, query: str, **args: object) -> dict:
    result = await c.call_tool("search_history", {"query": query, **args})
    assert result.structured_content is not None
    return result.structured_content


def ids(found: dict) -> list[str]:
    return [i["id"] for i in found["items"]]


async def test_query_with_no_shared_words_finds_videos_on_the_same_subject(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("moab0000001", "MOAB240 ultra: until I break", "Runner A"),
        entry("barkley0001", "Barkley Marathons explained", "Runner B"),
        entry("bake0000001", "Sourdough bread for beginners", "Baker"),
        entry("cats0000001", "Cat compilation", "Cats"),
    )
    async with Client(make_server()) as c:
        found = await search(c, "trail running")

    assert set(ids(found)) == {"moab0000001", "barkley0001"}
    assert found["hint"] is None
    moab = next(i for i in found["items"] if i["id"] == "moab0000001")
    assert moab["title"] == "MOAB240 ultra: until I break"
    assert moab["url"] == "https://www.youtube.com/watch?v=moab0000001"


async def test_keyword_and_channel_matches_come_before_closer_meaning_matches(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("ultra000001", "My first ultra", "Runner A"),
        # Mixed subject: further in meaning from "running" than the ultra video.
        entry("starter0001", "Running out of sourdough starter", "Baker"),
        entry("club0000001", "Cat compilation", "Running Club"),
    )
    async with Client(make_server()) as c:
        found = await search(c, "running")

    assert set(ids(found)[:2]) == {"starter0001", "club0000001"}
    assert ids(found)[2:] == ["ultra000001"]


async def test_meaning_matches_are_best_first(make_server: MakeServer, session: FakeSession):
    session.watch(
        entry("mixed000001", "Ultra baking marathon", "Baker"),
        entry("ultra000001", "My first ultra", "Runner A"),
    )
    async with Client(make_server()) as c:
        found = await search(c, "trail")

    assert ids(found) == ["ultra000001", "mixed000001"]


async def test_no_duplicates_and_limit_and_hint_count_both_kinds(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        *(entry(f"kw{n:09d}", f"Running drill {n}", f"Coach {n}") for n in range(3)),
        *(entry(f"sem{n:08d}", f"Ultra race {n}", f"Runner {n}") for n in range(3)),
    )
    async with Client(make_server()) as c:
        four = await search(c, "running", limit=4)
        six = await search(c, "running", limit=6)
        fifty = await search(c, "running", limit=50)

    assert ids(four)[:3] == ids(six)[:3]
    assert {i[:2] for i in ids(four)[:3]} == {"kw"}
    assert len(ids(four)) == 4 and four["hint"] and "more" in four["hint"]
    assert len(ids(six)) == len(set(ids(six))) == 6 and six["hint"] is None
    assert ids(fifty) == ids(six)


async def test_keyword_only_while_vectors_are_being_built(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("running0001", "Running drills", "Coach"),
        entry("ultra000001", "My first ultra", "Runner A"),
    )
    runner = HeldRunner()
    async with Client(make_server(runner=runner)) as c:
        building = await search(c, "running")
        runner.run()
        ready = await search(c, "running")

    assert ids(building) == ["running0001"]
    assert ids(ready) == ["running0001", "ultra000001"]


async def test_keyword_only_when_the_embedder_is_unavailable(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(
        entry("running0001", "Running drills", "Coach"),
        entry("ultra000001", "My first ultra", "Runner A"),
    )
    embedder.error = EmbedderUnavailable("model failed to load")
    async with Client(make_server()) as c:
        found = await search(c, "running")

    assert ids(found) == ["running0001"]
    assert found["notice"] is None


async def test_keyword_only_when_embedding_the_query_fails(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(
        entry("running0001", "Running drills", "Coach"),
        entry("ultra000001", "My first ultra", "Runner A"),
    )
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        embedder.error = RuntimeError("onnx crashed")
        found = await search(c, "running")

    assert ids(found) == ["running0001"]


async def test_shorts_are_found_by_meaning(make_server: MakeServer, session: FakeSession):
    session.watch(
        entry("short000001", "Ultra finish line", "Clips", short=True),
        entry("bake0000001", "Sourdough bread", "Baker"),
    )
    async with Client(make_server()) as c:
        found = await search(c, "marathon")

    assert ids(found) == ["short000001"]


async def test_liked_videos_never_watched_are_not_found(
    make_server: MakeServer, session: FakeSession
):
    session.watch(entry("ultra000001", "My first ultra", "Runner A"))
    session.like(entry("liked000001", "Trail ultra highlights", "Runner B"))
    async with Client(make_server()) as c:
        found = await search(c, "marathon")

    assert ids(found) == ["ultra000001"]


async def test_tool_description_says_it_matches_by_meaning(make_server: MakeServer):
    async with Client(make_server()) as c:
        tools = {t.name: t for t in await c.list_tools()}

    assert "meaning" in (tools["search_history"].description or "")
