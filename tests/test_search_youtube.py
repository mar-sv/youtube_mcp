from datetime import UTC, datetime

import pytest
from fastmcp import Client, FastMCP

from tests.conftest import MakeServer
from tests.fakes import FakeDataApi, FakeSession, HeldRunner, entry, video

QUERY = "rust async"


def search_api(*videos, ids: list[str] | None = None) -> FakeDataApi:
    return FakeDataApi(videos, results={QUERY: ids or [v.id for v in videos]})


async def search(server: FastMCP, **args):
    async with Client(server) as c:
        result = await c.call_tool("search_youtube", {"query": QUERY, **args})
    assert result.structured_content is not None
    return result.structured_content


def ids(result) -> list[str]:
    return [i["id"] for i in result["items"]]


async def test_search_returns_concise_items_in_result_order(make_server: MakeServer):
    api = search_api(
        video("bbbbbbbbbbb", "Async Rust explained", "Rust Talks", 754),
        video("aaaaaaaaaaa", "Tokio deep dive", "Tokio", 3600),
    )

    result = await search(make_server(api))

    assert result["items"] == [
        {
            "id": "bbbbbbbbbbb",
            "title": "Async Rust explained",
            "channel": "Rust Talks",
            "duration_seconds": 754,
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


async def test_seen_videos_are_left_out_unless_include_seen(
    make_server: MakeServer, session: FakeSession
):
    session.watch(entry("aaaaaaaaaaa", "Tokio deep dive"))
    api = search_api(video("aaaaaaaaaaa"), video("bbbbbbbbbbb"))

    default = await search(make_server(api))
    included = await search(make_server(api), include_seen=True)

    assert ids(default) == ["bbbbbbbbbbb"]
    assert "include_seen" in default["hint"]
    assert ids(included) == ["aaaaaaaaaaa", "bbbbbbbbbbb"]
    assert included["hint"] is None


async def test_video_watched_since_a_fresh_refresh_can_still_appear(
    make_server: MakeServer, session: FakeSession
):
    server = make_server(search_api(video("aaaaaaaaaaa"), video("bbbbbbbbbbb")))
    async with Client(server) as c:
        await c.call_tool("refresh", {})
        session.watch(entry("aaaaaaaaaaa", "Tokio deep dive"))
        fresh = await c.call_tool("search_youtube", {"query": QUERY})
    assert fresh.structured_content is not None
    assert ids(fresh.structured_content) == ["aaaaaaaaaaa", "bbbbbbbbbbb"]


async def test_include_seen_does_not_read_the_session(
    make_server: MakeServer, session: FakeSession
):
    await search(make_server(search_api(video("aaaaaaaaaaa"))), include_seen=True)

    assert session.history_reads == 0


async def test_expired_session_still_filters_stored_seen_videos_with_notice(
    make_server: MakeServer, session: FakeSession, clock
):
    session.watch(entry("aaaaaaaaaaa", "Tokio deep dive"))
    server = make_server(search_api(video("aaaaaaaaaaa"), video("bbbbbbbbbbb")))
    async with Client(server) as c:
        await c.call_tool("refresh", {})
        session.expired = True
        clock.advance(hours=2)
        result = await c.call_tool("search_youtube", {"query": QUERY})

    assert result.structured_content is not None
    assert ids(result.structured_content) == ["bbbbbbbbbbb"]
    assert "Firefox" in result.structured_content["notice"]


async def test_shorts_are_left_out_unless_include_shorts(make_server: MakeServer):
    api = search_api(
        video("short000059", duration=59),
        video("short000060", duration=60),
        video("long0000061", duration=61),
    )

    default = await search(make_server(api))
    included = await search(make_server(api), include_shorts=True)

    assert ids(default) == ["long0000061"]
    assert "include_shorts" in default["hint"]
    assert ids(included) == ["short000059", "short000060", "long0000061"]
    assert included["hint"] is None


async def test_unknown_duration_is_not_a_short(make_server: MakeServer):
    api = search_api(video("liveStream1", duration=None))

    result = await search(make_server(api))

    assert ids(result) == ["liveStream1"]
    assert result["items"][0]["duration_seconds"] is None


async def test_limit_cuts_results_with_a_hint(make_server: MakeServer):
    api = search_api(*(video(f"vid{n:08d}") for n in range(12)))

    default = await search(make_server(api))
    small = await search(make_server(api), limit=3)
    exact = await search(make_server(api), limit=12)

    assert len(default["items"]) == 10
    assert ids(small) == ["vid00000000", "vid00000001", "vid00000002"]
    assert "limit" in small["hint"]
    assert len(exact["items"]) == 12
    assert exact["hint"] is None


async def test_details_come_from_the_cache_and_missing_ones_in_one_batch(
    make_server: MakeServer,
):
    api = search_api(video("aaaaaaaaaaa"), video("bbbbbbbbbbb"), video("ccccccccccc"))
    async with Client(make_server(api)) as c:
        await c.call_tool("get_video", {"id_or_url": "bbbbbbbbbbb"})
        await c.call_tool("search_youtube", {"query": QUERY})
        await c.call_tool("search_youtube", {"query": QUERY})

    assert api.calls == [["bbbbbbbbbbb"], ["aaaaaaaaaaa", "ccccccccccc"]]


async def test_videos_without_details_are_dropped(make_server: MakeServer):
    api = search_api(video("aaaaaaaaaaa"), ids=["gone0000000", "aaaaaaaaaaa"])

    assert ids(await search(make_server(api))) == ["aaaaaaaaaaa"]


async def test_seen_videos_cost_no_detail_lookup(make_server: MakeServer, session: FakeSession):
    session.watch(entry("aaaaaaaaaaa", "Seen"))
    api = search_api(video("aaaaaaaaaaa"), video("bbbbbbbbbbb"))

    # Held: the background job fetches Taste signals' details, which is not the tool's spend.
    await search(make_server(api, runner=HeldRunner()))

    assert api.calls == [["bbbbbbbbbbb"]]


async def test_no_results_is_an_empty_list(make_server: MakeServer):
    result = await search(make_server(FakeDataApi()))

    assert result == {"items": [], "hint": None, "notice": None}


async def test_items_carry_publish_date_and_a_short_description_without_links_or_sponsors(
    make_server: MakeServer,
):
    described = video("ccccccccccc", "Async Rust explained", "Rust Talks").model_copy(
        update={
            "published_at": datetime(2025, 3, 4, 18, 30, tzinfo=UTC),
            "description": (
                "We build an async runtime from scratch, step by step.\n"
                "Code: https://example.com/runtime\n"
                "\n"
                "This video is sponsored by Acme VPN. Use code RUST for 20% off!\n"
                "Support the channel on Patreon: https://patreon.example/rusttalks\n"
                "Then we look at wakers www.example.org/wakers and pinning."
            ),
        }
    )

    result = await search(make_server(search_api(described)))

    (item,) = result["items"]
    assert item["published_on"] == "2025-03-04"
    assert item["description"] == (
        "We build an async runtime from scratch, step by step. Then we look at wakers and pinning."
    )


@pytest.mark.parametrize(
    ("description", "short"),
    [
        ("A merchant ship crosses the Atlantic in winter.",) * 2,
        ("Why your promotion depends on visibility at work.",) * 2,
        ("How Facebook built its data centres, and what it cost.",) * 2,
        ("The missing links in human evolution explained.",) * 2,
        ("Instagram changed how we share photos. Here is how.",) * 2,
        (
            "In this video we cover async Rust in depth. If you enjoy it, please subscribe!",
            "In this video we cover async Rust in depth.",
        ),
        (
            "We bake rye bread. Follow me on Instagram for more! Find us on Discord. "
            "Grab the merch in the shop. Links in the description.",
            "We bake rye bread.",
        ),
    ],
)
async def test_only_promotion_is_cut_from_a_description_ordinary_text_stays(
    make_server: MakeServer, description: str, short: str
):
    described = video("ccccccccccc").model_copy(update={"description": description})

    result = await search(make_server(search_api(described)))

    assert result["items"][0]["description"] == short


async def test_a_long_description_is_cut_at_a_word_to_200_characters(make_server: MakeServer):
    wordy = video("ccccccccccc").model_copy(update={"description": "word " * 100})

    result = await search(make_server(search_api(wordy)))

    (item,) = result["items"]
    assert item["description"] == " ".join(["word"] * 39) + "…"
    assert len(item["description"]) <= 200
