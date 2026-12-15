"""Taste profile: get_taste_profile through the MCP interface."""

from datetime import date

from fastmcp import Client

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeSession, entry
from youtube_mcp.session import HistoryEntry


def short(id: str, channel: str, *, duration: int | None = 45, shorts_url: bool = False):
    url = f"https://www.youtube.com/{'shorts/' if shorts_url else 'watch?v='}{id}"
    return HistoryEntry(
        id=id,
        title="A Short",
        channel=channel,
        url=url,
        duration_seconds=duration,
        music_play=False,
        short=True,
    )


async def profile(c: Client) -> dict:
    result = await c.call_tool("get_taste_profile", {})
    assert result.structured_content is not None
    return result.structured_content


async def test_ranks_channels_by_how_much_they_are_watched_with_counts_and_last_seen(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(
        entry("aaaaaaaaaa1", "Async in depth", "No Boilerplate", watch_day=date(2025, 12, 30)),
        entry("aaaaaaaaaa2", "Traits explained", "No Boilerplate", watch_day=date(2025, 12, 29)),
        entry("bbbbbbbbbb1", "Bread basics", "Joshua Weissman", watch_day=date(2025, 11, 3)),
        entry("bbbbbbbbbb2", "Bagels", "Joshua Weissman"),
        entry("ccccccccccc", "Unknown day", "Day Unknown"),
    )
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        clock.advance(days=1)
        session.watch(
            entry("aaaaaaaaaa3", "Macros explained", "No Boilerplate", watch_day=date(2026, 1, 2))
        )
        await c.call_tool("refresh", {})
        found = await profile(c)

    assert [(ch["channel"], ch["watched"], ch["liked"]) for ch in found["channels"]] == [
        ("No Boilerplate", 3, 0),
        ("Joshua Weissman", 2, 0),
        ("Day Unknown", 1, 0),
    ]
    assert [ch["last_seen"] for ch in found["channels"]] == ["2026-01-02", "2025-11-03", None]
    assert found["notice"] is None


async def test_recent_viewing_outweighs_old_viewing(make_server: MakeServer, session: FakeSession):
    session.watch(*(entry(f"old{n:08d}", f"Old video {n}", "Old Favourite") for n in range(4)))
    session.watch(*(entry(f"mid{n:08d}", f"Filler {n}", f"Filler {n}") for n in range(600)))
    session.watch(*(entry(f"new{n:08d}", f"New video {n}", "New Love") for n in range(3)))
    async with Client(make_server()) as c:
        found = await profile(c)

    top = found["channels"][0]
    assert (top["channel"], top["watched"]) == ("New Love", 3)  # Old Favourite has 4


async def test_a_liked_video_counts_more_than_plain_watches(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("aaaaaaaaaa1", "Watched once", "Often Watched"),
        entry("aaaaaaaaaa2", "Watched twice", "Often Watched"),
    )
    session.like(entry("bbbbbbbbbb1", "Loved it", "Once Liked"))
    async with Client(make_server()) as c:
        found = await profile(c)

    assert found["channels"] == [
        {"channel": "Once Liked", "watched": 0, "liked": 1, "last_seen": None},
        {
            "channel": "Often Watched",
            "watched": 2,
            "liked": 0,
            "last_seen": None,
        },
    ]


async def test_shorts_and_music_plays_do_not_count(make_server: MakeServer, session: FakeSession):
    session.watch(
        entry("aaaaaaaaaa1", "A long video", "Long Form"),
        entry("sssssssss00", "Flagged Short", "Shorty", short=True),
        short("sssssssss01", "Shorty"),
        short("sssssssss02", "Shorty", duration=None, shorts_url=True),
        entry("mmmmmmmmm01", "A song", "Singer - Topic", music_play=True),
    )
    session.like(
        short("sssssssss03", "Shorty"),
        entry("mmmmmmmmm02", "Another song", "Singer - Topic", music_play=True),
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    assert [ch["channel"] for ch in found["channels"]] == ["Long Form"]


async def test_topics_are_recurring_title_words_without_filler_or_channel_names(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        entry("aaaaaaaaaa1", "Rust async explained", "No Boilerplate"),
        entry("aaaaaaaaaa2", "Why Rust traits matter", "No Boilerplate"),
        entry("aaaaaaaaaa3", "Fireship: Rust in 100 seconds", "Fireship"),
        entry("aaaaaaaaaa4", "Fireship: Go explained", "Fireship"),
        entry("aaaaaaaaaa5", "Sourdough bread basics", "Joshua Weissman"),
        entry("aaaaaaaaaa6", "Easy SOURDOUGH starter", "Joshua Weissman"),
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    assert found["topics"] == [
        {"topic": "rust", "videos": 3},
        {"topic": "sourdough", "videos": 2},
    ]


async def test_output_stays_small_with_a_long_history(
    make_server: MakeServer, session: FakeSession
):
    words = [f"topic{chr(97 + a)}{chr(97 + b)}" for a in range(26) for b in range(26)]
    session.watch(
        *(entry(f"v{n:010d}", f"{words[n]} {words[n + 1]}", f"Channel {n}") for n in range(500))
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    assert len(found["channels"]) == 10
    assert len(found["topics"]) == 15


async def test_refreshes_first_only_when_stale(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    async with Client(make_server()) as c:
        await profile(c)  # never refreshed: refreshes
        session.watch(entry("aaaaaaaaaa1", "Fresh watch", "Fresh Channel"))
        clock.advance(minutes=60)
        not_yet = await profile(c)
        clock.advance(seconds=1)
        stale = await profile(c)

    assert session.history_reads == 2
    assert not_yet["channels"] == []
    assert [ch["channel"] for ch in stale["channels"]] == ["Fresh Channel"]


async def test_expired_session_still_profiles_stored_data_with_notice(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(entry("aaaaaaaaaa1", "Stored watch", "Stored Channel"))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        session.expired = True
        clock.advance(hours=2)
        found = await profile(c)

    assert [ch["channel"] for ch in found["channels"]] == ["Stored Channel"]
    assert "open Firefox and visit YouTube" in found["notice"]
