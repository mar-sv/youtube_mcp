"""suggest_videos through the MCP interface: Candidates from the home feed, Up next and,
with a Request, a YouTube search, ranked by fit to the Request and taste, with variety
limits."""

import logging
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from numpy.typing import NDArray

from tests.conftest import MakeServer
from tests.fakes import (
    FakeClock,
    FakeDataApi,
    FakeEmbedder,
    FakeSession,
    entry,
    up_next,
    video,
)
from youtube_mcp.data_api import ApiKeyMissing, DataApiError, QuotaExceeded, VideoDetails
from youtube_mcp.embedder import EmbedderUnavailable
from youtube_mcp.session import HistoryEntry, UpNextEntry
from youtube_mcp.store import Store
from youtube_mcp.suggest import SuggestSettings

ON = SuggestSettings()


def cand(id: str, title: str, channel: str = "Some Channel", duration: int | None = 600):
    """A Candidate video: its home feed entry and its details."""
    return entry(id, title, channel), video(id, title, channel, duration)


def feed(session: FakeSession, *cands: tuple[HistoryEntry, VideoDetails]) -> FakeDataApi:
    """Put `cands` in the home feed, top first; returns a Data API that knows them."""
    session.home = [e for e, _ in cands]
    return FakeDataApi([v for _, v in cands])


def watched(n: int, title: str, channel: str = "", percent: int | None = 80) -> HistoryEntry:
    return entry(f"seen{n:07d}", title, channel or f"Watched {n}", watched_percent=percent)


async def suggest(c: Client, **args: object) -> dict:
    result = await c.call_tool("suggest_videos", args)
    assert result.structured_content is not None
    return result.structured_content


def ids(result: dict) -> list[str]:
    return [i["id"] for i in result["items"]]


async def test_the_tool_is_off_unless_turned_on(make_server: MakeServer):
    async with Client(make_server()) as c:
        off = {t.name for t in await c.list_tools()}
    async with Client(make_server(suggest=ON)) as c:
        tools = {t.name: t for t in await c.list_tools()}

    assert "suggest_videos" not in off
    tool = tools["suggest_videos"]
    assert tool.description and "about 5" in tool.description
    assert "offered 3 times" in tool.description and "30 days" in tool.description
    assert "Seen and Liked videos" in tool.description
    assert tool.annotations is not None and tool.annotations.read_only_hint is True
    props = tool.input_schema["properties"]
    assert {"request", "max_minutes"} <= set(props)  # the other inputs: test_suggest_inputs
    assert props["max_minutes"]["anyOf"][0]["minimum"] == 1
    assert tool.input_schema.get("required", []) == []


async def test_home_feed_candidates_come_back_as_suggestions_with_reasons(
    make_server: MakeServer, session: FakeSession
):
    session.home = [entry("home0000001", "Rust ownership"), entry("home0000002", "Cargo tips")]
    api = FakeDataApi(
        [video("home0000001", "Rust ownership", "Rusty"), video("home0000002", "Cargo tips")]
    )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert ids(found) == ["home0000001", "home0000002"]
    first = found["items"][0]
    assert first["title"] == "Rust ownership" and first["channel"] == "Rusty"
    assert first["url"] == "https://www.youtube.com/watch?v=home0000001"
    assert {"duration_seconds", "published_on", "description"} <= first.keys()
    assert all(i["reason"] for i in found["items"])


async def test_up_next_of_the_three_latest_videos_watched_most_of_adds_candidates(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        watched(1, "Barely opened", percent=10),
        watched(2, "Mostly watched A", percent=60),
        entry("seenshort01", "A Short", short=True),
        watched(3, "Unknown progress", percent=None),
        watched(4, "Mostly watched B", percent=50),
        watched(5, "Mostly watched C", percent=100),
        watched(6, "Mostly watched D", percent=90),
    )
    session.up_next_lists = {
        "seen0000002": [up_next("upnext00001"), up_next("both0000001")],
        "seen0000004": [up_next("upnext00002")],
        "seen0000005": [up_next("upnext00003")],
    }
    api = feed(session, cand("both0000001", "In both"), cand("home0000001", "Home only"))
    api.videos.update({i: video(i) for i in ("upnext00001", "upnext00002", "upnext00003")})
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert sorted(session.up_next_reads) == ["seen0000002", "seen0000004", "seen0000005"]
    assert set(ids(found)) == {
        "both0000001",
        "home0000001",
        "upnext00001",
        "upnext00002",
        "upnext00003",
    }
    both = next(i for i in found["items"] if i["id"] == "both0000001")
    assert "home feed #1" in both["reason"]
    assert "Up next of “Mostly watched A” #2" in both["reason"]
    assert found["notice"] is None


async def test_seen_and_liked_videos_and_shorts_never_appear(
    make_server: MakeServer, session: FakeSession
):
    session.watch(watched(1, "Seen it"))
    session.like(entry("liked000001", "Liked it"))
    by_link = entry("shortlink01", "Vertical").model_copy(
        update={"url": "https://www.youtube.com/shorts/shortlink01"}
    )
    api = feed(
        session,
        (watched(1, "Seen it"), video("seen0000001")),
        (entry("liked000001", "Liked it"), video("liked000001")),
        (by_link, video("shortlink01", duration=90)),
        cand("short000045", "Quick", duration=45),
        cand("keep0000001", "Keep"),
    )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert ids(found) == ["keep0000001"]
    assert not any("shortlink01" in call for call in api.calls)  # no quota on linked Shorts
    assert "2 Shorts" in found["hint"]


async def test_max_minutes_leaves_out_longer_videos_and_those_of_unknown_length(
    make_server: MakeServer, session: FakeSession
):
    api = feed(
        session,
        cand("long0000001", "Long", duration=20 * 60 + 1),
        cand("live0000001", "Live", duration=None),
        cand("fits0000001", "Fits", duration=20 * 60),
    )
    async with Client(make_server(api, suggest=ON)) as c:
        capped = await suggest(c, max_minutes=20)
        uncapped = await suggest(c)

    assert ids(capped) == ["fits0000001"]
    assert set(ids(uncapped)) == {"long0000001", "live0000001", "fits0000001"}


async def test_videos_like_those_watched_most_of_rank_above_unrelated_ones(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    api = feed(
        session,
        cand("other000001", "Assembling a desk"),
        cand("other000002", "City walk at night"),
        cand("runs0000001", "Ultra marathon in the mountains", "Hill Runner"),
    )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert ids(found) == ["runs0000001", "other000001", "other000002"]
    assert "Close to “Trail running day 0”, which you watched" in found["items"][0]["reason"]
    assert "Close to" not in found["items"][1]["reason"]


async def test_barely_watched_videos_have_no_effect_on_the_ranking(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        watched(1, "Sourdough bread basics", percent=10),
        watched(2, "Bagels at home", percent=10),
        watched(3, "Assembling a shelf"),
    )
    api = feed(
        session,
        cand("other000001", "City walk at night"),
        cand("bake0000001", "Baking sourdough loaves"),
    )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert ids(found) == ["other000001", "bake0000001"]


async def test_recently_watched_subjects_count_more(make_server: MakeServer, session: FakeSession):
    session.watch(
        *(watched(n, f"Sourdough bread {n}") for n in range(3)),  # newest
        *(watched(n, f"Trail running {n}") for n in range(3, 6)),
    )
    api = feed(
        session,
        cand("runs0000001", "Marathon race day"),
        cand("bake0000001", "Bagels at home"),
    )
    async with Client(make_server(api, suggest=SuggestSettings(recency_half_life=2))) as c:
        found = await suggest(c)

    assert ids(found) == ["bake0000001", "runs0000001"]


def known_channels(session: FakeSession, *channels: str) -> None:
    """Make `channels` watched before, with unrelated videos."""
    session.watch(*(watched(90 + n, f"Assorted clip {n}", ch) for n, ch in enumerate(channels)))


async def test_at_most_two_per_channel_unless_the_list_cant_be_filled_otherwise(
    make_server: MakeServer, session: FakeSession
):
    many = [cand(f"many{n:07d}", f"Clip subject{n}", "Prolific") for n in range(4)]
    others = [cand(f"othr{n:07d}", f"Clip subject{10 + n}", f"Other {n}") for n in range(8)]
    known_channels(session, "Prolific", *(f"Other {n}" for n in range(8)))
    async with Client(make_server(feed(session, *many, *others), suggest=ON)) as c:
        full = await suggest(c)
    session.home = [e for e, _ in many + others[:4]]
    async with Client(make_server(feed(session, *many, *others[:4]), suggest=ON)) as c:
        short = await suggest(c)

    assert len(full["items"]) == 10
    assert [i["channel"] for i in full["items"]].count("Prolific") == 2
    assert len(short["items"]) == 8  # only 6 within the limit: the other 2 fill the list
    filled = [i for i in short["items"] if "per-channel limit" in i["reason"]]
    assert [i["id"] for i in filled] == ["many0000002", "many0000003"]


async def test_at_most_three_per_theme_unless_the_list_cant_be_filled_otherwise(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}", f"Runner {n}") for n in range(7)))
    session.watch(*(watched(10 + n, f"Sourdough bread {n}", "Baker") for n in range(5)))
    runs = [cand(f"runs{n:07d}", f"Ultra marathon {n}", f"Runner {n}") for n in range(5)]
    others = [cand(f"othr{n:07d}", f"Clip subject{n}", f"Runner {n}") for n in range(7)]
    async with Client(make_server(feed(session, *runs, *others), suggest=ON)) as c:
        found = await suggest(c)
        profile = await c.call_tool("get_taste_profile", {})

    assert profile.structured_content and len(profile.structured_content["themes"]) == 2
    assert len(found["items"]) == 10
    assert sum(i["id"].startswith("runs") for i in found["items"]) == 3
    assert ids(found)[:3] == ["runs0000000", "runs0000001", "runs0000002"]


async def test_two_slots_go_to_channels_never_watched(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}", f"Runner {n}") for n in range(3)))
    familiar = [cand(f"fami{n:07d}", f"Trail run {n}", f"Runner {n % 6}") for n in range(12)]
    fresh = [cand(f"newc{n:07d}", f"Clip subject{n}", f"Newcomer {n}") for n in range(3)]
    known_channels(session, *(f"Runner {n}" for n in range(6)))
    async with Client(make_server(feed(session, *familiar, *fresh), suggest=ON)) as c:
        found = await suggest(c)

    assert len(found["items"]) == 10
    assert [i["id"] for i in found["items"] if i["id"].startswith("newc")] == [
        "newc0000000",
        "newc0000001",
    ]
    new = next(i for i in found["items"] if i["id"] == "newc0000000")
    assert "a channel you have never watched" in new["reason"]


async def test_a_failed_source_is_skipped_and_named_in_the_notice(
    make_server: MakeServer, session: FakeSession
):
    session.watch(watched(1, "Mostly watched A"), watched(2, "Mostly watched B"))
    session.up_next_lists = {"seen0000001": [up_next("upnext00001")]}  # B's is unreadable
    api = FakeDataApi([video("upnext00001")])
    session.home = []  # logged out: the home feed is empty
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert ids(found) == ["upnext00001"]
    assert "home feed" in found["notice"] and "open Firefox" in found["notice"]
    assert "Up next of “Mostly watched B”" in found["notice"]
    assert "Mostly watched A" not in found["notice"]


async def test_it_is_an_error_only_when_no_source_answers(
    make_server: MakeServer, session: FakeSession
):
    session.watch(watched(1, "Mostly watched A"))
    session.up_next_error = RuntimeError("boom")
    async with Client(make_server(suggest=ON)) as c:
        with pytest.raises(ToolError, match="home feed.*Up next of “Mostly watched A”"):
            await suggest(c)


class SlowUpNext(FakeSession):
    """A session whose Up next takes 31 seconds on the fake clock, then hangs until
    released: the call must return without waiting for it."""

    def __init__(self, clock: FakeClock):
        super().__init__()
        self.clock = clock
        self.release = threading.Event()
        self.finished = False

    def up_next(self, video_id: str) -> list[UpNextEntry]:
        self.clock.advance(seconds=31)
        self.release.wait(timeout=10)
        self.finished = True
        return super().up_next(video_id)


async def test_a_slow_source_cannot_hold_the_call_past_the_time_limit(
    make_server: MakeServer, clock: FakeClock
):
    slow = SlowUpNext(clock)
    slow.watch(watched(1, "Mostly watched A"))
    slow.up_next_lists = {"seen0000001": [up_next("upnext00001")]}
    api = feed(slow, cand("home0000001", "Home"))
    api.videos["upnext00001"] = video("upnext00001")
    try:
        async with Client(make_server(api, session_=slow, suggest=ON)) as c:
            found = await suggest(c)
            answered = not slow.finished
    finally:
        slow.release.set()

    assert answered
    assert ids(found) == ["home0000001"]
    assert "Up next of “Mostly watched A” (no answer in time)" in found["notice"]


class Hang:
    """Once armed, takes `seconds` on the fake clock, then hangs until released; then
    raises `error` if one is given."""

    def __init__(self, clock: FakeClock, seconds: float, error: Exception | None = None):
        self.clock, self.seconds, self.error = clock, seconds, error
        self.armed = False
        self.release = threading.Event()
        self.finished = False

    def __call__(self) -> None:
        if self.armed:
            self.clock.advance(seconds=self.seconds)
            self.release.wait(timeout=10)
            self.finished = True
            if self.error is not None:
                raise self.error

    def let_finish(self) -> None:
        """Release the hung job and wait for every job the call gave up on to end."""
        self.release.set()
        for t in threading.enumerate():
            if t.name == "youtube-mcp-suggest":
                t.join(timeout=10)


class SlowHistory(FakeSession):
    def __init__(self, hang: Hang):
        super().__init__()
        self.hang = hang

    def watch_history(self) -> Iterator[HistoryEntry]:
        self.hang()
        yield from super().watch_history()


class SlowDataApi(FakeDataApi):
    def __init__(self, hang: Hang, videos: Iterable[VideoDetails]):
        super().__init__(videos)
        self.hang = hang

    def get_videos(self, ids: list[str]) -> list[VideoDetails]:
        self.hang()
        return super().get_videos(ids)


class SlowEmbedder(FakeEmbedder):
    def __init__(self, hang: Hang):
        super().__init__()
        self.hang = hang

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.hang()
        return super().embed(texts)


async def test_a_slow_refresh_is_left_running_and_stored_data_serves(
    make_server: MakeServer, clock: FakeClock
):
    hang = Hang(clock, 11)
    slow = SlowHistory(hang)
    slow.watch(watched(1, "Mostly watched A"))
    api = feed(slow, cand("home0000001", "Home"))
    try:
        async with Client(make_server(api, session_=slow, suggest=ON)) as c:
            await suggest(c)  # the first import, not covered by the time limit
            clock.advance(hours=2)
            hang.armed = True
            found = await suggest(c)
            answered = not hang.finished
    finally:
        hang.release.set()

    assert answered
    assert ids(found) == ["home0000001"]
    assert "Refreshing the Taste signals took too long" in found["notice"]


async def test_details_arriving_too_late_leave_their_candidates_out(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    hang = Hang(clock, 31)
    first, second = cand("home0000001", "Home"), cand("home0000002", "Later")
    api = SlowDataApi(hang, [first[1], second[1]])
    session.home = [first[0]]
    try:
        async with Client(make_server(api, suggest=ON)) as c:
            await suggest(c)  # caches the first one's details
            session.home = [first[0], second[0]]
            hang.armed = True
            found = await suggest(c)
            answered = not hang.finished
    finally:
        hang.release.set()

    assert answered
    assert ids(found) == ["home0000001"]
    assert "details of 1 Candidates didn't arrive in time" in found["notice"]


async def test_embedding_too_slow_falls_back_to_source_order(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    hang = Hang(clock, 31)
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    api = feed(session, cand("other000001", "Desk"), cand("runs0000001", "Marathon"))
    try:
        async with Client(make_server(api, embedder_=SlowEmbedder(hang), suggest=ON)) as c:
            ranked = await suggest(c)
            hang.armed = True
            fallback = await suggest(c)
            answered = not hang.finished
    finally:
        hang.release.set()

    assert answered
    assert ids(ranked) == ["runs0000001", "other000001"]
    assert ids(fallback) == ["other000001", "runs0000001"]
    assert "embedding the Candidates took too long" in fallback["notice"]


async def test_without_the_embedder_candidates_come_in_source_order_with_a_notice(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    session.up_next_lists = {"seen0000000": [up_next("upnext00001"), up_next("upnext00002")]}
    api = feed(session, cand("other000001", "Desk"), cand("runs0000001", "Marathon"))
    api.videos.update({i: video(i) for i in ("upnext00001", "upnext00002")})
    embedder.error = EmbedderUnavailable("The embedding model could not be loaded.")
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert ids(found) == ["other000001", "upnext00001", "runs0000001", "upnext00002"]
    assert "could not be loaded" in found["notice"]
    assert "YouTube's order" in found["items"][0]["reason"]


async def test_an_embedder_failing_after_taste_was_built_also_falls_back_to_source_order(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    api = feed(session, cand("other000001", "Desk"), cand("runs0000001", "Marathon"))
    async with Client(make_server(api, suggest=ON)) as c:
        ranked = await suggest(c)
        embedder.error = EmbedderUnavailable("The embedding model went away.")
        fallback = await suggest(c)

    assert ids(ranked) == ["runs0000001", "other000001"]
    assert ids(fallback) == ["other000001", "runs0000001"]
    assert "went away" in fallback["notice"]


class CountingRunner:
    """Runner that runs each job straight away and counts them."""

    def __init__(self) -> None:
        self.jobs = 0

    def __call__(self, job: Callable[[], None]) -> None:
        self.jobs += 1
        job()


async def test_suggesting_starts_no_background_job_when_no_taste_signal_changed(
    make_server: MakeServer, session: FakeSession
):
    session.watch(watched(1, "Mostly watched A"))
    session.up_next_lists = {"seen0000001": [up_next("upnext00001")]}
    api = feed(session, cand("home0000001", "Home"))
    api.videos.update({i: video(i) for i in ("upnext00001", "seen0000001")})
    runner = CountingRunner()
    async with Client(make_server(api, runner=runner, suggest=ON)) as c:
        await c.call_tool("refresh", {})
        jobs = runner.jobs
        await suggest(c)
        await suggest(c)

    assert runner.jobs == jobs


async def test_a_top_channel_lifts_a_candidate_and_says_so(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Clip subject{20 + n}", "Favourite") for n in range(3)))
    api = feed(
        session,
        cand("othr0000001", "Clip subject1", "Other"),
        cand("fave0000001", "Clip subject2", "Favourite"),
    )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert ids(found) == ["fave0000001", "othr0000001"]
    assert "Favourite is one of your top channels" in found["items"][0]["reason"]
    assert "top channels" not in found["items"][1]["reason"]


async def test_a_candidate_listed_by_several_sources_ranks_higher(
    make_server: MakeServer, session: FakeSession
):
    session.watch(watched(1, "Mostly watched A"))
    session.up_next_lists = {"seen0000001": [up_next("both0000001")]}
    api = feed(
        session,
        cand("home0000001", "Clip subject1"),
        cand("both0000001", "Clip subject2"),
    )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert ids(found) == ["both0000001", "home0000001"]


async def test_the_theme_limit_is_lifted_when_the_list_cant_be_filled_otherwise(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}", f"Runner {n}") for n in range(7)))
    session.watch(*(watched(10 + n, f"Sourdough bread {n}", "Baker") for n in range(5)))
    runs = [cand(f"runs{n:07d}", f"Ultra marathon {n}", f"Runner {n}") for n in range(5)]
    others = [cand(f"othr{n:07d}", f"Clip subject{n}", f"Runner {n}") for n in range(2)]
    async with Client(make_server(feed(session, *runs, *others), suggest=ON)) as c:
        found = await suggest(c)

    assert len(found["items"]) == 7
    filled = [i["id"] for i in found["items"] if "per-Theme limit" in i["reason"]]
    assert filled == ["runs0000003", "runs0000004"]


async def on_days(c: Client, clock: FakeClock, days: int, **args: object) -> list[list[str]]:
    """suggest_videos once a day for `days` days, the clock a day on after each."""
    found = []
    for _ in range(days):
        found.append(ids(await suggest(c, **args)))
        clock.advance(days=1)
    return found


async def test_a_video_offered_on_three_days_rests_for_30_days_then_counts_afresh(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    api = feed(session, cand("home0000001", "Home"), cand("home0000002", "Other"))
    async with Client(make_server(api, suggest=ON)) as c:
        offered = await on_days(c, clock, 3)
        clock.advance(days=-1)  # the day of the third offer
        session.home = session.home[:1]
        resting = await suggest(c)
        clock.advance(days=30, seconds=-1)
        still = await suggest(c)
        clock.advance(seconds=1)
        back = await on_days(c, clock, 3)
        clock.advance(days=-1)
        again = await suggest(c)

    assert offered == [["home0000001", "home0000002"]] * 3
    assert ids(resting) == [] and "1 resting" in resting["hint"]
    assert ids(still) == []
    assert back == [["home0000001"]] * 3  # a fresh count: not hidden at once
    assert ids(again) == []


async def test_every_returned_suggestion_counts_as_offered_not_only_those_shown(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    cands = [cand(f"home{n:07d}", f"Clip subject{n}", f"Channel {n}") for n in range(12)]
    async with Client(make_server(feed(session, *cands), suggest=ON)) as c:
        offered = await on_days(c, clock, 3)
        after = await suggest(c)

    assert all(len(o) == 10 for o in offered)
    assert set(ids(after)) == {e.id for e, _ in cands} - set(offered[0])
    assert "10 resting after 3 offers" in after["hint"]


async def test_the_offers_survive_a_restart(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    api = feed(session, cand("home0000001", "Home"), cand("home0000002", "Other"))
    async with Client(make_server(api, suggest=ON)) as c:
        await on_days(c, clock, 2)
    async with Client(make_server(api, suggest=ON)) as c:
        third = await suggest(c)
    async with Client(make_server(api, suggest=ON)) as c:
        after = await suggest(c)

    assert ids(third) == ["home0000001", "home0000002"]
    assert ids(after) == []


async def test_a_resting_video_leaves_its_channel_and_similar_videos_alone(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    rest = cand("runs0000001", "Ultra marathon in the mountains", "Hill Runner")
    api = feed(session, cand("other000001", "Assembling a desk"), rest)
    async with Client(make_server(api, suggest=ON)) as c:
        await on_days(c, clock, 3)
        api = feed(
            session,
            cand("other000002", "City walk at night"),
            rest,
            cand("runs0000002", "Ultra marathon in the hills", "Hill Runner"),
        )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c)

    assert ids(found) == ["runs0000002", "other000002"]
    assert "Close to “Trail running day" in found["items"][0]["reason"]


async def test_a_store_from_before_the_log_opens_and_keeps_its_data(
    make_server: MakeServer, session: FakeSession, tmp_path: Path, clock: FakeClock
):
    db = sqlite3.connect(tmp_path / "youtube_mcp.db")
    with db:
        db.executescript(BEFORE_THE_LOG)
        db.execute(
            "INSERT INTO watch_history (seq, id, title, channel, url, watched_at, short) VALUES "
            "(1, 'seen0000001', 'Seen it', 'Old Channel', "
            "'https://www.youtube.com/watch?v=seen0000001', '2025-12-01T00:00:00+00:00', 0)"
        )
    db.close()
    api = feed(session, (watched(1, "Seen it"), video("seen0000001")), cand("home0000001", "New"))
    async with Client(make_server(api, suggest=ON)) as c:
        found = []
        for _ in range(4):
            found.append(await suggest(c))
            clock.advance(days=1)

    assert [ids(f) for f in found] == [["home0000001"]] * 3 + [[]]
    assert "1 Seen or liked" in found[0]["hint"]


BEFORE_THE_LOG = """
CREATE TABLE watch_history (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    channel TEXT NOT NULL,
    url TEXT NOT NULL,
    duration_seconds INTEGER,
    watched_at TEXT NOT NULL,
    watched_on TEXT,
    short INTEGER NOT NULL DEFAULT 0,
    watched_percent INTEGER
);
CREATE TABLE marks (name TEXT PRIMARY KEY);
"""
"""Part of the Store schema before the Suggestion log (the rest is created on open)."""


class UnloggableStore(Store):
    """A Store whose Suggestion log can't be written, e.g. a full disk."""

    def log_suggestions(self, *args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("database or disk is full")


async def test_suggestions_come_back_even_when_they_cant_be_logged(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Home"))
    async with Client(make_server(api, suggest=ON, store=UnloggableStore)) as c:
        found = await suggest(c)

    assert ids(found) == ["home0000001"]
    assert "not logged" in found["notice"]


async def test_a_request_adds_exactly_one_search_and_none_without(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Home"))
    api.results = {"cosy cabin builds": ["srch0000001"]}
    api.videos["srch0000001"] = video("srch0000001", "Building a cabin")
    async with Client(make_server(api, suggest=ON)) as c:
        without = await suggest(c)
        searches_without = len(api.searches)
        found = await suggest(c, request="cosy cabin builds")

    assert ids(without) == ["home0000001"] and searches_without == 0
    assert [q for q, _ in api.searches] == ["cosy cabin builds"]
    assert set(ids(found)) == {"home0000001", "srch0000001"}
    hit = next(i for i in found["items"] if i["id"] == "srch0000001")
    assert "YouTube search #1" in hit["reason"]


async def test_candidates_fitting_the_request_rank_above_those_matching_taste_better(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    api = feed(
        session,
        cand("runs0000001", "Ultra marathon in the mountains"),
        cand("bake0000001", "Sourdough baking at home"),  # fits by meaning, not searched
        cand("other000001", "City walk at night"),
    )
    api.results = {"bread baking": ["rand0000001", "bake0000002"]}
    api.videos.update(
        {
            "bake0000002": video("bake0000002", "Bagels and bread"),
            "rand0000001": video("rand0000001", "Kitchen tour"),  # fits by its search place
        }
    )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, request="bread baking")

    assert set(ids(found)[:3]) == {"bake0000001", "bake0000002", "rand0000001"}
    assert ids(found)[3:] == ["runs0000001", "other000001"]
    assert all("Fits your Request" in i["reason"] for i in found["items"][:3])
    assert "Fits your Request" not in found["items"][3]["reason"]


async def test_among_candidates_fitting_the_request_taste_decides_the_order(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Clip subject7 part {n}") for n in range(3)))
    api = feed(session, cand("home0000001", "Clip subject7 extra"))
    api.results = {"trail running": ["runs0000001", "runs0000002"]}
    api.videos.update(
        {
            "runs0000001": video("runs0000001", "Trail running subject6"),
            "runs0000002": video("runs0000002", "Trail running subject7"),
        }
    )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, request="trail running")

    assert ids(found) == ["runs0000002", "runs0000001", "home0000001"]


async def test_with_a_request_the_theme_limit_is_off_but_the_channel_limit_holds(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}", f"Runner {n}") for n in range(7)))
    session.watch(*(watched(10 + n, f"Sourdough bread {n}", "Baker") for n in range(5)))
    runs = [cand(f"runs{n:07d}", f"Ultra marathon {n}", f"Runner {n}") for n in range(5)]
    same = [cand(f"same{n:07d}", f"Marathon pacing {n}", "Runner 0") for n in range(2)]
    others = [cand(f"othr{n:07d}", f"Clip subject{n}", f"Runner {n}") for n in range(7)]
    api = feed(session, *others)
    api.results = {"ultra marathons": [v.id for _, v in runs + same]}
    api.videos.update({v.id: v for _, v in runs + same})
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, request="ultra marathons")

    assert len(found["items"]) == 10
    assert set(ids(found)[:6]) == {*(f"runs{n:07d}" for n in range(5)), "same0000000"}
    assert [i["channel"] for i in found["items"]].count("Runner 0") == 2
    assert not any("limit" in i["reason"] for i in found["items"])


class FailingSearch(FakeDataApi):
    """A Data API whose search fails while video details still work."""

    def __init__(self, error: DataApiError, videos: Iterable[VideoDetails]):
        super().__init__(videos)
        self.search_error = error

    def search(
        self, query: str, max_results: int, published_after: datetime | None = None
    ) -> list[str]:
        super().search(query, max_results, published_after)
        raise self.search_error


@pytest.mark.parametrize(
    ("error", "said"), [(QuotaExceeded(), "quota is used up"), (ApiKeyMissing(), "not set")]
)
async def test_a_failed_search_leaves_the_other_sources_answering_with_a_notice(
    make_server: MakeServer, session: FakeSession, error: DataApiError, said: str
):
    home = cand("bake0000001", "Sourdough baking at home")
    api = FailingSearch(error, [home[1], video("other000001", "City walk")])
    session.home = [entry("other000001", "City walk"), home[0]]
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, request="bread baking")

    assert ids(found) == ["bake0000001", "other000001"]  # fit by meaning still counts
    assert "YouTube search" in found["notice"] and said in found["notice"]
    assert "those fitting the Request first" in found["notice"]


async def test_a_blank_request_is_no_request(make_server: MakeServer, session: FakeSession):
    api = feed(session, cand("home0000001", "Home"))
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, request="  ")

    assert api.searches == []
    assert ids(found) == ["home0000001"]
    assert "Request" not in found["items"][0]["reason"]


async def test_with_neither_search_nor_vectors_fit_is_unknown_and_new_channels_keep_slots(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    known = [cand(f"knwn{n:07d}", f"Clip {n}", f"Known {n}") for n in range(11)]
    known_channels(session, *(f"Known {n}" for n in range(11)))
    fresh = cand("newc0000001", "Fresh", "Newcomer")
    api = FailingSearch(QuotaExceeded(), [v for _, v in [*known, fresh]])
    session.home = [e for e, _ in [*known, fresh]]
    embedder.error = EmbedderUnavailable("The embedding model could not be loaded.")
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, request="bread baking")

    assert len(found["items"]) == 10
    assert "newc0000001" in ids(found)
    assert not any("Request" in i["reason"] for i in found["items"])
    assert "quota is used up" in found["notice"]
    assert "Listed in YouTube's order." in found["notice"]
    assert "fitting the Request" not in found["notice"]


class SlowSearch(FakeDataApi):
    def __init__(self, hang: Hang, videos: Iterable[VideoDetails]):
        super().__init__(videos)
        self.hang = hang

    def search(
        self, query: str, max_results: int, published_after: datetime | None = None
    ) -> list[str]:
        self.hang()
        return super().search(query, max_results, published_after)


async def test_a_slow_search_cannot_hold_the_call_past_the_time_limit(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    hang = Hang(clock, 31)
    hang.armed = True
    home = cand("home0000001", "Home")
    api = SlowSearch(hang, [home[1]])
    session.home = [home[0]]
    try:
        async with Client(make_server(api, suggest=ON)) as c:
            found = await suggest(c, request="anything at all")
            answered = not hang.finished
    finally:
        hang.release.set()

    assert answered
    assert ids(found) == ["home0000001"]
    assert "YouTube search (no answer in time)" in found["notice"]


async def test_a_source_failing_after_the_call_gave_up_on_it_is_logged(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, caplog
):
    hang = Hang(clock, 31, RuntimeError("search parser broke"))
    hang.armed = True
    home = cand("home0000001", "Home")
    api = SlowSearch(hang, [home[1]])
    session.home = [home[0]]
    try:
        async with Client(make_server(api, suggest=ON)) as c:
            found = await suggest(c, request="anything at all")
    finally:
        hang.let_finish()

    assert "YouTube search (no answer in time)" in found["notice"]
    late = [r for r in caplog.records if "YouTube search" in r.getMessage()]
    assert [r.levelno for r in late] == [logging.ERROR]
    assert late[0].exc_info and "search parser broke" in caplog.text


async def test_an_expected_source_error_after_the_call_gave_up_is_logged_once_as_a_warning(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, caplog
):
    hang = Hang(clock, 31, QuotaExceeded())
    hang.armed = True
    home = cand("home0000001", "Home")
    api = SlowSearch(hang, [home[1]])
    session.home = [home[0]]
    try:
        async with Client(make_server(api, suggest=ON)) as c:
            await suggest(c, request="anything at all")
    finally:
        hang.let_finish()

    late = [r for r in caplog.records if "YouTube search" in r.getMessage()]
    assert [r.levelno for r in late] == [logging.WARNING]
    assert "quota is used up" in late[0].getMessage() and not late[0].exc_info


@pytest.mark.parametrize(
    ("error", "level", "logged"),
    [
        (RuntimeError("details parser broke"), logging.ERROR, "details parser broke"),
        (QuotaExceeded(), logging.WARNING, "quota is used up"),
    ],
)
async def test_details_failing_after_the_call_gave_up_on_them_are_logged(
    make_server: MakeServer,
    session: FakeSession,
    clock: FakeClock,
    caplog,
    error: Exception,
    level: int,
    logged: str,
):
    hang = Hang(clock, 31, error)
    first, second = cand("home0000001", "Home"), cand("home0000002", "Later")
    api = SlowDataApi(hang, [first[1], second[1]])
    session.home = [first[0]]
    try:
        async with Client(make_server(api, suggest=ON)) as c:
            await suggest(c)  # caches the first one's details
            session.home = [first[0], second[0]]
            hang.armed = True
            found = await suggest(c)
    finally:
        hang.let_finish()

    assert "details of 1 Candidates didn't arrive in time" in found["notice"]
    late = [r for r in caplog.records if "details of Candidates" in r.getMessage()]
    assert [r.levelno for r in late] == [level]
    assert bool(late[0].exc_info) == (level == logging.ERROR)
    assert logged in caplog.text


async def test_embedding_failing_after_the_call_gave_up_on_it_is_logged(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, caplog
):
    hang = Hang(clock, 31, RuntimeError("embedding crashed"))
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    api = feed(session, cand("other000001", "Desk"), cand("runs0000001", "Marathon"))
    try:
        async with Client(make_server(api, embedder_=SlowEmbedder(hang), suggest=ON)) as c:
            await suggest(c)
            hang.armed = True
            found = await suggest(c)
    finally:
        hang.let_finish()

    assert "embedding the Candidates took too long" in found["notice"]
    late = [r for r in caplog.records if "Embedding Candidates" in r.getMessage()]
    assert [r.levelno for r in late] == [logging.ERROR]
    assert late[0].exc_info and "embedding crashed" in caplog.text


async def test_with_every_search_result_left_out_and_no_vectors_fit_is_unknown(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(watched(1, "Bread baking basics"))
    api = feed(session, cand("home0000001", "Home"))
    api.results = {"bread baking": ["seen0000001"]}  # Seen: left out
    embedder.error = EmbedderUnavailable("The embedding model could not be loaded.")
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, request="bread baking")

    assert api.searches and ids(found) == ["home0000001"]
    assert "Listed in YouTube's order." in found["notice"]
    assert "fitting the Request" not in found["notice"]


async def test_without_the_embedder_searched_candidates_come_first_in_youtubes_order(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    api = feed(session, cand("home0000001", "Bread baking at home"))
    api.results = {"bread baking": ["srch0000002", "srch0000001"]}
    api.videos.update({i: video(i) for i in ("srch0000001", "srch0000002")})
    embedder.error = EmbedderUnavailable("The embedding model could not be loaded.")
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, request="bread baking")

    assert ids(found) == ["srch0000002", "srch0000001", "home0000001"]
    assert "could not be loaded" in found["notice"]


async def test_suggestions_are_logged_with_their_request(
    make_server: MakeServer, session: FakeSession, tmp_path: Path, clock: FakeClock
):
    api = feed(session, cand("home0000001", "Home"))
    api.results = {"cosy cabin builds": ["srch0000001"]}
    api.videos["srch0000001"] = video("srch0000001", "Building a cabin")
    async with Client(make_server(api, suggest=ON)) as c:
        with_request = ids(await suggest(c, request="  cosy cabin builds "))
        clock.advance(minutes=1)
        without = ids(await suggest(c, request=" "))

    log = Store(tmp_path / "youtube_mcp.db").logged_suggestions(["home0000001", "srch0000001"])
    assert [(s.video_id, s.request, s.place) for s in log] == [
        *((v, "cosy cabin builds", n) for n, v in enumerate(with_request)),
        *((v, None, n) for n, v in enumerate(without)),
    ]
    assert {s.offered_at for s in log} == {clock.now - timedelta(minutes=1), clock.now}


async def test_offers_count_across_requests_and_a_resting_video_leaves_search_results(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    api = feed(session, cand("both0000001", "Cabin build"), cand("home0000001", "Home"))
    api.results = {
        "cosy cabin builds": ["both0000001", "srch0000001"],
        "log cabins": ["both0000001"],
    }
    api.videos["srch0000001"] = video("srch0000001", "Building a cabin")
    async with Client(make_server(api, suggest=ON)) as c:
        await on_days(c, clock, 1, request="cosy cabin builds")
        await on_days(c, clock, 1, request="log cabins")
        await suggest(c)
        session.home = [entry("home0000002", "Fresh")]  # now only the search lists it
        api.videos["home0000002"] = video("home0000002")
        found = await suggest(c, request="log cabins")

    assert ids(found) == ["home0000002"]
    assert "1 resting after 3 offers" in found["hint"]


async def test_several_offers_on_one_local_day_count_as_one(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    api = feed(session, cand("home0000001", "Home"))
    async with Client(make_server(api, suggest=ON)) as c:
        same_day = [ids(await suggest(c)) for _ in range(3)]
        clock.advance(minutes=5)
        fourth = await suggest(c)
        clock.advance(days=1)
        second_day = await suggest(c)
        clock.advance(days=1)
        third_day = await suggest(c)
        clock.advance(minutes=5)
        after = await suggest(c)

    assert same_day == [["home0000001"]] * 3
    assert ids(fourth) == ids(second_day) == ids(third_day) == ["home0000001"]
    assert ids(after) == [] and "1 resting" in after["hint"]
