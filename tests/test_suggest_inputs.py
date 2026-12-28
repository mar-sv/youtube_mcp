"""suggest_videos' inputs beyond the Request through the MCP interface: searches,
familiarity, maximum age and popular."""

import sqlite3
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeDataApi, FakeEmbedder, FakeSession, entry, up_next, video
from tests.test_suggest_videos import Hang, SlowUpNext, cand, feed, ids, suggest, watched
from youtube_mcp.data_api import DataApiError, QuotaExceeded, VideoDetails
from youtube_mcp.embedder import EmbedderUnavailable
from youtube_mcp.server import MAX_AGE_DAYS
from youtube_mcp.store import Store
from youtube_mcp.suggest import SuggestSettings

ON = SuggestSettings()
MODES = ["usual", "adjacent", "new"]


async def test_the_description_tells_claude_how_to_translate_the_users_words(
    make_server: MakeServer,
):
    async with Client(make_server(suggest=ON)) as c:
        (tool,) = [t for t in await c.list_tools() if t.name == "suggest_videos"]

    text = " ".join((tool.description or "").split())
    assert "the user's own words" in text
    assert "100 of the daily 10,000" in text and "at most 3" in text
    assert '"adjacent" when' in text and '"new" when' in text
    assert "searches on subjects outside their" in text and "Themes" in text
    assert "max_age_days: when they ask for recent videos" in text
    assert "popular: when they ask for popular" in text
    props = tool.input_schema["properties"]
    assert set(props) == {
        "request",
        "max_minutes",
        "searches",
        "familiarity",
        "max_age_days",
        "popular",
    }
    assert props["searches"]["anyOf"][0]["maxItems"] == 3
    assert props["familiarity"]["enum"] == MODES and props["familiarity"]["default"] == "usual"
    assert props["max_age_days"]["anyOf"][0]["minimum"] == 1
    assert props["popular"]["default"] is False


async def test_searches_not_the_request_reach_youtube_and_the_log_keeps_the_users_words(
    make_server: MakeServer, session: FakeSession, tmp_path: Path
):
    api = feed(session, cand("home0000001", "Home"))
    api.results = {"log cabin build": ["srch0000001"], "timber framing": ["srch0000002"]}
    api.videos.update({i: video(i) for i in ("srch0000001", "srch0000002")})
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(
            c,
            request="something cosy to watch tonight",
            searches=["log cabin build", "timber framing"],
        )

    assert sorted(q for q, _ in api.searches) == ["log cabin build", "timber framing"]
    assert set(ids(found)) == {"home0000001", "srch0000001", "srch0000002"}
    hit = next(i for i in found["items"] if i["id"] == "srch0000002")
    assert "YouTube search for “timber framing” #1" in hit["reason"]
    logged = Store(tmp_path / "youtube_mcp.db").logged_suggestions(ids(found))
    assert {s.request for s in logged} == {"something cosy to watch tonight"}


async def test_fit_is_judged_by_the_searches_not_the_request(
    make_server: MakeServer, session: FakeSession
):
    api = feed(
        session,
        cand("other000001", "City walk at night"),
        cand("bake0000001", "Sourdough loaves at home"),  # fits the search by meaning
        cand("runs0000001", "Trail running in the rain"),  # fits the words, not the search
    )
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, request="running or something", searches=["bread baking"])

    assert ids(found)[0] == "bake0000001"
    assert "Fits your Request" in found["items"][0]["reason"]
    assert all("Doesn't fit" in i["reason"] for i in found["items"][1:])


async def test_more_than_three_searches_is_an_error_before_any_quota_is_spent(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Home"))
    async with Client(make_server(api, suggest=ON)) as c:
        with pytest.raises(ToolError):
            await suggest(c, searches=["one", "two", "three", "four"])

    assert api.searches == [] and api.calls == []


async def test_a_maximum_age_past_a_century_is_an_error_before_any_quota_is_spent(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Home"))
    async with Client(make_server(api, suggest=ON)) as c:
        with pytest.raises(ToolError):
            await suggest(c, searches=["pottery"], max_age_days=MAX_AGE_DAYS + 1)

    assert api.searches == [] and api.calls == []


async def test_each_search_with_fitting_candidates_is_represented_among_the_first_five(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    runs = [cand(f"runs{n:07d}", f"Ultra marathon {n}", f"Runner {n}") for n in range(8)]
    api = feed(session, cand("other000001", "City walk at night"))
    api.results = {
        "ultra running": [v.id for _, v in runs],
        "sourdough bread": ["bake0000001"],
        "rust cargo": [],
    }
    api.videos.update({v.id: v for _, v in runs})
    api.videos["bake0000001"] = video("bake0000001", "Sourdough bread at home", "Baker")
    async with Client(make_server(api, suggest=ON)) as c:
        plain = await suggest(c, searches=["ultra running", "sourdough bread"])
        three = await suggest(c, searches=["ultra running", "sourdough bread", "rust cargo"])

    for found in (plain, three):
        assert "bake0000001" in ids(found)[:5]
        assert sum(i.startswith("runs") for i in ids(found)[:5]) == 4
        assert ids(found)[0] == "runs0000000"  # the rest keep their order


class OneSearchFails(FakeDataApi):
    def __init__(self, failing: str, error: DataApiError, videos: list[VideoDetails]):
        super().__init__(videos)
        self.failing, self.error_for_query = failing, error

    def search(
        self, query: str, max_results: int, published_after: datetime | None = None
    ) -> list[str]:
        found = super().search(query, max_results, published_after)
        if query == self.failing:
            raise self.error_for_query
        return found


async def test_one_failed_search_doesnt_stop_the_others_and_is_named_in_the_notice(
    make_server: MakeServer, session: FakeSession
):
    home = cand("home0000001", "Home")
    api = OneSearchFails(
        "timber framing", QuotaExceeded(), [home[1], video("srch0000001", "Log cabin")]
    )
    api.results = {"log cabin build": ["srch0000001"]}
    session.home = [home[0]]
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, searches=["log cabin build", "timber framing"])

    assert ids(found) == ["srch0000001", "home0000001"]
    assert "YouTube search for “timber framing” (" in found["notice"]
    assert "quota is used up" in found["notice"]
    assert "log cabin build" not in found["notice"]


def familiar_and_not(session: FakeSession) -> FakeDataApi:
    """A taste of trail running, and Candidates that all fit the search "bread running"
    except the last: a near-duplicate of what was watched, one related to it, one
    unrelated to it, and one that doesn't fit."""
    session.watch(*(watched(n, f"Trail running day {n}", "Runner") for n in range(3)))
    return feed(
        session,
        cand("near0000001", "Trail running tips", "Runner"),  # a top channel
        cand("rela0000001", "Running subject5"),
        cand("unre0000001", "Sourdough bread loaf"),
        cand("nofi0000001", "Assembling a desk"),
    )


async def test_with_new_unfamiliar_candidates_that_fit_rank_first_and_closeness_isnt_praised(
    make_server: MakeServer, session: FakeSession
):
    api = familiar_and_not(session)
    async with Client(make_server(api, suggest=ON)) as c:
        usual = await suggest(c, request="something else", searches=["bread running"])
        new = await suggest(
            c, request="something else", searches=["bread running"], familiarity="new"
        )

    assert ids(usual) == ["near0000001", "rela0000001", "unre0000001", "nofi0000001"]
    assert ids(new) == ["unre0000001", "rela0000001", "near0000001", "nofi0000001"]
    reasons = [i["reason"] for i in new["items"]]
    assert "Unlike what you usually watch" in reasons[0]
    assert not any("Close to" in r or "top channels" in r for r in reasons)
    assert "Fits your Request" in reasons[0] and "Doesn't fit" in reasons[3]


async def test_with_adjacent_related_candidates_rank_above_near_duplicates_and_unrelated_ones(
    make_server: MakeServer, session: FakeSession
):
    api = familiar_and_not(session)
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, searches=["bread running"], familiarity="adjacent")

    assert ids(found)[0] == "rela0000001"
    assert set(ids(found)[1:3]) == {"near0000001", "unre0000001"}
    assert ids(found)[3] == "nofi0000001"
    assert "Related to “Trail running day" in found["items"][0]["reason"]


async def test_with_new_the_search_place_also_counts_so_the_oddest_doesnt_win(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    api = feed(session, cand("odd0000001", "Clip subject9"))
    api.results = {"pottery": ["top0000001", "low0000001"]}
    api.videos.update(
        {"top0000001": video("top0000001", "Clip subject1"), "low0000001": video("low0000001")}
    )
    settings = SuggestSettings(request_fit=0.0)  # every Candidate fits
    async with Client(make_server(api, suggest=settings)) as c:
        found = await suggest(c, searches=["pottery"], familiarity="new")

    assert ids(found) == ["top0000001", "low0000001", "odd0000001"]


@pytest.mark.parametrize("familiarity", ["adjacent", "new"])
async def test_a_mode_that_cant_be_applied_says_so(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder, familiarity: str
):
    api = familiar_and_not(session)
    async with Client(make_server(api, suggest=ON)) as c:
        await suggest(c)  # the Taste signals are embedded
        embedder.error = EmbedderUnavailable("The embedding model could not be loaded.")
        found = await suggest(c, familiarity=familiarity)

    assert f"Familiarity “{familiarity}” couldn't be applied" in found["notice"]
    assert "could not be loaded" in found["notice"]


@pytest.mark.parametrize("familiarity", MODES)
async def test_feedback_seen_shorts_resting_and_max_minutes_apply_in_every_mode(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, familiarity: str
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    rests = cand("rest0000001", "Trail running rest")
    api = feed(session, rests)
    async with Client(make_server(api, suggest=ON)) as c:
        for _ in range(3):
            await suggest(c)
            clock.advance(days=1)
        api = feed(
            session,
            rests,
            (watched(0, "Trail running day 0"), video("seen0000000")),
            cand("shrt0000001", "Running short", duration=40),
            cand("long0000001", "Trail running film", duration=3600),
            cand("hide0000001", "Trail running hidden", "Hidden Channel"),
            cand("keep0000001", "Trail running kept"),
        )
    async with Client(make_server(api, suggest=ON)) as c:
        await c.call_tool(
            "give_feedback",
            {"kind": "channel", "target": "Hidden Channel", "sentiment": "negative"},
        )
        found = await suggest(
            c, searches=["trail running"], familiarity=familiarity, popular=True, max_minutes=20
        )

    assert ids(found) == ["keep0000001"]
    for left_out in ("1 Seen", "1 Shorts", "1 from channels hidden", "1 resting", "1 longer"):
        assert left_out in found["hint"]


@pytest.mark.parametrize("familiarity", ["adjacent", "new"])
async def test_the_time_limit_holds_in_every_mode(
    make_server: MakeServer, clock: FakeClock, familiarity: str
):
    slow = SlowUpNext(clock)
    slow.watch(watched(1, "Mostly watched A"))
    slow.up_next_lists = {"seen0000001": [up_next("upnext00001")]}
    api = feed(slow, cand("home0000001", "Home"))
    try:
        async with Client(make_server(api, session_=slow, suggest=ON)) as c:
            found = await suggest(c, familiarity=familiarity, popular=True)
            answered = not slow.finished
    finally:
        slow.release.set()

    assert answered and ids(found) == ["home0000001"]
    assert "(no answer in time)" in found["notice"]


def published(id: str, at: datetime | None, title: str = "") -> VideoDetails:
    return video(id, title).model_copy(update={"published_at": at})


async def test_nothing_older_than_the_maximum_age_is_returned_even_if_the_list_is_short(
    make_server: MakeServer, session: FakeSession
):
    old = [published(f"old{n:08d}", datetime(2025, 11, 1, tzinfo=UTC)) for n in range(12)]
    fresh = published("new00000001", datetime(2025, 12, 28, tzinfo=UTC))
    undated = published("undated0001", None)
    session.home = [entry(v.id, v.title) for v in [*old, undated]]
    api = FakeDataApi([*old, fresh, undated], results={"pottery": ["new00000001"]})
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, searches=["pottery"], max_age_days=7)
        unlimited = await suggest(c, searches=["pottery"])

    assert ids(found) == ["new00000001"]
    assert "13 older than 7 days or of unknown publish date" in found["hint"]
    assert api.published_after == [datetime(2025, 12, 25, tzinfo=UTC), None]
    assert len(ids(unlimited)) == 10


async def test_a_maximum_age_applies_without_a_request_too(
    make_server: MakeServer, session: FakeSession
):
    old = published("old00000001", datetime(2025, 11, 1, tzinfo=UTC))
    fresh = published("new00000001", datetime(2025, 12, 28, tzinfo=UTC))
    session.home = [entry(v.id, v.title) for v in (old, fresh)]
    api = FakeDataApi([old, fresh])
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, max_age_days=30)

    assert ids(found) == ["new00000001"] and api.searches == []


def viewed(id: str, title: str, views: int | None, channel: str = "Some Channel") -> VideoDetails:
    return video(id, title, channel).model_copy(update={"view_count": views})


async def test_popular_lifts_much_viewed_videos_log_scaled_so_taste_can_still_win(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    few = viewed("few00000001", "Clip subject1", 100)
    many = viewed("many0000001", "Clip subject2", 5_000_000)
    runs = viewed("runs0000001", "Ultra marathon", 1_000)
    huge = viewed("huge0000001", "Assembling a desk", 10_000_000)
    session.home = [entry(v.id, v.title) for v in (few, many)]
    api = FakeDataApi([few, many, runs, huge])
    async with Client(make_server(api, suggest=ON)) as c:
        plain = await suggest(c)
        popular = await suggest(c, popular=True)
        session.home = [entry(v.id, v.title) for v in (huge, runs)]
        taste_wins = await suggest(c, popular=True)

    assert ids(plain) == ["few00000001", "many0000001"]
    assert ids(popular) == ["many0000001", "few00000001"]
    assert "5,000,000 views" in popular["items"][0]["reason"]
    assert "views" not in plain["items"][0]["reason"]
    assert ids(taste_wins) == ["runs0000001", "huge0000001"]


async def test_popular_orders_by_views_even_without_the_embedder(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    few, many = viewed("few00000001", "A", 100), viewed("many0000001", "B", 5_000_000)
    session.home = [entry(v.id, v.title) for v in (few, many)]
    embedder.error = EmbedderUnavailable("The embedding model could not be loaded.")
    async with Client(make_server(FakeDataApi([few, many]), suggest=ON)) as c:
        found = await suggest(c, popular=True)
        plain = await suggest(c)

    assert ids(found) == ["many0000001", "few00000001"]
    assert "Listed by view count, then in YouTube's order." in found["notice"]
    assert "Listed in YouTube's order" not in found["notice"]
    for item in found["items"]:
        assert "Sorted by view count, then YouTube's order (not ranked by taste)" in item["reason"]
    assert "Listed in YouTube's order." in plain["notice"]
    assert "view count" not in plain["items"][0]["reason"]


def cache_uncounted(path: Path, *videos: VideoDetails) -> None:
    """Cache `videos` as a version before #41 did: without a view count."""
    Store(path)  # create the schema
    db = sqlite3.connect(path)
    with db:
        db.executemany(
            "INSERT INTO video_details (id, details, fetched_at) VALUES (?, ?, '2025-01-01')",
            [(v.id, v.model_dump_json(exclude={"view_count"})) for v in videos],
        )
    db.close()


class CountingRunner:
    def __init__(self) -> None:
        self.jobs = 0

    def __call__(self, job: Callable[[], None]) -> None:
        self.jobs += 1
        job()


async def test_details_cached_without_a_view_count_are_fetched_again_only_when_popular(
    make_server: MakeServer, session: FakeSession, tmp_path: Path
):
    dated = datetime(2025, 6, 1, tzinfo=UTC)
    old = video("home0000001", "Cached title").model_copy(update={"published_at": dated})
    cache_uncounted(tmp_path / "youtube_mcp.db", old)
    session.home = [entry("home0000001", "Cached title")]
    api = FakeDataApi([old.model_copy(update={"view_count": 42})])
    runner = CountingRunner()
    async with Client(make_server(api, runner=runner, suggest=ON)) as c:
        await c.call_tool("refresh", {})
        jobs = runner.jobs
        plain = await suggest(c)
        calls_plain = len(api.calls)
        popular = await suggest(c, popular=True)
        again = await suggest(c, popular=True)

    assert ids(plain) == ["home0000001"] and plain["items"][0]["title"] == "Cached title"
    assert calls_plain == 0
    assert api.calls == [["home0000001"]]  # once, when needed
    assert "42 views" in popular["items"][0]["reason"]
    assert "42 views" in again["items"][0]["reason"]
    assert runner.jobs == jobs  # no Taste signal changed


async def test_a_failed_view_count_refetch_serves_the_cached_details(
    make_server: MakeServer, session: FakeSession, tmp_path: Path
):
    dated = datetime(2025, 6, 1, tzinfo=UTC)
    old = video("home0000001", "Cached title").model_copy(update={"published_at": dated})
    cache_uncounted(tmp_path / "youtube_mcp.db", old)
    session.home = [entry("home0000001", "Cached title")]
    api = FakeDataApi(error=QuotaExceeded())
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, popular=True)

    assert ids(found) == ["home0000001"] and found["items"][0]["title"] == "Cached title"
    assert "views" not in found["items"][0]["reason"]


async def test_a_search_stays_represented_when_its_candidates_share_a_full_channel(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Clip subject1 day {n}") for n in range(3)))
    pots = [video(f"pots{n:07d}", f"Pots subject1 {n}", f"Potter {n}") for n in range(11)]
    pots[0] = video("pots0000000", "Pots subject1 0", "Crafts")
    pots[1] = video("pots0000001", "Pots subject1 1", "Crafts")
    looms = [video(f"loom{n:07d}", f"Looms subject2 {n}", "Crafts") for n in range(2)]
    api = feed(session, cand("other000001", "City walk at night"))
    api.results = {"subject1 pots": [v.id for v in pots], "subject2 looms": [v.id for v in looms]}
    api.videos.update({v.id: v for v in [*pots, *looms]})
    for familiarity in MODES:
        async with Client(make_server(api, suggest=ON)) as c:
            found = await suggest(
                c, searches=["subject1 pots", "subject2 looms"], familiarity=familiarity
            )

        assert len(found["items"]) == 10, familiarity
        assert any(i.startswith("loom") for i in ids(found)[:5]), familiarity
        assert [i["channel"] for i in found["items"]].count("Crafts") == 2, familiarity


async def test_a_reserved_search_pick_holds_past_a_channel_full_of_other_reserved_picks(
    make_server: MakeServer, session: FakeSession
):
    searches = {
        "subject1 pots": "Pots subject1",
        "subject2 looms": "Looms subject2",
        "subject3 glass": "Glass subject3",
    }
    others = [cand(f"othr{n:07d}", f"Clip {n}", f"Channel {n}") for n in range(10)]
    api = feed(session, *others)
    for n, (query, title) in enumerate(searches.items()):
        found_ids = [f"srch{n}{m:06d}" for m in range(2)]
        api.results[query] = found_ids
        api.videos.update({i: video(i, f"{title} {i}", "Crafts") for i in found_ids})
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(c, searches=list(searches))

    assert {i[:5] for i in ids(found)[:3]} == {"srch0", "srch1", "srch2"}
    assert [i["channel"] for i in found["items"]].count("Crafts") == 3
    reasons = [i["reason"] for i in found["items"]]
    assert sum("per-channel limit" in r for r in reasons) == 1
    assert (
        sum(
            r.endswith("added past the per-channel limit so each search is represented")
            for r in reasons
        )
        == 1
    )


class HangingSearch(FakeDataApi):
    """A Data API whose search for `query` takes `hang`'s time, then hangs."""

    def __init__(self, query: str, hang: Hang, videos: list[VideoDetails]):
        super().__init__(videos)
        self.query, self.hang = query, hang

    def search(
        self, query: str, max_results: int, published_after: datetime | None = None
    ) -> list[str]:
        if query == self.query:
            self.hang()
        return super().search(query, max_results, published_after)


async def test_three_searches_share_the_bounded_wait_and_a_hanging_one_is_skipped(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    hang = Hang(clock, 31)
    hang.armed = True
    home = cand("home0000001", "Home")
    found_videos = [video("srch0000001"), video("srch0000002"), video("srch0000003")]
    api = HangingSearch("timber framing", hang, [home[1], *found_videos])
    api.results = {
        "log cabin build": ["srch0000001"],
        "timber framing": ["srch0000002"],
        "roof shingles": ["srch0000003"],
    }
    session.home = [home[0]]
    try:
        async with Client(make_server(api, suggest=ON)) as c:
            found = await suggest(
                c,
                searches=["log cabin build", "timber framing", "roof shingles"],
                familiarity="new",
            )
            answered = not hang.finished
    finally:
        hang.let_finish()

    assert answered
    assert set(ids(found)) == {"home0000001", "srch0000001", "srch0000003"}
    assert "YouTube search for “timber framing” (no answer in time)" in found["notice"]


async def test_negative_subject_feedback_is_ignored_when_a_search_asks_for_it(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))
    api = feed(session, cand("runs0000001", "Ultra marathon"), cand("other000001", "City walk"))
    async with Client(make_server(api, suggest=ON)) as c:
        await c.call_tool(
            "give_feedback",
            {"kind": "subject", "target": "trail running", "sentiment": "negative"},
        )
        asked = await suggest(c, request="something to train for", searches=["marathon"])
        other = await suggest(c, request="something to train for", searches=["city walk"])

    runs = {i["id"]: i["reason"] for i in asked["items"]}["runs0000001"]
    assert "ranked lower" not in runs
    runs = {i["id"]: i["reason"] for i in other["items"]}["runs0000001"]
    assert "ranked lower: about the subject “trail running”" in runs


@pytest.fixture
def local_zone_utc_plus_2(monkeypatch: pytest.MonkeyPatch):
    """The machine's local zone set to UTC+2 for the test."""
    monkeypatch.setenv("TZ", "Etc/GMT-2")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


async def test_offers_count_by_local_day_not_utc_day(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, local_zone_utc_plus_2: None
):
    api = feed(session, cand("home0000001", "Home"))
    clock.now = datetime(2026, 1, 1, 21, 30, tzinfo=UTC)  # 23:30 on Jan 1 locally
    async with Client(make_server(api, suggest=ON)) as c:
        first = await suggest(c)
        clock.advance(hours=1)  # 00:30 on Jan 2 locally, still Jan 1 in UTC
        second = await suggest(c)
        clock.advance(hours=1)  # the same local day: not counted
        again = await suggest(c)
        clock.advance(days=1)  # Jan 3 locally, Jan 2 in UTC
        third = await suggest(c)
        clock.advance(minutes=5)
        after = await suggest(c)

    assert ids(first) == ids(second) == ids(again) == ids(third) == ["home0000001"]
    assert ids(after) == [] and "1 resting" in after["hint"]
