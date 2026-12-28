"""Feedback through the MCP interface: give_feedback and undo_feedback, and their effects
on suggest_videos."""

import sqlite3
from datetime import timedelta
from pathlib import Path

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeEmbedder, FakeSession, entry, video
from tests.test_suggest_videos import Hang, SlowEmbedder, cand, feed, ids, suggest, watched
from youtube_mcp.embedder import EmbedderUnavailable
from youtube_mcp.store import Store
from youtube_mcp.suggest import Candidate, GivenFeedback, SuggestSettings

ON = SuggestSettings()


async def give(c: Client, kind: str, target: str, sentiment: str = "negative") -> dict:
    result = await c.call_tool(
        "give_feedback", {"kind": kind, "target": target, "sentiment": sentiment}
    )
    assert result.structured_content is not None
    return result.structured_content


async def undo(c: Client, **args: str) -> dict:
    result = await c.call_tool("undo_feedback", args)
    assert result.structured_content is not None
    return result.structured_content


def runner_taste(session: FakeSession) -> None:
    """Make the taste trail running."""
    session.watch(*(watched(n, f"Trail running day {n}") for n in range(3)))


async def test_a_video_given_negative_feedback_is_never_suggested_again(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Desk build"), cand("home0000002", "City walk"))
    async with Client(make_server(api, suggest=ON)) as c:
        saved = await give(c, "video", "https://www.youtube.com/watch?v=home0000001")
        found = await suggest(c)

    assert saved["feedback"]["target"] == "home0000001"
    assert saved["feedback"]["label"] == "Desk build"
    assert ids(found) == ["home0000002"]
    assert "Left out 1 hidden by your Feedback" in found["hint"]


async def test_videos_very_similar_to_one_given_negative_feedback_rank_a_bit_lower(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(watched(10 + n, f"Sourdough bread {n}") for n in range(3)))
    runner_taste(session)  # newer: running ranks first
    api = feed(
        session,
        cand("runs0000001", "Ultra marathon in the mountains", "Hill Runner"),
        cand("bake0000001", "Bagels at home"),
    )
    api.videos["runs0000009"] = cand("runs0000009", "Trail running gear", "Hill Runner")[1]
    async with Client(make_server(api, suggest=ON)) as c:
        before = await suggest(c)
        await give(c, "video", "runs0000009")
        after = await suggest(c)

    assert ids(before) == ["runs0000001", "bake0000001"]
    assert ids(after) == ["bake0000001", "runs0000001"]
    assert "ranked lower: like “Trail running gear”" in after["items"][1]["reason"]


async def test_both_tools_exist_only_when_suggestions_are_on(make_server: MakeServer):
    async with Client(make_server()) as c:
        off = {t.name for t in await c.list_tools()}
    async with Client(make_server(suggest=ON)) as c:
        tools = {t.name: t for t in await c.list_tools()}

    assert not {"give_feedback", "undo_feedback"} & off
    for name in ("give_feedback", "undo_feedback"):
        tool = tools[name]
        assert tool.description and "never infer" in tool.description
        assert tool.annotations is not None and tool.annotations.read_only_hint is False
    give = tools["give_feedback"].input_schema
    assert set(give["properties"]) == {"kind", "target", "sentiment"}
    assert give["required"] == ["kind", "target", "sentiment"]


async def test_a_channel_given_negative_feedback_is_never_suggested_again(
    make_server: MakeServer, session: FakeSession
):
    session.watch(watched(1, "Assorted clip", "Loud Channel"))
    api = feed(
        session,
        cand("loud0000001", "Clip subject1", "Loud Channel"),
        cand("loud0000002", "Clip subject2", "Loud Channel"),
        cand("calm0000001", "Clip subject3", "Calm Channel"),
    )
    async with Client(make_server(api, suggest=ON)) as c:
        await c.call_tool("refresh", {})
        saved = await give(c, "channel", "  loud channel ")
        found = await suggest(c)

    assert saved["feedback"]["target"] == "Loud Channel"  # the name the Store uses
    assert saved["notice"] is None
    assert ids(found) == ["calm0000001"]
    assert "Left out 2 from channels hidden by your Feedback" in found["hint"]


async def test_a_channel_no_stored_video_has_is_matched_by_name_with_a_notice(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("new00000001", "Clip", "Future Channel"), cand("ok000000001", "Ok"))
    async with Client(make_server(api, suggest=ON)) as c:
        saved = await give(c, "channel", "FUTURE CHANNEL")
        found = await suggest(c)

    assert "No stored video" in saved["notice"]
    assert ids(found) == ["ok000000001"]


def two_subjects(session: FakeSession) -> None:
    """A taste for baking and, newer, trail running: running ranks a bit higher."""
    session.watch(*(watched(10 + n, f"Sourdough bread {n}") for n in range(3)))
    runner_taste(session)


async def test_a_subject_given_negative_feedback_ranks_lower_but_is_not_blocked(
    make_server: MakeServer, session: FakeSession
):
    two_subjects(session)
    api = feed(
        session,
        cand("runs0000001", "Ultra marathon in the mountains"),
        cand("bake0000001", "Bagels at home"),
        cand("other000001", "City walk at night"),
    )
    async with Client(make_server(api, suggest=ON)) as c:
        before = await suggest(c)
        await give(c, "subject", "trail running")
        after = await suggest(c)

    assert ids(before) == ["runs0000001", "bake0000001", "other000001"]
    assert ids(after) == ["bake0000001", "runs0000001", "other000001"]
    lower = after["items"][1]["reason"]
    assert "ranked lower: about the subject “trail running”, which you wanted less of" in lower


async def test_negative_subject_feedback_is_ignored_when_the_request_asks_for_it(
    make_server: MakeServer, session: FakeSession
):
    two_subjects(session)
    api = feed(session, cand("bake0000001", "Bagels at home"))
    api.results = {"marathon": ["runs0000001"], "bagels": ["runs0000001"]}
    api.videos["runs0000001"] = cand("runs0000001", "Ultra marathon in the mountains")[1]
    async with Client(make_server(api, suggest=ON)) as c:
        await give(c, "subject", "trail running")
        asked = await suggest(c, request="marathon")
        other = await suggest(c, request="bagels")

    # Both fit either Request (one by meaning, one as the top search result): taste decides.
    assert ids(asked) == ["runs0000001", "bake0000001"]
    assert "ranked lower" not in asked["items"][0]["reason"]
    assert ids(other) == ["bake0000001", "runs0000001"]
    assert "ranked lower" in other["items"][1]["reason"]


async def test_positive_feedback_ranks_similar_videos_a_bit_higher(
    make_server: MakeServer, session: FakeSession
):
    two_subjects(session)
    api = feed(
        session,
        cand("runs0000001", "Ultra marathon in the mountains"),
        cand("bake0000001", "Bagels at home"),
    )
    api.videos["bake0000009"] = cand("bake0000009", "Baking sourdough loaves")[1]
    async with Client(make_server(api, suggest=ON)) as c:
        before = await suggest(c)
        await give(c, "video", "bake0000009", "positive")
        by_video = await suggest(c)
        await undo(c)
        await give(c, "subject", "bagels", "positive")
        by_subject = await suggest(c)

    assert ids(before) == ["runs0000001", "bake0000001"]
    assert ids(by_video) == ["bake0000001", "runs0000001"]
    assert "ranked higher: like “Baking sourdough loaves”" in by_video["items"][0]["reason"]
    assert ids(by_subject) == ["bake0000001", "runs0000001"]
    assert "ranked higher: like the subject “bagels”" in by_subject["items"][0]["reason"]


async def test_positive_channel_feedback_ranks_its_videos_a_bit_higher(
    make_server: MakeServer, session: FakeSession
):
    session.watch(watched(1, "Assorted clip", "Good Channel"), watched(2, "Clip", "Other"))
    api = feed(
        session,
        cand("othr0000001", "Clip subject1", "Other"),
        cand("good0000001", "Clip subject2", "Good Channel"),
    )
    async with Client(make_server(api, suggest=ON)) as c:
        before = await suggest(c)
        await give(c, "channel", "good channel", "positive")
        after = await suggest(c)

    assert ids(before) == ["othr0000001", "good0000001"]
    assert ids(after) == ["good0000001", "othr0000001"]
    assert "you said you like Good Channel" in after["items"][0]["reason"]


async def test_undo_brings_a_hidden_video_and_channel_back(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Desk", "Loud"), cand("home0000002", "Walk", "Calm"))
    async with Client(make_server(api, suggest=ON)) as c:
        await give(c, "video", "home0000001")
        await give(c, "channel", "Calm")
        hidden = await suggest(c)
        latest = await undo(c)
        one_back = await suggest(c)
        named = await undo(c, kind="video", target="https://youtu.be/home0000001")
        both_back = await suggest(c)

    assert ids(hidden) == []
    assert latest["undone"]["kind"] == "channel" and latest["in_effect"] is None
    assert ids(one_back) == ["home0000002"]
    assert named["undone"]["target"] == "home0000001"
    assert ids(both_back) == ["home0000001", "home0000002"]


async def test_undo_restores_the_earlier_feedback_on_the_same_target(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Desk"), cand("home0000002", "Walk"))
    async with Client(make_server(api, suggest=ON)) as c:
        await give(c, "video", "home0000001")
        await give(c, "video", "home0000001", "positive")
        shown = await suggest(c)
        undone = await undo(c, kind="video", target="home0000001")
        hidden = await suggest(c)

    assert "home0000001" in ids(shown)
    assert undone["undone"]["sentiment"] == "positive"
    assert undone["in_effect"]["sentiment"] == "negative"
    assert ids(hidden) == ["home0000002"]


async def test_giving_the_same_feedback_twice_saves_it_once(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Desk"))
    async with Client(make_server(api, suggest=ON)) as c:
        first = await give(c, "subject", "desk builds")
        again = await give(c, "subject", "Desk Builds ")
        await undo(c)
        with pytest.raises(ToolError, match="No Feedback is in effect"):
            await undo(c)

    assert again["feedback"]["given_at"] == first["feedback"]["given_at"]
    assert again["effect"].startswith("Already saved")


async def test_undo_says_when_there_is_nothing_to_undo(make_server: MakeServer):
    async with Client(make_server(suggest=ON)) as c:
        with pytest.raises(ToolError, match="No channel Feedback on 'Nobody'"):
            await undo(c, kind="channel", target="Nobody")
        with pytest.raises(ToolError, match="both kind and target"):
            await undo(c, kind="channel")


async def test_a_video_given_feedback_no_longer_rests_and_undo_restores_its_offers(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    api = feed(session, cand("home0000001", "Desk"), cand("home0000002", "Walk"))

    async def next_day() -> list[str]:
        found = ids(await suggest(c))
        clock.advance(days=1)
        return found

    async with Client(make_server(api, suggest=ON)) as c:
        for _ in range(2):
            await next_day()
        await give(c, "video", "home0000001", "positive")
        answered = [await next_day() for _ in range(3)]
        await undo(c)
        restored = await suggest(c)

    assert answered[0] == ["home0000001", "home0000002"]
    assert all("home0000001" in a for a in answered)  # 5 offers, none counted
    assert "home0000002" not in answered[-1]  # its 3 offers: resting
    assert ids(restored) == []  # the 3rd of the 5 offers started a rest
    assert "2 resting after 3 offers" in restored["hint"]


async def test_feedback_leaves_the_taste_profile_and_watch_history_alone(
    make_server: MakeServer, session: FakeSession
):
    two_subjects(session)
    session.like(entry("liked000001", "Bagels by hand", "Baker"))
    api = feed(session, cand("runs0000001", "Ultra marathon"))
    api.videos["seen0000000"] = cand("seen0000000", "Trail running day 0")[1]

    async def views(c: Client) -> list[object]:
        calls = [
            ("get_taste_profile", {}),
            ("get_recent_watch_history", {"limit": 50}),
            ("get_liked", {}),
            ("search_history", {"query": "running"}),
        ]
        return [(await c.call_tool(name, args)).structured_content for name, args in calls]

    async with Client(make_server(api, suggest=ON)) as c:
        before = await views(c)
        await give(c, "subject", "trail running")
        await give(c, "video", "seen0000000")
        await give(c, "channel", "Baker")
        await give(c, "subject", "bread", "positive")
        after = await views(c)

    assert after == before


async def test_subject_feedback_saved_without_the_embedder_applies_once_it_is_back(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    two_subjects(session)
    api = feed(
        session,
        cand("runs0000001", "Ultra marathon in the mountains"),
        cand("bake0000001", "Bagels at home"),
    )
    no_rest = SuggestSettings(rest_after_offers=10)
    async with Client(make_server(api, suggest=no_rest)) as c:
        await suggest(c)  # the Taste signals are embedded
        embedder.error = EmbedderUnavailable("The embedding model could not be loaded.")
        saved = await give(c, "subject", "trail running")
        down = await suggest(c)
        embedder.error = None
        back = await suggest(c)
        again = await suggest(c)

    assert "could not be loaded" in saved["notice"]
    assert "Feedback on similar videos and subjects isn't applied" in down["notice"]
    assert ids(back) == ["bake0000001", "runs0000001"]
    assert ids(again) == ["bake0000001", "runs0000001"]
    assert embedder.embedded.count("trail running") == 1  # stored once embedded


async def test_a_store_from_before_feedback_opens_keeps_its_log_and_takes_feedback(
    make_server: MakeServer, session: FakeSession, tmp_path: Path
):
    db = sqlite3.connect(tmp_path / "youtube_mcp.db")
    with db:
        db.executescript(BEFORE_FEEDBACK)
        db.executemany(
            "INSERT INTO suggestion_log (video_id, request, place, offered_at) VALUES (?,?,?,?)",
            [("home0000001", None, 0, f"2025-12-3{n}T00:00:00+00:00") for n in range(2)],
        )
    db.close()
    api = feed(session, cand("home0000001", "Desk"), cand("home0000002", "Walk"))
    async with Client(make_server(api, suggest=ON)) as c:
        third = await suggest(c)
        rested = await suggest(c)
        await give(c, "video", "home0000002", "positive")
        kept = await suggest(c)

    assert ids(third) == ["home0000001", "home0000002"]
    assert ids(rested) == ["home0000002"]  # the 2 earlier offers counted
    assert ids(kept) == ["home0000002"]


BEFORE_FEEDBACK = """
CREATE TABLE suggestion_log (
    seq INTEGER PRIMARY KEY,
    video_id TEXT NOT NULL,
    request TEXT,
    place INTEGER NOT NULL,
    offered_at TEXT NOT NULL
);
"""
"""Part of the Store schema before Feedback (the rest is created on open)."""


async def test_feedback_is_kept_with_when_it_was_given_and_undone(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, tmp_path: Path
):
    api = feed(session, cand("home0000001", "Desk", "Loud"))
    async with Client(make_server(api, suggest=ON)) as c:
        saved = await give(c, "video", "home0000001")
        clock.advance(days=1)
        await give(c, "channel", "Loud")
        clock.advance(days=1)
        await undo(c)

    given = Store(tmp_path / "youtube_mcp.db").feedback()
    assert [(f.kind, f.target, f.positive) for f in given] == [
        ("video", "home0000001", False),
        ("channel", "Loud", False),
    ]
    start = clock.now - timedelta(days=2)
    assert saved["feedback"]["given_at"].startswith(start.date().isoformat())
    assert [(f.given_at, f.undone_at) for f in given] == [
        (start, None),
        (start + timedelta(days=1), clock.now),
    ]


class UnwritableFeedbackVectors(Store):
    """A Store that can't store Feedback vectors, e.g. a full disk."""

    def set_feedback_vector(self, *args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("database or disk is full")


async def test_feedback_embedded_later_applies_even_when_its_vector_cant_be_stored(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    two_subjects(session)
    api = feed(
        session,
        cand("runs0000001", "Ultra marathon in the mountains"),
        cand("bake0000001", "Bagels at home"),
    )
    async with Client(make_server(api, suggest=ON, store=UnwritableFeedbackVectors)) as c:
        await c.call_tool("refresh", {})
        embedder.error = EmbedderUnavailable("The embedding model could not be loaded.")
        await give(c, "subject", "trail running")
        embedder.error = None
        found = await suggest(c)

    assert ids(found) == ["bake0000001", "runs0000001"]
    assert found["notice"] is None or "embedding" not in found["notice"]


async def test_feedback_on_an_unknown_video_hides_it_but_affects_no_similar_ones(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Desk"))
    async with Client(make_server(api, suggest=ON)) as c:
        saved = await give(c, "video", "gone0000001")

    assert saved["feedback"]["label"] == "gone0000001"
    assert "Similar videos are unaffected" in saved["notice"]


async def test_feedback_on_video_ids_is_case_sensitive(
    make_server: MakeServer, session: FakeSession
):
    api = feed(session, cand("home0000001", "Desk"), cand("HOME0000001", "Other"))
    async with Client(make_server(api, suggest=ON)) as c:
        await give(c, "video", "home0000001")
        found = await suggest(c)
        with pytest.raises(ToolError, match="No video Feedback"):
            await undo(c, kind="video", target="HOME0000001")

    assert ids(found) == ["HOME0000001"]


@pytest.mark.parametrize("target", ["", "   "])
async def test_an_empty_target_is_refused(make_server: MakeServer, target: str):
    async with Client(make_server(suggest=ON)) as c:
        with pytest.raises(ToolError, match="target is empty"):
            await give(c, "subject", target)
        given = (await c.call_tool("undo_feedback", {}, raise_on_error=False)).is_error

    assert given  # nothing was saved to undo


async def test_feedback_left_unembedded_when_embedding_is_too_slow_stays_so(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, tmp_path: Path
):
    hang = Hang(clock, 31)
    slow = SlowEmbedder(hang)
    two_subjects(session)
    api = feed(session, cand("runs0000001", "Ultra marathon"), cand("bake0000001", "Bagels"))
    try:
        async with Client(make_server(api, embedder_=slow, suggest=ON)) as c:
            await c.call_tool("refresh", {})
            slow.error = EmbedderUnavailable("The embedding model could not be loaded.")
            await give(c, "subject", "trail running")
            slow.error = None
            hang.armed = True
            found = await suggest(c)
    finally:
        hang.release.set()

    assert "embedding the Candidates took too long" in found["notice"]
    assert "Feedback on similar videos and subjects isn't applied" in found["notice"]
    (stored,) = Store(tmp_path / "youtube_mcp.db").feedback()
    assert stored.vector is None and stored.model is None


async def test_scripts_get_the_feedback_in_effect_at_a_past_time_and_its_hard_blocks(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, tmp_path: Path
):
    api = feed(session, cand("home0000001", "Desk", "Loud"))
    async with Client(make_server(api, suggest=ON)) as c:
        await give(c, "video", "home0000001")
        clock.advance(days=1)
        await give(c, "channel", "Loud")
        clock.advance(days=1)
        await undo(c, kind="video", target="home0000001")

    store = Store(tmp_path / "youtube_mcp.db")
    day = timedelta(days=1)
    first, second, now = clock.now - 2 * day, clock.now - day, clock.now
    in_effect = {
        at: [(f.kind, f.target) for f in store.feedback_in_effect(at)]
        for at in (first - day, first, second, now)
    }
    assert in_effect == {
        first - day: [],
        first: [("video", "home0000001")],
        second: [("video", "home0000001"), ("channel", "Loud")],
        now: [("channel", "Loud")],
    }
    candidates = [
        Candidate(video("home0000001", channel="Quiet"), {"home feed": 0}),
        Candidate(video("home0000002", channel="LOUD"), {"home feed": 1}),
        Candidate(video("home0000003", channel="Quiet"), {"home feed": 2}),
    ]
    kept, left_out = GivenFeedback(store.feedback_in_effect(second)).hide(candidates)
    assert [k.video.id for k in kept] == ["home0000003"]
    assert sum(left_out.values()) == 2
