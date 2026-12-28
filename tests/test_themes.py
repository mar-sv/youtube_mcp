"""Themes in the taste profile: get_taste_profile through the MCP interface."""

import zlib
from collections.abc import Sequence
from datetime import date, timedelta

import numpy as np
import pytest
from fastmcp import Client
from sklearn.cluster import HDBSCAN

from tests.conftest import MakeServer
from tests.fakes import FakeClock, FakeEmbedder, FakeSession, HeldRunner, entry
from youtube_mcp.embedder import EmbedderUnavailable
from youtube_mcp.session import HistoryEntry
from youtube_mcp.store import Store


async def profile(c: Client) -> dict:
    result = await c.call_tool("get_taste_profile", {})
    assert result.structured_content is not None
    return result.structured_content


RUNNING_TITLES = [
    "MOAB240 ultra: until I break",
    "My first trail ultra",
    "Barkley Marathons explained",
    "Vårt FÖRSTA Ultramaraton",
    "UTMB race day in the mountains",
    "Training for a mountain ultra",
    "Why I love trail running",
]


async def test_a_subject_watched_across_many_single_video_channels_is_one_theme(
    make_server: MakeServer, session: FakeSession
):
    day = date(2025, 12, 31)
    session.watch(
        *(
            entry(f"run{n:08d}", title, f"Runner {n}", watch_day=day - timedelta(days=n))
            for n, title in enumerate(RUNNING_TITLES)
        )
    )
    session.watch(
        *(entry(f"bake{n:07d}", f"Sourdough bread {n}", "Joshua Weissman") for n in range(5))
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    assert "topics" not in found
    running = next(t for t in found["themes"] if t["channels"] > 1)
    assert running["videos"] == 7
    assert running["channels"] == 7
    assert running["last_seen"] == "2025-12-31"
    assert running["samples"] == [
        {"id": f"run{n:08d}", "title": title} for n, title in enumerate(RUNNING_TITLES[:5])
    ]
    assert "ultra" in running["keywords"]
    baking = next(t for t in found["themes"] if t["channels"] == 1)
    assert (baking["videos"], baking["last_seen"]) == (5, None)
    assert set(baking["keywords"][:2]) == {"sourdough", "bread"}
    assert found["notice"] is None


def running(n: int, **kw) -> HistoryEntry:
    return entry(f"run{n:08d}", f"Trail running day {n}", f"Runner {n}", **kw)


async def test_shorts_music_plays_and_barely_watched_entries_never_count(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        *(running(n, watched_percent=80) for n in range(5)),
        running(5, short=True),
        running(6, music_play=True),
        running(7, watched_percent=10),
    )
    session.like(
        running(8, short=True),
        entry("mmmmmmmmm01", "Trail running anthem", "Singer - Topic", music_play=True),
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    assert [(t["videos"], t["channels"]) for t in found["themes"]] == [(5, 5)]


async def test_recent_viewing_outweighs_old_viewing(make_server: MakeServer, session: FakeSession):
    session.watch(*(entry(f"bake{n:07d}", f"Sourdough bread {n}", "Baker") for n in range(7)))
    # Barely watched: they age the bakes but never cluster. (The fake's fillers are exactly
    # equidistant, a tie HDBSCAN with min_samples=2 resolves by lumping them into a group.)
    session.watch(
        *(
            entry(f"mid{n:08d}", f"Filler {n}", f"Filler {n}", watched_percent=10)
            for n in range(600)
        )
    )
    session.watch(*(running(n) for n in range(5)))
    async with Client(make_server()) as c:
        found = await profile(c)

    assert [t["videos"] for t in found["themes"]] == [5, 7]  # running first


async def test_liked_videos_weigh_more_than_plain_watches(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(entry(f"bake{n:07d}", f"Sourdough bread {n}", "Baker") for n in range(9)))
    session.like(*(running(n) for n in range(5)))
    async with Client(make_server()) as c:
        found = await profile(c)

    assert [t["videos"] for t in found["themes"]] == [5, 9]  # running first


async def test_videos_that_fit_no_group_are_left_out(make_server: MakeServer, session: FakeSession):
    session.watch(
        entry("odd00000001", "Cat compilation", "Cats"),
        *(running(n) for n in range(5)),
        entry("odd00000002", "Tax return walkthrough", "Accountant"),
        entry("odd00000003", "Lego castle build", "Bricks"),
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    assert [t["videos"] for t in found["themes"]] == [5]
    assert not any(s["id"] == "odd00000001" for t in found["themes"] for s in t["samples"])


@pytest.mark.parametrize("n", [5, 8, 12, 30])
async def test_a_history_with_no_shared_subject_has_no_themes(
    make_server: MakeServer, session: FakeSession, n: int
):
    session.watch(
        *(entry(f"odd{i:08d}", f"Unrelated thing {i} xyz{i * 7919}", f"Ch {i}") for i in range(n))
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    assert found["themes"] == []
    assert found["notice"] is None


class NoisyEmbedder:
    """Random 384-d directions, like unrelated videos under a real model, except that
    texts about running point (nearly) the same way."""

    model = "noisy"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            v = np.random.default_rng(zlib.crc32(text.encode())).normal(size=384)
            if "running" in text.casefold():
                v = 0.1 * v + 10 * np.eye(384)[0]
            rows.append(v)
        return np.array(rows, np.float32)


async def test_unrelated_videos_never_form_a_theme_beside_a_real_one(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        *(entry(f"odd{i:08d}", f"Unrelated thing {i}", f"Ch {i}") for i in range(200)),
        *(running(n) for n in range(6)),
    )
    async with Client(make_server(embedder_=NoisyEmbedder())) as c:
        found = await profile(c)

    (theme,) = found["themes"]  # HDBSCAN may pull in a stray neighbour, nothing more
    assert theme["videos"] in (6, 7)
    assert "running" in theme["keywords"]


async def test_a_failing_embedder_leaves_the_rest_of_the_profile_working(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(*(running(n) for n in range(5)), *(baking(n) for n in range(5)))
    embedder.error = RuntimeError("model crashed")
    async with Client(make_server()) as c:
        found = await profile(c)

    assert found["themes"] == []
    assert "Themes are unavailable" in found["notice"]  # not "still being built" forever
    assert "still being built" not in found["notice"]
    assert {ch["channel"] for ch in found["channels"]} >= {"Baker", "Runner 0"}


async def test_a_model_that_fails_to_load_makes_themes_unavailable_and_nothing_else(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(*(running(n) for n in range(5)), *(baking(n) for n in range(5)))
    embedder.error = EmbedderUnavailable("The embedding model failed to load: disk full")
    async with Client(make_server()) as c:
        found = await profile(c)
        searched = await c.call_tool("search_history", {"query": "sourdough"})
        recent = await c.call_tool("get_recent_watch_history", {})

    assert found["themes"] == []
    assert "Themes are unavailable" in found["notice"]
    assert "disk full" in found["notice"]
    assert "still being built" not in found["notice"]
    assert {ch["channel"] for ch in found["channels"]} >= {"Baker", "Runner 0"}
    assert searched.structured_content is not None
    assert len(searched.structured_content["items"]) == 5
    assert recent.structured_content is not None
    assert len(recent.structured_content["items"]) == 10


async def test_themes_appear_once_the_model_loads_after_failing(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder, clock: FakeClock
):
    session.watch(*(running(n) for n in range(5)), *(baking(n) for n in range(5)))
    embedder.error = EmbedderUnavailable("offline")
    async with Client(make_server()) as c:
        await profile(c)
        embedder.error = None
        await c.call_tool("refresh", {})
        found = await profile(c)

    assert len(found["themes"]) == 2
    assert found["notice"] is None


async def test_lists_at_most_twelve_themes(make_server: MakeServer, session: FakeSession):
    session.watch(
        *(
            entry(f"s{s:02d}v{v:07d}", f"subject{s} part {v}", f"Channel {s}")
            for s in range(15)
            for v in range(5)
        )
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    assert len(found["themes"]) == 12
    assert all(t["videos"] == 5 for t in found["themes"])


def baking(n: int, **kw) -> HistoryEntry:
    return entry(f"bake{n:07d}", f"Sourdough bread {n}", "Baker", **kw)


async def test_themes_wait_with_a_notice_while_vectors_are_built(
    make_server: MakeServer, session: FakeSession
):
    session.watch(*(running(n) for n in range(5)), *(baking(n) for n in range(5)))
    runner = HeldRunner()
    async with Client(make_server(runner=runner)) as c:
        building = await profile(c)
        runner.run()
        built = await profile(c)

    assert building["themes"] == []
    assert "still being built" in building["notice"]
    assert {ch["channel"] for ch in building["channels"]} >= {"Baker", "Runner 0"}
    assert len(built["themes"]) == 2
    assert built["notice"] is None


async def test_building_notice_joins_the_stale_data_notice(
    make_server: MakeServer, session: FakeSession, clock: FakeClock
):
    session.watch(*(running(n) for n in range(5)))
    runner = HeldRunner()
    async with Client(make_server(runner=runner)) as c:
        await c.call_tool("refresh", {})
        session.expired = True
        clock.advance(hours=2)
        found = await profile(c)

    assert "open Firefox and visit YouTube" in found["notice"]
    assert "still being built" in found["notice"]
    assert [ch["channel"] for ch in found["channels"]][:1] == ["Runner 0"]


async def test_after_a_refresh_only_new_videos_are_embedded(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder, clock: FakeClock
):
    session.watch(*(running(n) for n in range(5)))
    session.like(entry("liked000001", "Loved bagels", "Baker"))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
        first = list(embedder.embedded)
        session.watch(*(baking(n) for n in range(5)))
        await c.call_tool("refresh", {})
        found = await profile(c)

    assert sorted(first) == sorted(
        [f"Trail running day {n} — Runner {n}" for n in range(5)] + ["Loved bagels — Baker"]
    )
    assert sorted(embedder.embedded[len(first) :]) == [
        f"Sourdough bread {n} — Baker" for n in range(5)
    ]
    assert sorted(t["videos"] for t in found["themes"]) == [5, 6]  # recomputed with new videos


async def test_a_different_model_re_embeds_everything(
    make_server: MakeServer, session: FakeSession, embedder: FakeEmbedder
):
    session.watch(*(running(n) for n in range(5)), *(baking(n) for n in range(5)))
    async with Client(make_server()) as c:
        await c.call_tool("refresh", {})
    same = FakeEmbedder(embedder.model)
    other = FakeEmbedder("another-model")
    async with Client(make_server(embedder_=same)) as c:
        await profile(c)
    async with Client(make_server(embedder_=other)) as c:
        found = await profile(c)

    assert same.embedded == []
    assert len(other.embedded) == 10
    assert len(found["themes"]) == 2


async def test_unchanged_themes_are_served_from_cache(
    make_server: MakeServer, session: FakeSession, monkeypatch
):
    session.watch(*(running(n) for n in range(5)), *(baking(n) for n in range(5)))
    async with Client(make_server()) as c:
        first = await profile(c)
        monkeypatch.setattr(HDBSCAN, "fit", lambda *a, **k: pytest.fail("recomputed"))
        second = await profile(c)

    assert second == first


async def test_the_building_notice_is_served_from_cache(
    make_server: MakeServer, session: FakeSession, monkeypatch
):
    session.watch(*(running(n) for n in range(5)))
    async with Client(make_server(runner=HeldRunner())) as c:
        first = await profile(c)
        monkeypatch.setattr(Store, "missing_embeddings", lambda *a: pytest.fail("queried"))
        second = await profile(c)

    assert "still being built" in second["notice"]
    assert second == first


async def test_the_profile_never_clusters_and_serves_previous_themes_while_rebuilding(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, monkeypatch
):
    session.watch(*(running(n) for n in range(5)), *(baking(n) for n in range(5)))
    runner = HeldRunner()
    async with Client(make_server(runner=runner)) as c:
        await profile(c)
        runner.run()
        before = await profile(c)
        session.watch(*(baking(n) for n in range(5, 8)))
        clock.advance(hours=2)
        with monkeypatch.context() as m:
            m.setattr(HDBSCAN, "fit", lambda *a, **k: pytest.fail("clustered in the tool call"))
            rebuilding = await profile(c)
        runner.run()
        rebuilt = await profile(c)

    assert sorted(t["videos"] for t in before["themes"]) == [5, 5]
    assert rebuilding["themes"] == before["themes"]
    assert rebuilding["notice"] is None
    assert next(ch for ch in rebuilding["channels"] if ch["channel"] == "Baker")["watched"] == 8
    assert sorted(t["videos"] for t in rebuilt["themes"]) == [5, 8]


async def test_an_hourly_refresh_that_changes_nothing_keeps_the_themes(
    make_server: MakeServer, session: FakeSession, clock: FakeClock, monkeypatch
):
    session.watch(
        *(running(n) for n in range(5)), *(baking(n, watched_percent=50) for n in range(5))
    )
    session.like(entry("liked000001", "Loved bagels", "Baker"))
    async with Client(make_server()) as c:
        first = await profile(c)
        monkeypatch.setattr(HDBSCAN, "fit", lambda *a, **k: pytest.fail("recomputed"))
        clock.advance(hours=2)
        second = await profile(c)

    assert second == first


async def test_a_video_close_to_a_theme_but_outside_its_dense_core_joins_it(
    make_server: MakeServer, session: FakeSession
):
    session.watch(
        *(running(n) for n in range(6)),
        # Running plus two other subjects: cosine ~0.57 to the running Theme, so it joins.
        entry("mix00000001", "Running with subject40 subject41", "Mixer"),
        # Running plus three: cosine ~0.49, too far.
        entry("mix00000002", "Running with subject50 subject51 subject52", "Far"),
    )
    async with Client(make_server()) as c:
        found = await profile(c)

    (theme,) = found["themes"]
    assert theme["videos"] == 7
    assert theme["channels"] == 7
