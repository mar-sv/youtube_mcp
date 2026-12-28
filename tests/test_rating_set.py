"""The rating set collection script, run through its entry point on made-up data in a
temporary folder, with a fake session, Data API and Embedder (spec #26, ticket #34)."""

import logging
import shutil
import sqlite3
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from fastmcp import Client

from scripts.collect_rating_set import main as collect
from scripts.rating_set import (
    Rating,
    Ratings,
    frozen_store,
    load_set,
    rating_order,
    save_ratings,
)
from scripts.replay import main as replay
from tests.fakes import (
    FakeClock,
    FakeDataApi,
    FakeEmbedder,
    FakeSession,
    entry,
    run_now,
    up_next,
    video,
)
from youtube_mcp.data_api import QuotaExceeded, VideoDetails
from youtube_mcp.server import create_server, taste_from_store
from youtube_mcp.store import Store, embedding_text
from youtube_mcp.suggest import (
    ADJACENT,
    CHANNEL,
    HOME_FEED,
    SUBJECT,
    VIDEO,
    YOUTUBE_SEARCH,
    SuggestSettings,
    rank,
    up_next_source,
)

REQUEST = "trail running videos"


class World:
    """A live Store and the YouTube the collection script sees: home feed `home…` (60,
    about baking), search results `srch…` for REQUEST (30, about running), and Up next of
    the latest video watched most of (`next…`, 10)."""

    def __init__(self, tmp_path: Path):
        self.root = tmp_path
        self.live = tmp_path / "live" / "youtube_mcp.db"
        self.out = tmp_path / "set"
        self.requests = tmp_path / "requests.txt"
        self.requests.write_text(f"{REQUEST}\n-\n", encoding="utf-8")
        self.session = FakeSession()
        self.embedder = FakeEmbedder()
        watched = [
            entry(f"seen{n:07d}", f"Ultra trail race {n}", f"Runner {n}", watched_percent=90)
            for n in range(5)
        ]
        store = Store(self.live)
        store.backfill_watched(watched, watched_at=FakeClock()())
        texts = [embedding_text(w.title, w.channel, None) for w in watched]
        store.store_embeddings(
            self.embedder.model,
            [w.id for w in watched],
            texts,
            self.embedder.embed(texts),
        )
        store.close()
        home = [video(f"home{n:07d}", f"Sourdough bread {n}", f"Baker {n}") for n in range(60)]
        found = [video(f"srch{n:07d}", f"Trail marathon {n}", f"Racer {n}") for n in range(30)]
        later = [video(f"next{n:07d}", f"Ultra running {n}", f"Coach {n}") for n in range(10)]
        self.session.home = [entry(v.id, v.title, v.channel) for v in home]
        self.session.up_next_lists = {"seen0000000": [up_next(v.id) for v in later]}
        self.data_api = FakeDataApi(
            [*home, *found, *later], results={REQUEST: [v.id for v in found]}
        )

    def collect(self, *args: str) -> None:
        collect(
            [
                "--requests",
                str(self.requests),
                "--store",
                str(self.live),
                "--out",
                str(self.out),
                *args,
            ],
            session=self.session,
            data_api=self.data_api,
            embedder=self.embedder,
            clock=FakeClock(),
        )


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def test_each_request_gets_about_20_candidates_with_sources_details_and_vectors(world: World):
    world.collect()

    found = load_set(world.out)
    assert [r.text for r in found.requests] == [REQUEST, None]
    assert found.model == world.embedder.model
    with_request, without = found.requests
    assert len(with_request.candidates) == len(without.candidates) == 20
    # The baseline's top 5 are always in: YouTube search order with a Request ...
    assert with_request.baseline[:5] == [f"srch{n:07d}" for n in range(5)]
    assert with_request.baseline_source == YOUTUBE_SEARCH
    # ... the home feed's without one.
    assert without.baseline[:5] == [f"home{n:07d}" for n in range(5)]
    assert without.baseline_source == HOME_FEED
    first = next(c for c in without.candidates if c.video.id == "home0000000")
    assert first.video.title == "Sourdough bread 0" and first.video.channel == "Baker 0"
    assert first.places == {HOME_FEED: 0}
    # Vectors read back exactly as the Embedder gave them: no re-embedding needed.
    (expected,) = FakeEmbedder().embed([embedding_text("Sourdough bread 0", "Baker 0", None)])
    assert first.vector is not None and np.array_equal(first.vector, expected)
    assert with_request.vector is not None
    assert np.array_equal(with_request.vector, FakeEmbedder().embed([REQUEST])[0])
    # Collecting is not offering: no Suggestion is logged, so nothing rests.
    every = [c.video.id for r in found.requests for c in r.candidates]
    assert frozen_store(world.out).logged_suggestions(every) == []


def test_candidates_keep_every_source_that_listed_them(world: World):
    world.session.home.insert(3, entry("next0000004", "Ultra running 4", "Coach 4"))

    world.collect()

    without = load_set(world.out).requests[1]
    both = next(c for c in without.candidates if c.video.id == "next0000004")
    assert both.places == {HOME_FEED: 3, up_next_source("Ultra trail race 0"): 4}


async def test_after_the_baselines_top_come_the_suggestions_suggest_videos_makes(world: World):
    copy = world.root / "server" / "youtube_mcp.db"
    copy.parent.mkdir()
    shutil.copy(world.live, copy)
    server = create_server(
        store=Store(copy),
        session=world.session,
        data_api=world.data_api,
        clock=FakeClock(),
        embedder=world.embedder,
        runner=run_now,
        suggest=SuggestSettings(),
    )
    async with Client(server) as c:
        result = await c.call_tool("suggest_videos", {})
    assert result.structured_content is not None
    suggested = {i["id"] for i in result.structured_content["items"]}
    assert len(suggested) == 10 and any(i.startswith("next") for i in suggested)

    expected = {*(f"home{n:07d}" for n in range(5)), *suggested}

    # Room for exactly those: none is left for random ones.
    world.collect("--per-request", str(len(expected)))

    without = load_set(world.out).requests[1]
    assert {c.video.id for c in without.candidates} == expected


def test_feedback_in_the_live_store_hides_and_steers_what_is_collected(world: World):
    def with_request() -> set[str]:
        return {c.video.id for c in load_set(world.out).requests[0].candidates}

    # Room for YouTube's top 5 and the ranking's first pick past them, nothing random.
    world.collect("--per-request", "6")
    assert "srch0000010" not in with_request()  # the search results tie on taste
    assert "srch0000002" in with_request()

    store = Store(world.live)
    when = FakeClock()()
    store.add_feedback(VIDEO, "srch0000002", False, "Trail marathon 2", None, None, None, when)
    store.add_feedback(CHANNEL, "Racer 3", False, "Racer 3", None, None, None, when)
    store.add_feedback(CHANNEL, "Racer 10", True, "Racer 10", None, None, None, when)
    store.close()

    world.collect("--per-request", "6", "--overwrite")

    found = with_request()
    assert "srch0000002" not in found and "srch0000003" not in found  # hidden
    assert "srch0000010" in found  # steered up past the others


def test_the_ranking_runs_again_offline_on_the_stored_set_and_frozen_store(world: World):
    world.collect()

    found = load_set(world.out)
    store = frozen_store(world.out)
    taste = taste_from_store(store, found.model, SuggestSettings())
    without = found.requests[1]
    ranked = rank(without.candidates, taste, SuggestSettings(), without.request)

    assert ranked and all(r.score is not None for r in ranked)
    # The ranking's own top picks are in the set: running videos low in the home feed.
    assert ranked[0].candidate.video.id.startswith("next")


def test_the_live_store_is_neither_written_nor_migrated(world: World):
    # A Store as an older version left it: no Watch progress, no embedded text.
    old = world.root / "old" / "youtube_mcp.db"
    old.parent.mkdir()
    with sqlite3.connect(old) as db:
        db.executescript(
            "CREATE TABLE watch_history (seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, "
            "title TEXT NOT NULL, channel TEXT NOT NULL, url TEXT NOT NULL, "
            "duration_seconds INTEGER, watched_at TEXT NOT NULL);"
            "CREATE TABLE embeddings (video_id TEXT NOT NULL, model TEXT NOT NULL, "
            "vector BLOB NOT NULL, PRIMARY KEY (video_id, model));"
            "INSERT INTO watch_history VALUES "
            "(1, 'seen0000009', 'Old watch', 'Old channel', 'https://x', 600, '2025-01-01');"
        )
    db.close()
    before, mtime = old.read_bytes(), old.stat().st_mtime_ns
    world.live = old

    world.collect()

    assert old.read_bytes() == before and old.stat().st_mtime_ns == mtime
    assert sorted(p.name for p in old.parent.iterdir()) == ["youtube_mcp.db"]
    with sqlite3.connect(f"{old.as_uri()}?mode=ro", uri=True) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(watch_history)")}
    assert "watched_percent" not in columns
    # The frozen copy holds the same Watch history.
    assert [w.id for w in frozen_store(world.out).all_watched()] == ["seen0000009"]


def test_an_existing_set_is_kept_unless_overwrite_is_given(world: World):
    world.collect()
    first = (world.out / "set.json").read_bytes()
    (world.out / "ratings.json").write_text("{}", encoding="utf-8")
    world.session.home.reverse()

    with pytest.raises(SystemExit, match="--overwrite"):
        world.collect()
    assert (world.out / "set.json").read_bytes() == first
    assert (world.out / "ratings.json").read_text(encoding="utf-8") == "{}"


def test_overwrite_moves_the_old_set_and_its_ratings_to_a_backup(
    world: World, capsys: pytest.CaptureFixture[str]
):
    world.collect()
    old_set = (world.out / "set.json").read_bytes()
    old_watched = [w.id for w in frozen_store(world.out).all_watched()]
    (world.out / "ratings.json").write_text("{}", encoding="utf-8")
    world.session.home.reverse()

    world.collect("--overwrite")

    assert load_set(world.out).requests[1].baseline[0] == "home0000059"
    assert not (world.out / "ratings.json").exists()  # they rated the old set
    (backup,) = [p for p in world.out.iterdir() if p.is_dir()]
    assert str(backup) in capsys.readouterr().out
    # The backup is a whole set again: set, frozen Store and Ratings.
    assert (backup / "set.json").read_bytes() == old_set
    assert (backup / "ratings.json").read_text(encoding="utf-8") == "{}"
    assert [w.id for w in frozen_store(backup).all_watched()] == old_watched

    world.collect("--overwrite")  # a second backup beside the first
    assert len([p for p in world.out.iterdir() if p.is_dir()]) == 2


def test_a_failed_overwrite_leaves_the_old_set_and_ratings_in_place(world: World):
    world.collect()
    old_set = (world.out / "set.json").read_bytes()
    (world.out / "ratings.json").write_text("{}", encoding="utf-8")
    world.embedder.error = RuntimeError("embedding broke")

    with pytest.raises(SystemExit, match="Embedding failed"):
        world.collect("--overwrite")

    assert (world.out / "set.json").read_bytes() == old_set
    assert (world.out / "ratings.json").read_text(encoding="utf-8") == "{}"
    assert frozen_store(world.out).all_watched()
    assert sorted(p.name for p in world.out.iterdir() if p.is_dir()) == []


def test_the_random_samples_seed_is_recorded(world: World):
    world.collect()

    assert isinstance(load_set(world.out).sample_seed, int)


def test_output_inside_the_repo_is_refused(world: World):
    world.out = Path(__file__).resolve().parent / "rating_set_must_not_exist"

    with pytest.raises(SystemExit, match="inside the repo"):
        world.collect()
    assert not world.out.exists()


def test_a_request_whose_baseline_source_fails_writes_no_set(world: World):
    world.data_api.results = {}  # the search finds nothing

    with pytest.raises(SystemExit, match="YouTube search"):
        world.collect()
    assert not (world.out / "set.json").exists()
    assert not list(world.out.glob("store*.db"))


def test_the_rating_order_is_shuffled_and_the_same_for_the_same_seed(world: World):
    world.collect()
    found = load_set(world.out)
    stored = [(r.id, c.video.id) for r in found.requests for c in r.candidates]

    order = rating_order(found, seed=7)

    assert sorted(order) == sorted(stored)
    assert order != stored
    assert rating_order(found, seed=7) == order


def test_feedback_embedded_while_collecting_is_saved_in_the_frozen_copy_only(world: World):
    # Saved while the Embedder was unavailable: no vector yet.
    store = Store(world.live)
    when = FakeClock()()
    store.add_feedback(SUBJECT, "bread", False, "bread", "bread", None, None, when)
    store.close()

    world.collect()

    (frozen,) = frozen_store(world.out).feedback()
    assert frozen.model == world.embedder.model
    assert frozen.vector is not None
    assert np.array_equal(frozen.vector, FakeEmbedder().embed(["bread"])[0])
    (live,) = Store(world.live).feedback()
    assert live.vector is None and live.model is None  # the live Store is never written


SECRET_TITLE = "Ultra trail race"  # Watch history titles, named by Up next sources


def test_output_names_requests_by_id_only_unless_show_text_is_given(
    world: World, capsys: pytest.CaptureFixture[str]
):
    world.collect()

    out, err = capsys.readouterr()
    assert "r1" in err and "r2" in err
    assert REQUEST not in out + err and SECRET_TITLE not in out + err

    world.collect("--overwrite", "--show-text")

    err = capsys.readouterr().err
    assert REQUEST in err


def test_failure_exits_carry_no_request_or_notice_unless_show_text_is_given(world: World):
    world.data_api.results = {}  # the search finds nothing
    world.session.up_next_error = RuntimeError("Up next broke")  # its notice names a title

    with pytest.raises(SystemExit) as failed:
        world.collect()
    message = str(failed.value)
    assert "YouTube search" in message and "r1" in message and "--show-text" in message
    assert REQUEST not in message and SECRET_TITLE not in message

    with pytest.raises(SystemExit) as failed:
        world.collect("--show-text")
    message = str(failed.value)
    assert REQUEST in message and SECRET_TITLE in message


def test_embedding_failure_exits_carry_no_request_unless_show_text_is_given(world: World):
    world.embedder.error = RuntimeError("embedding broke")
    world.session.up_next_error = RuntimeError("Up next broke")

    with pytest.raises(SystemExit) as failed:
        world.collect()
    message = str(failed.value)
    assert "Embedding failed" in message and "r1" in message
    assert REQUEST not in message and SECRET_TITLE not in message

    with pytest.raises(SystemExit) as failed:
        world.collect("--show-text")
    assert REQUEST in str(failed.value) and SECRET_TITLE in str(failed.value)


def last_resort_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Logging as a script run from the shell has it: no root handler, so Python's
    last-resort handler prints warnings to stderr. Called in the test body: pytest adds
    its capture handlers after fixtures are set up."""
    monkeypatch.setattr(logging.root, "handlers", [])


def test_no_source_answering_exits_naming_the_request_by_id_only(
    world: World, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    last_resort_logging(monkeypatch)
    world.session.expired = True  # home feed and every Up next fail ...
    world.data_api.error = QuotaExceeded()  # ... and so does the search

    with pytest.raises(SystemExit) as failed:
        world.collect()
    message = str(failed.value)
    out, err = capfd.readouterr()
    assert "Gathering Candidates failed for r1" in message and "--show-text" in message
    for shown in (message, out, err):
        assert REQUEST not in shown and SECRET_TITLE not in shown

    with pytest.raises(SystemExit) as failed:
        world.collect("--show-text")
    assert SECRET_TITLE in str(failed.value)


def test_log_records_that_name_watched_videos_reach_stderr_only_with_show_text(
    world: World, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    last_resort_logging(monkeypatch)
    world.session.up_next_error = RuntimeError("Up next broke")  # logged with the source

    world.collect()

    err = capfd.readouterr().err
    assert SECRET_TITLE not in err and REQUEST not in err
    assert "--show-text" in err  # told that something was hidden

    world.collect("--overwrite", "--show-text")

    err = capfd.readouterr().err
    assert SECRET_TITLE in err and "Up next broke" in err


def test_a_failed_details_fetch_exits_without_blaming_the_sources(world: World):
    class DetailsFail(FakeDataApi):
        def get_videos(self, ids: list[str]) -> list[VideoDetails]:
            raise QuotaExceeded()

    world.data_api = DetailsFail(results=world.data_api.results)

    with pytest.raises(SystemExit) as failed:
        world.collect()
    message = str(failed.value)
    assert "No source" not in message
    assert "Gathering Candidates failed for r1" in message and "--show-text" in message
    assert REQUEST not in message and SECRET_TITLE not in message


def test_a_source_failing_after_collection_ends_prints_nothing_without_show_text(
    world: World, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    last_resort_logging(monkeypatch)
    world.collect()
    capfd.readouterr()

    # E.g. a hung Up next of the last Request, failing as the script exits.
    logging.getLogger("youtube_mcp.server").warning("Up next of “%s” failed", SECRET_TITLE)

    assert SECRET_TITLE not in capfd.readouterr().err


MARATHON, RACE = "trail marathon", "ultra race"
EVERY_INPUT = (
    f"{REQUEST} | search={MARATHON}; search={RACE}; familiarity=adjacent; max_age_days=30;"
    " popular; max_minutes=15"
)


def dated(v: VideoDetails, days_old: int, views: int = 1000) -> VideoDetails:
    published = FakeClock()() - timedelta(days=days_old)
    return v.model_copy(update={"published_at": published, "view_count": views})


def with_inputs(world: World) -> None:
    """Search results for MARATHON (`mara…`) and RACE (`race…`), with publish dates: the
    top marathon is too long for 15 minutes, the second race too old for 30 days."""
    marathon = [
        dated(video(f"mara{n:07d}", f"Trail marathon {n}", f"Racer {n}"), 3) for n in range(12)
    ]
    race = [dated(video(f"race{n:07d}", f"Ultra race {n}", f"Pacer {n}"), 5) for n in range(12)]
    marathon[0] = marathon[0].model_copy(update={"duration_seconds": 3600})
    race[1] = dated(race[1], 90)
    world.data_api.videos.update({v.id: v for v in [*marathon, *race]})
    world.data_api.results[MARATHON] = [v.id for v in marathon]
    world.data_api.results[RACE] = [v.id for v in race]


def test_every_input_of_a_request_reaches_gathering_and_the_set(world: World):
    with_inputs(world)
    world.requests.write_text(f"{EVERY_INPUT}\n-\n", encoding="utf-8")

    world.collect()

    # The searches replace the Request's words, limited to the maximum age.
    assert [q for q, _ in world.data_api.searches] == [MARATHON, RACE]
    assert set(world.data_api.published_after) == {FakeClock()() - timedelta(days=30)}
    asked, without = load_set(world.out).requests
    assert asked.text == REQUEST
    assert [s.text for s in asked.searches] == [MARATHON, RACE]
    vector = asked.searches[0].vector
    assert vector is not None and np.array_equal(vector, FakeEmbedder().embed([MARATHON])[0])
    assert asked.searches[1].vector is not None
    assert asked.familiarity == ADJACENT and asked.popular
    assert asked.max_age_days == 30 and asked.max_minutes == 15
    request = asked.request
    assert request is not None and request.familiarity == ADJACENT and request.popular
    assert request.max_age_days == 30
    assert [t for _, t, _ in request.targets] == [MARATHON, RACE]
    # The baseline: both searches' results in turns, within the same limits; home feed
    # videos have no publish date, so the maximum age leaves them out of both.
    assert asked.baseline[:5] == [
        "mara0000001",
        "race0000000",
        "mara0000002",
        "race0000002",
        "mara0000003",
    ]
    assert asked.baseline_source == "YouTube searches"
    ids = {c.video.id for c in asked.candidates}
    assert not ids & {"mara0000000", "race0000001"}
    assert not any(i.startswith("home") for i in ids)
    assert without.request is None and without.baseline_source == HOME_FEED


def test_collect_rate_and_replay_run_end_to_end_with_every_input(
    world: World, capsys: pytest.CaptureFixture[str]
):
    with_inputs(world)
    world.requests.write_text(
        f"{EVERY_INPUT}\n-\n- | search={RACE}; familiarity=new\n", encoding="utf-8"
    )
    world.collect()
    capsys.readouterr()
    found = load_set(world.out)
    third = found.requests[2]
    assert third.text is None and [s.text for s in third.searches] == [RACE]
    assert third.baseline_source == YOUTUBE_SEARCH
    assert third.request is not None and third.request.familiarity == "new"

    # Rate: the race videos are the Finds.
    by_item = {
        (r.id, c.video.id): Rating(c.video.id.startswith("race"), False, FakeClock()())
        for r in found.requests
        for c in r.candidates
    }
    save_ratings(world.out, Ratings(3, by_item, found.store_file))
    verdict = replay(["--set", str(world.out)])

    out = capsys.readouterr().out
    assert verdict in ("PASS", "FAIL", "UNDECIDED")
    assert "YouTube searches" in out
    assert "not tuned" in out and "near_duplicate_similarity" in out
    for secret in (REQUEST, MARATHON, RACE, SECRET_TITLE):
        assert secret not in out, secret


BAD_LINES = {
    "unknown input": f"{REQUEST} | colour=blue",
    "familiarity": f"{REQUEST} | familiarity=odd",
    "max_age_days": f"{REQUEST} | max_age_days=0",
    "max_minutes": f"{REQUEST} | max_minutes=ten",
    "max_age_days must be a whole number from 1 to 36500": f"{REQUEST} | max_age_days=1000000",
    "max_minutes must": f"{REQUEST} | max_minutes=²",
    "at most 3 searches": f"{REQUEST} | search=a; search=b; search=c; search=d",
    "empty search": f"{REQUEST} | search=",
    "popular": f"{REQUEST} | popular=maybe",
    "given twice": f"{REQUEST} | familiarity=new; familiarity=usual",
    "over 200 characters": f"{REQUEST} {'x' * 200}",
    "over 100 characters": f"{REQUEST} | search={'y' * 101}",
    "the same as line 2": f"{REQUEST} | popular\n{REQUEST} | popular",
    "the same as line 2 (normalised)": f"{REQUEST}\n{REQUEST} | familiarity=usual",
}


@pytest.mark.parametrize("problem", BAD_LINES)
def test_a_bad_requests_file_is_refused_before_any_quota_is_spent(world: World, problem: str):
    world.requests.write_text(f"-\n{BAD_LINES[problem]}\n", encoding="utf-8")
    line = 3 if problem.startswith("the same") else 2

    with pytest.raises(SystemExit) as failed:
        world.collect()

    message = str(failed.value)
    assert problem.split(" (")[0] in message and f"line {line}" in message
    for secret in (REQUEST, "blue", "odd", "ten", "maybe", "xxx", "yyy", "²", "1000000"):
        assert secret not in message, secret
    assert world.data_api.searches == [] and world.data_api.calls == []
    assert not world.out.exists()


def test_the_quota_a_collection_will_use_is_printed_first(
    world: World, capsys: pytest.CaptureFixture[str]
):
    with_inputs(world)
    world.requests.write_text(
        f"{REQUEST}\n-\n- | search={MARATHON}; search={RACE}\n", encoding="utf-8"
    )

    world.collect()

    first = capsys.readouterr().err.splitlines()[0]
    assert "3 YouTube searches" in first and "300 Data API quota units" in first
    assert [q for q, _ in world.data_api.searches] == [REQUEST, MARATHON, RACE]
