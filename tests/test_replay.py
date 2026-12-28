"""The replay script, run through its entry point on a made-up rated set in a temporary
folder, written with the rating set's own writers (spec #26, ticket #35).

The made-up set: the frozen Store holds running videos watched on three channels (the
taste profile's top channels). Each of six Requests (the first without one) has twelve
running Candidates: six from those favourite channels, listed first by YouTube, and six
from channels never watched, listed below them. All are as close to the taste, so the
favourite channel boost alone decides which six the ranking puts on top: with it, the
favourite channels'; without it, the never-watched ones, which come first in the set.
The Ratings decide which six are Finds."""

import re
import shutil
from collections.abc import Collection, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scripts.rating_set import (
    Rating,
    Ratings,
    RatingSet,
    SetRequest,
    frozen_store,
    rating_order,
    save_ratings,
    write_set,
)
from scripts.replay import AXES, INPUT_SETTINGS, cli
from scripts.replay import main as replay
from tests.fakes import FakeClock, FakeEmbedder, entry, video
from youtube_mcp.store import Store, embedding_text
from youtube_mcp.suggest import CHANNEL, HOME_FEED, SUBJECT, VIDEO, YOUTUBE_SEARCH, Candidate

STORE = "store-0test000.db"
REQUESTS = [None, *(f"running zebra request {n}" for n in range(2, 7))]
"""r1 has no Request; the texts carry a word to look for in the output."""
FAVOURITE = "fav"
NEW = "new"
WHEN = datetime(2026, 1, 2, tzinfo=UTC)


def video_id(request: int, group: str, n: int) -> str:
    return f"{group}{request}x{n:06d}"[:11].ljust(11, "0")


class RatedSet:
    """A rated set in `folder`; `finds[request id]` says which group holds its Finds."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir()
        self.embedder = FakeEmbedder()
        watched = [
            entry(f"seen{n:07d}", f"Ultra running training {n}", f"Fav {n % 3}", watched_percent=90)
            for n in range(9)
        ]
        store = Store(folder / STORE)
        store.backfill_watched(watched, watched_at=FakeClock()())
        texts = [embedding_text(w.title, w.channel, None) for w in watched]
        store.store_embeddings(
            self.embedder.model, [w.id for w in watched], texts, self.embedder.embed(texts)
        )
        store.close()
        requests = [self._request(n, text) for n, text in enumerate(REQUESTS, start=1)]
        self.set = RatingSet(WHEN, self.embedder.model, requests, 1, STORE)
        write_set(folder, self.set)
        self.finds = {r.id: NEW for r in requests}

    def _request(self, n: int, text: str | None) -> SetRequest:
        source = HOME_FEED if text is None else YOUTUBE_SEARCH
        new = [
            self._candidate(
                video_id(n, NEW, k), f"Trail running zebra story {n}.{k}", f"Newcomer {k}"
            )
            for k in range(6)
        ]
        favourite = [
            self._candidate(
                video_id(n, FAVOURITE, k), f"Trail running zebra film {n}.{k}", f"Fav {k % 3}"
            )
            for k in range(6)
        ]
        youtube_order = [*favourite, *new]
        candidates = [
            Candidate(c.video, {source: youtube_order.index(c)}, c.vector)
            for c in [*new, *favourite]
        ]
        return SetRequest(
            f"r{n}",
            text,
            None if text is None else self.embedder.embed([text])[0],
            candidates,
            baseline=[c.video.id for c in youtube_order],
        )

    def _candidate(self, id: str, title: str, channel: str) -> Candidate:
        (vector,) = self.embedder.embed([embedding_text(title, channel, None)])
        return Candidate(video(id, title, channel), {}, vector)

    def rate(
        self, skip: Collection[tuple[str, str]] = (), knew: Mapping[str, int] | None = None
    ) -> None:
        """Rate every Candidate but `skip`: those of the Finds' group would be watched and
        are new, except the first `knew[request id]` of them, already known; the others
        wouldn't be watched."""
        by_item = {}
        for r in self.set.requests:
            for c in r.candidates:
                if (r.id, c.video.id) in skip:
                    continue
                find = c.video.id.startswith(self.finds[r.id])
                known = find and int(c.video.id[-6:]) < (knew or {}).get(r.id, 0)
                by_item[(r.id, c.video.id)] = Rating(find, known, WHEN)
        save_ratings(self.folder, Ratings(7, by_item, STORE))

    def like_new_channels(self, given_at: datetime) -> None:
        """Positive Feedback on each never-watched channel, in the frozen Store."""
        store = Store(self.folder / STORE)
        for k in range(6):
            name = f"Newcomer {k}"
            store.add_feedback(CHANNEL, name, True, name, None, None, None, given_at)
        store.close()

    def replay(self, *args: str) -> str:
        return replay(["--set", str(self.folder), *args])


@pytest.fixture
def rated(tmp_path: Path) -> RatedSet:
    return RatedSet(tmp_path / "set")


def run(rated: RatedSet, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[str, str]:
    """The verdict and everything printed."""
    verdict = rated.replay(*args)
    captured = capsys.readouterr()
    return verdict, captured.out + captured.err


def test_it_passes_with_5_more_finds_than_youtubes_order(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    rated.rate()  # Finds: the never-watched channels, which YouTube lists below the others

    verdict, out = run(rated, capsys)

    assert verdict == "PASS"
    assert "Verdict: PASS" in out
    # 5 Finds in each held-out top 5, none in YouTube's.
    for n in range(1, 7):
        assert f"r{n}" in out
    assert "Total: ranking 30 Finds, baseline 0 Finds over 30 held-out picks each (+30" in out
    for n in range(1, 7):
        assert row(out, f"r{n}")[2:] == ["5", "0", "favourite_channel_boost=0"]
    assert row(out, "r1")[1] == "home feed" and row(out, "r2")[1] == "YouTube search"
    assert "Settings chosen from all 6 Requests: favourite_channel_boost=0" in out


def row(out: str, request_id: str) -> list[str]:
    """A Request's row: id, baseline source, ranking's Finds, baseline's Finds, settings."""
    (line,) = [line for line in out.splitlines() if line.startswith(f"{request_id} ")]
    return re.split(r"\s{2,}", line.strip())


def test_it_fails_without_more_finds_than_youtubes_order(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    rated.finds = dict.fromkeys(rated.finds, FAVOURITE)  # what YouTube lists first
    rated.rate()

    verdict, out = run(rated, capsys)

    assert verdict == "FAIL" and "Verdict: FAIL" in out
    assert "Total: ranking 30 Finds, baseline 30 Finds over 30 held-out picks each (+0" in out
    assert "Settings chosen from all 6 Requests: server's" in out


def test_it_takes_at_least_5_more_finds_to_pass(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    # One Find in each of the ranking's top 5 for r1-r5, none for r6: +5.
    rated.rate(knew={"r1": 4, "r2": 4, "r3": 4, "r4": 4, "r5": 4, "r6": 5})
    assert run(rated, capsys)[0] == "PASS"

    # ... and none for r5 either: +4.
    rated.rate(knew={"r1": 4, "r2": 4, "r3": 4, "r4": 4, "r5": 5, "r6": 5})
    verdict, out = run(rated, capsys)
    assert verdict == "FAIL"
    assert "(+4; passing takes +5)" in out


def test_the_held_out_requests_ratings_never_change_the_settings_it_is_tested_with(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    rated.finds.update(r1=FAVOURITE, r5=FAVOURITE, r6=FAVOURITE)
    rated.rate()
    before = run(rated, capsys)[1]

    rated.finds["r1"] = NEW
    rated.rate()
    after = run(rated, capsys)[1]

    # r1 is tested with the settings tuned on r2-r6, whatever its own Ratings ...
    assert row(after, "r1")[4] == row(before, "r1")[4] == "favourite_channel_boost=0"
    assert row(after, "r1")[2:4] != row(before, "r1")[2:4]
    # ... while they do tune the settings r2 is tested with.
    assert row(before, "r2")[4] == "server's"
    assert row(after, "r2")[4] == "favourite_channel_boost=0"


def test_the_same_set_gives_the_same_result(
    rated: RatedSet, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    rated.finds.update(r1=FAVOURITE, r5=FAVOURITE, r6=FAVOURITE)
    rated.rate(skip={("r3", video_id(3, NEW, 2))})
    copy = tmp_path / "copy"
    shutil.copytree(rated.folder, copy)

    first = run(rated, capsys)
    second = run(rated, capsys)
    elsewhere = replay(["--set", str(copy)]), capsys.readouterr().out

    assert first == second == elsewhere


def test_unrated_candidates_in_a_top_5_are_reported_not_counted(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    unrated = ("r2", video_id(2, NEW, 0))  # in the ranking's top 5 of r2
    rated.rate(skip={unrated})

    verdict, out = run(rated, capsys)

    assert row(out, "r2")[2] == "4 (+1?)"
    assert "Total: ranking 29 Finds" in out
    item = rating_order(rated.set, 7).index(unrated) + 1
    assert (
        f"Unrated in a held-out top 5 (1; items of the rating page): r2 ranking item {item}" in out
    )
    assert "71 of 72 Candidates rated" in out
    assert verdict == "PASS"  # +29 whatever that Rating is


def test_a_verdict_that_unrated_candidates_could_change_is_undecided(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    # As for +4 above, but one of r5's top 5 unrated: +4, or +5 if it is a Find.
    rated.rate(
        skip={("r5", video_id(5, NEW, 0))},
        knew={"r1": 4, "r2": 4, "r3": 4, "r4": 4, "r5": 5, "r6": 5},
    )

    verdict, out = run(rated, capsys)

    assert verdict == "UNDECIDED" and "Verdict: UNDECIDED" in out
    assert row(out, "r5")[2] == "0 (+1?)"


def test_no_request_or_title_is_printed_unless_asked(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    rated.rate()

    out = run(rated, capsys)[1]
    shown = run(rated, capsys, "--show-text")[1]

    for secret in ("zebra", "Trail running", "Newcomer", "Fav "):
        assert secret not in out, secret
    assert "running zebra request 2" in shown
    assert "Trail running zebra story 2.0 · Newcomer 0" in shown


def test_the_ranking_uses_each_requests_stored_inputs(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    rated.rate()
    assert row(run(rated, capsys)[1], "r2")[2] == "5"

    # r2 asked for popular videos, and only the favourite channels' are much viewed.
    r2 = rated.set.requests[1]
    viewed = [
        replace(c, video=c.video.model_copy(update={"view_count": 10_000_000}))
        if c.video.id.startswith(FAVOURITE)
        else c
        for c in r2.candidates
    ]
    requests = list(rated.set.requests)
    requests[1] = replace(r2, candidates=viewed, popular=True)
    write_set(rated.folder, replace(rated.set, requests=requests))

    out = run(rated, capsys)[1]

    assert row(out, "r2")[2] == "0"
    assert row(out, "r3")[2] == "5"
    assert "popular_boost" in out and "not tuned" in out


def test_settings_only_some_inputs_use_are_never_tuned():
    assert not {name for name, _ in AXES} & set(INPUT_SETTINGS)


def test_ratings_of_another_set_are_refused(rated: RatedSet):
    rated.rate()
    write_set(rated.folder, replace(rated.set, store_file="store-0other00.db"))

    with pytest.raises(SystemExit, match="another set"):
        rated.replay()


def test_a_set_without_ratings_is_refused(rated: RatedSet):
    with pytest.raises(SystemExit, match="No Ratings"):
        rated.replay()


def test_a_set_whose_frozen_store_is_missing_is_refused(rated: RatedSet):
    rated.rate()
    (rated.folder / STORE).unlink()

    with pytest.raises(SystemExit, match="frozen Store"):
        rated.replay()
    assert not (rated.folder / STORE).exists()  # not created empty
    with pytest.raises(FileNotFoundError, match="frozen Store"):
        frozen_store(rated.folder)


def test_a_frozen_store_without_vectors_for_the_sets_model_is_refused(rated: RatedSet):
    rated.rate()
    write_set(rated.folder, replace(rated.set, model="another-model"))

    with pytest.raises(SystemExit, match="another-model"):
        rated.replay()


def test_the_exit_status_is_0_only_on_pass(rated: RatedSet):
    rated.rate()
    with pytest.raises(SystemExit) as passed:
        cli(["--set", str(rated.folder)])
    assert passed.value.code == 0

    rated.finds = dict.fromkeys(rated.finds, FAVOURITE)
    rated.rate()
    with pytest.raises(SystemExit) as failed:
        cli(["--set", str(rated.folder)])
    assert failed.value.code == 1


def test_it_says_how_little_one_rating_session_proves(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    rated.rate()

    out = run(rated, capsys)[1]

    assert "weak evidence" in out
    assert "can stop a bad ranking, not prove a good one" in out
    (line,) = [line for line in out.splitlines() if line.startswith("Settings chosen")]
    assert "not a recommendation" in line


def test_feedback_in_the_frozen_store_ranks_as_the_server_would(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    rated.finds = dict.fromkeys(rated.finds, FAVOURITE)
    rated.rate()
    # Feedback given after the set was collected doesn't count.
    rated.like_new_channels(datetime(2026, 1, 3, tzinfo=UTC))
    without = run(rated, capsys)[1]

    rated.like_new_channels(datetime(2026, 1, 1, tzinfo=UTC))
    with_feedback = run(rated, capsys)[1]

    # The server's settings tie the liked channels with the favourite ones, and the liked
    # come first in the set: only a bigger favourite channel boost brings back the Finds.
    assert row(without, "r2")[4] == "server's"
    assert row(with_feedback, "r2")[4] == "favourite_channel_boost=0.1"
    assert "Feedback in effect when the set was collected: 6" in with_feedback
    assert "Feedback in effect when the set was collected: 0" in without


def test_feedback_that_cant_be_applied_offline_is_reported(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    rated.rate()
    store = Store(rated.folder / STORE)
    given = datetime(2026, 1, 1, tzinfo=UTC)
    store.add_feedback(
        SUBJECT, "zebra baking", False, "zebra baking", "zebra baking", None, None, given
    )
    # In the ranking's top 5 of r2 without it.
    store.add_feedback(VIDEO, video_id(2, NEW, 0), False, "a title", None, None, None, given)
    store.close()

    out = run(rated, capsys)[1]
    shown = run(rated, capsys, "--show-text")[1]

    assert "1 without a vector for fake-embedder: not applied" in out
    assert "Candidates hidden by Feedback: 1" in out
    assert "zebra" not in out
    assert not any("story 2.0 " in p for p in picks(shown, "r2", "ranking"))
    assert len(picks(shown, "r2", "ranking")) == 5


def picks(shown: str, request_id: str, which: str) -> list[str]:
    """The titles in a Request's ranking or baseline top 5, from --show-text output."""
    lines = shown.splitlines()
    start = next(k for k, line in enumerate(lines) if line.startswith(f"{request_id} "))
    found = []
    for line in lines[start + 1 :]:
        if not line.startswith("  "):
            break
        if line.split()[0] == which:
            found.append(line.split(None, 2)[2])
    return found


def test_subject_feedback_with_a_stored_vector_changes_the_rankings_picks(
    rated: RatedSet, capsys: pytest.CaptureFixture[str]
):
    rated.rate()
    before = picks(run(rated, capsys, "--show-text")[1], "r2", "ranking")
    assert any("story 2.0 " in p for p in before)
    assert not any("story 2.5 " in p for p in before)
    # "Less of" a subject whose stored vector is close to that one Candidate only.
    (target,) = rated.embedder.embed(
        [embedding_text("Trail running zebra story 2.0", "Newcomer 0", None)]
    )
    vector = target.copy()
    vector[0] = 0.09  # the running axis: shared with every Candidate, so mostly left out
    store = Store(rated.folder / STORE)
    given = datetime(2026, 1, 1, tzinfo=UTC)
    store.add_feedback(
        SUBJECT, "a subject", False, "a subject", "a subject", vector, rated.embedder.model, given
    )
    store.close()

    out = run(rated, capsys, "--show-text")[1]

    after = picks(out, "r2", "ranking")
    assert not any("story 2.0 " in p for p in after)
    assert any("story 2.5 " in p for p in after)
    assert "not applied" not in out
