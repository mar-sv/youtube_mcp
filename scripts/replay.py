"""Replay the ranking on the rated set against YouTube's own order (ADR 0005).

Usage: uv run python -m scripts.replay [--set FOLDER] [--show-text]

Counts Finds (would watch, didn't know) in the top 5 of each Request: the ranking's
(`suggest.rank`, the server's own code, on the set's Candidates and the Taste of the
frozen Store, with each Request's stored inputs) against the baseline's (YouTube's order
for the same searches and limits, the searches taking turns; the home feed without a
Request or searches). The Feedback in effect when the set was collected applies as in the
server: videos and channels it hides are left out before ranking, the rest moves similar
Candidates. For each Request, the ranking settings are tuned on the other Requests
only and tested on it. Passes with at least 5 more Finds than the baseline over all
held-out picks (30 for 6 Requests). Offline, no quota; same set, same result.

Limit: the set holds YouTube's top 5, the picks of the ranking when it was collected and a
random sample, so other settings are scored only within that pool. A Candidate in a top 5
without a Rating is listed, never counted as a Find or a miss: the verdict is PASS or FAIL
only if it holds whatever those Ratings turn out to be, else UNDECIDED. One rating session
is weak evidence: it can stop a bad ranking, not prove a good one; and settings tuned on
about 30 picks mostly fit noise. Settings only some Requests' inputs use are not tuned
(`INPUT_SETTINGS`).

Prints no Request or title unless --show-text is given.
"""

import argparse
import itertools
import sys
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from scripts.rating_set import (
    RATINGS_FILE,
    Ratings,
    RatingSet,
    SetRequest,
    frozen_store,
    load_ratings,
    load_set,
    outside_repo,
    rating_order,
)
from youtube_mcp.server import taste_from_store, theme_centroids
from youtube_mcp.store import Store, default_path
from youtube_mcp.suggest import Candidate, GivenFeedback, SuggestSettings, Taste, rank

TOP = 5
"""Picks per Request: the client shows about 5 of the 10 Suggestions."""
MARGIN = 5
"""Passing takes at least this many more Finds than the baseline over the held-out picks."""
PASS, FAIL, UNDECIDED = "PASS", "FAIL", "UNDECIDED"
SERVER = SuggestSettings()
"""The server's settings: the first in the grid, and the base every other varies."""

AXES: tuple[tuple[str, tuple[float, ...]], ...] = (
    ("favourite_channel_boost", (0.0, 0.1)),
    ("source_boost", (0.0, 0.06)),
    ("neighbours", (1, 20)),
    ("recency_half_life", (100, 1000)),
    ("request_fit", (0.3, 0.5)),
    ("search_fit", (0.2, 0.6)),
)
"""The tuning grid: each setting at the server's value, then these. Only settings that can
reorder a top 5 of the set's Candidates are varied. The count and variety limits stay as
the server has them, since the top 5 is the first 5 of what `rank` returns. The
`feedback_*` settings stay too: Feedback is what the rater said in everyday use, little
of it is in a set, and tuning its weights on Ratings would fit those few videos."""
TASTE_SETTINGS = ("watched_most_of", "recency_half_life", "recency_floor")
"""The settings `build_taste` reads; the others only reach `rank`."""
REQUEST_SETTINGS = ("request_fit", "search_fit", "search_fit_places")
"""Settings that only matter with something to fit: a Request's words or searches."""
INPUT_SETTINGS = (
    "near_duplicate_similarity",
    "related_similarity",
    "search_place_boost",
    "popular_boost",
    "popular_views",
    "searches_in_top",
)
"""Settings only some Requests' inputs use (familiarity, popular, several searches): not
tuned, since a held-out Request may be the only one using them."""


def grid(base: SuggestSettings = SERVER) -> list[SuggestSettings]:
    """Every combination of the AXES values, the base itself first; in a fixed order, which
    breaks ties between equally good settings: the earlier wins."""
    values = [
        list(dict.fromkeys([getattr(base, name), *alternatives])) for name, alternatives in AXES
    ]
    names = [name for name, _ in AXES]
    return [
        replace(base, **dict(zip(names, combo, strict=True)))
        for combo in itertools.product(*values)
    ]


@dataclass(frozen=True)
class Scored:
    """A top's picks, by their Ratings."""

    picks: list[str]
    """Video ids of the top picks, best first."""
    found: list[str]
    """Picks that are Finds."""
    unrated: list[str]
    """Picks without a Rating: neither Finds nor misses."""

    @property
    def finds(self) -> int:
        return len(self.found)


class Replay:
    """The ranking as the server runs it, on the set's Candidates and the frozen Store."""

    def __init__(self, store: Store, model: str, ratings: Ratings, collected_at: datetime):
        """Exits when the frozen Store holds no vectors of `model` to shape the Taste: the
        ranking would fall back to YouTube's order and look like a real result."""
        self.store = store
        self.model = model
        self.ratings = ratings
        self.themes: list[NDArray[np.float32]] = theme_centroids(store, model)
        self._tastes: dict[tuple[object, ...], Taste] = {}
        self._tops: dict[tuple[str, SuggestSettings], Scored] = {}
        self._kept: dict[str, list[Candidate]] = {}
        if not self._taste(SERVER).videos:
            raise SystemExit(
                f"The frozen Store holds no vectors of {model} for the videos that shape the "
                "taste, so the ranking would only follow YouTube's order."
            )
        self.given = GivenFeedback(store.feedback_in_effect(collected_at))
        self.feedback = self.given.for_ranking(model)
        """As the server passes it to `rank`. Feedback without a vector for `model` can't
        be embedded offline (`unembedded`): it moves nothing, as in the server when the
        Embedder is unavailable."""
        self.unembedded = len(self.given.unembedded(model))

    def candidates(self, request: SetRequest) -> list[Candidate]:
        """The Request's Candidates the server would rank: those Feedback hides left out.
        Collection already left them out, so none should be."""
        if request.id not in self._kept:
            self._kept[request.id] = self.given.hide(request.candidates)[0]
        return self._kept[request.id]

    def hidden(self, request: SetRequest) -> int:
        return len(request.candidates) - len(self.candidates(request))

    def ranking(self, request: SetRequest, settings: SuggestSettings) -> Scored:
        """The ranking's top picks for `request`, scored by its Ratings."""
        asked = request.request
        if asked is None or not asked.targets:  # settings that can't change it share a result
            settings = replace(settings, **{n: getattr(SERVER, n) for n in REQUEST_SETTINGS})
        key = (request.id, settings)
        if key not in self._tops:
            ranked = rank(
                self.candidates(request),
                self._taste(settings),
                settings,
                asked,
                self.feedback,
            )
            self._tops[key] = self.scored(request, [r.candidate.video.id for r in ranked[:TOP]])
        return self._tops[key]

    def baseline(self, request: SetRequest) -> Scored:
        return self.scored(request, request.baseline[:TOP])

    def scored(self, request: SetRequest, picks: list[str]) -> Scored:
        ratings = [self.ratings.by_item.get((request.id, p)) for p in picks]
        rated = list(zip(picks, ratings, strict=True))
        return Scored(
            picks,
            [p for p, r in rated if r is not None and r.would_watch and not r.knew],
            [p for p, r in rated if r is None],
        )

    def tune(
        self, requests: Sequence[SetRequest], candidates: Sequence[SuggestSettings]
    ) -> SuggestSettings:
        """The settings with the most Finds over `requests`; then fewer unrated picks; then
        the earliest in `candidates`. Reads the Ratings of `requests` only."""

        def merit(item: tuple[int, SuggestSettings]) -> tuple[int, int, int]:
            index, settings = item
            scores = [self.ranking(r, settings) for r in requests]
            return (sum(s.finds for s in scores), -sum(len(s.unrated) for s in scores), -index)

        return max(enumerate(candidates), key=merit)[1]

    def _taste(self, settings: SuggestSettings) -> Taste:
        key = tuple(getattr(settings, n) for n in TASTE_SETTINGS)
        if key not in self._tastes:
            self._tastes[key] = taste_from_store(self.store, self.model, settings, self.themes)
        return self._tastes[key]


@dataclass(frozen=True)
class HeldOut:
    request: SetRequest
    settings: SuggestSettings
    """Tuned on the other Requests."""
    ranking: Scored
    baseline: Scored


def main(argv: Sequence[str] | None = None) -> str:
    """Prints the replay; returns its verdict: PASS, FAIL or UNDECIDED."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--set", type=Path, default=default_path().parent / "rating_set")
    parser.add_argument(
        "--show-text", action="store_true", help="also print the Requests and picked titles"
    )
    args = parser.parse_args(argv)
    folder = outside_repo(args.set)
    rating_set = load_set(folder)
    try:
        ratings = load_ratings(folder)
    except (ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"Can't use {folder / RATINGS_FILE} ({e}).") from e
    if ratings is None:
        raise SystemExit(f"No Ratings in {folder}: rate the set first (scripts.rate).")
    requests = rating_set.requests
    if len(requests) < 2:
        raise SystemExit("Tuning on some Requests and testing on another takes at least 2.")

    try:
        store = frozen_store(folder)
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    try:
        replay = Replay(store, rating_set.model, ratings, rating_set.collected_at)
        settings = grid()
        held_out = []
        for r in requests:
            others = [o for o in requests if o.id != r.id]
            chosen = replay.tune(others, settings)
            held_out.append(HeldOut(r, chosen, replay.ranking(r, chosen), replay.baseline(r)))
        overall = replay.tune(requests, settings)
    finally:
        store.close()
    verdict = _verdict(held_out)
    _report(rating_set, ratings, replay, held_out, overall, len(settings), verdict, args.show_text)
    return verdict


def cli(argv: Sequence[str] | None = None) -> None:
    """The command: exit status 0 only on PASS."""
    sys.exit(0 if main(argv) == PASS else 1)


def _verdict(held_out: Sequence[HeldOut]) -> str:
    """PASS or FAIL only when unrated picks can't change it: at worst each unrated pick of
    the ranking is a miss and each of the baseline a Find, at best the other way round. A
    pick unrated in both tops counts the same on both sides, so it can't change it."""
    ranking = sum(h.ranking.finds for h in held_out)
    baseline = sum(h.baseline.finds for h in held_out)
    shared = [set(h.ranking.unrated) & set(h.baseline.unrated) for h in held_out]
    worst = (
        ranking
        - baseline
        - sum(len(set(h.baseline.unrated) - s) for h, s in zip(held_out, shared, strict=True))
    )
    best = (
        ranking
        - baseline
        + sum(len(set(h.ranking.unrated) - s) for h, s in zip(held_out, shared, strict=True))
    )
    if worst >= MARGIN:
        return PASS
    if best < MARGIN:
        return FAIL
    return UNDECIDED


def _report(
    rating_set: RatingSet,
    ratings: Ratings,
    replay: Replay,
    held_out: Sequence[HeldOut],
    overall: SuggestSettings,
    tried: int,
    verdict: str,
    show_text: bool,
) -> None:
    every = [(r.id, c.video.id) for r in rating_set.requests for c in r.candidates]
    rated = sum(item in ratings.by_item for item in every)
    n = len(held_out)
    out = [
        f"Replay of {n} Requests, collected {rating_set.collected_at:%Y-%m-%d}; "
        f"{rated} of {len(every)} Candidates rated. Finds in each top {TOP}: the ranking "
        f"with settings tuned on the other Requests ({tried} tried) against YouTube's order.",
        f"Limit: the set holds YouTube's top {TOP}, the ranking's picks when it was collected "
        "and a random sample, so other settings are scored only within that pool. Unrated "
        "Candidates in a top 5 are listed below, never counted as Finds or misses.",
        "One rating session is weak evidence: it can stop a bad ranking, not prove a good one.",
        f"Feedback in effect when the set was collected: {len(replay.given.given)}"
        + (
            f"; {replay.unembedded} without a vector for {rating_set.model}: not applied"
            if replay.unembedded
            else ""
        )
        + ". Its settings are the server's, not tuned.",
        "Settings only some Requests' inputs use (familiarity, popular, several searches) "
        "stay at the server's, not tuned, as a held-out Request may be the only one using "
        f"them: {', '.join(INPUT_SETTINGS)}.",
    ]
    hidden = sum(replay.hidden(r) for r in rating_set.requests)
    if hidden:
        out.append(
            f"Candidates hidden by Feedback: {hidden}, though collection should have left "
            "them out; the ranking can't pick them, the baseline still does."
        )
    if n != 6:
        out.append(f"Note: the test is meant for 6 Requests (30 picks); this set has {n}.")
    out.append("")
    out.append(
        "Request  Baseline source   Ranking  Baseline  Settings (tuned on the other Requests)"
    )
    for h in held_out:
        out.append(
            f"{h.request.id:<8} {h.request.baseline_source:<16} "
            f"{_finds(h.ranking):<8} {_finds(h.baseline):<9} {_settings(h.settings)}"
        )
        if show_text:
            out += _text(h)
    ranking = sum(h.ranking.finds for h in held_out)
    baseline = sum(h.baseline.finds for h in held_out)
    picks = sum(len(h.ranking.picks) for h in held_out)
    baseline_picks = sum(len(h.baseline.picks) for h in held_out)
    over = (
        f"over {picks} held-out picks each"
        if picks == baseline_picks
        else f"over {picks} and {baseline_picks} held-out picks"
    )
    out.append("")
    out.append(
        f"Total: ranking {ranking} Finds, baseline {baseline} Finds {over} "
        f"({ranking - baseline:+d}; passing takes +{MARGIN})."
    )
    order = {item: k for k, item in enumerate(rating_order(rating_set, ratings.seed), start=1)}
    unrated = [
        f"{h.request.id} {which} item {order[(h.request.id, v)]}"
        for h in held_out
        for which, s in (("ranking", h.ranking), ("baseline", h.baseline))
        for v in s.unrated
    ]
    if unrated:
        out.append(
            f"Unrated in a held-out top {TOP} ({len(unrated)}; items of the rating page): "
            + ", ".join(unrated)
        )
    out.append(f"Verdict: {verdict}")
    out.append(
        f"Settings chosen from all {n} Requests: {_settings(overall)} (not a recommendation: "
        f"{tried} combinations fitted to about {picks} picks mostly fit noise; change the "
        "server's only with a reason beyond this)"
    )
    print("\n".join(out))


def _finds(scored: Scored) -> str:
    return f"{scored.finds}" + (f" (+{len(scored.unrated)}?)" if scored.unrated else "")


def _settings(settings: SuggestSettings) -> str:
    changed = [
        f"{f.name}={getattr(settings, f.name):g}"
        for f in fields(settings)
        if getattr(settings, f.name) != getattr(SERVER, f.name)
    ]
    return ", ".join(changed) or "server's"


def _text(h: HeldOut) -> list[str]:
    videos = {c.video.id: c.video for c in h.request.candidates}
    r = h.request
    lines = [f"  Request: {r.text or '(none)'}"]
    inputs = [
        *(f"search “{s.text}”" for s in r.searches),
        *([f"familiarity {r.familiarity}"] if r.familiarity != "usual" else []),
        *([f"max_age_days {r.max_age_days}"] if r.max_age_days else []),
        *(["popular"] if r.popular else []),
        *([f"max_minutes {r.max_minutes}"] if r.max_minutes else []),
    ]
    if inputs:
        lines.append(f"  Inputs: {'; '.join(inputs)}")
    for which, scored in (("ranking", h.ranking), ("baseline", h.baseline)):
        for p in scored.picks:
            mark = "unrated" if p in scored.unrated else "Find" if p in scored.found else "-"
            lines.append(f"  {which:<8} {mark:<7} {videos[p].title} · {videos[p].channel}")
    return lines


if __name__ == "__main__":
    cli()
