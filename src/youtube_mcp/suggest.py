"""Suggestions: Candidates ranked by fit to the Request and by taste, then picked for
variety (ADR 0005).

Pure: no I/O, no clock. The server gathers Candidates and builds the Taste; the replay
scripts run the same `rank` on stored Candidates, varying `SuggestSettings`.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo
from math import log10
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from youtube_mcp.data_api import VideoDetails
from youtube_mcp.session import is_music_play
from youtube_mcp.shorts import is_short
from youtube_mcp.store import Liked, StoredFeedback, Watched
from youtube_mcp.themes import ATTACH_SIMILARITY

HOME_FEED = "home feed"
"""The source name of the home feed."""

YOUTUBE_SEARCH = "YouTube search"
"""The source name of the YouTube search for the Request's own words (no searches given)."""

MAX_SEARCHES = 3
"""A call runs at most this many YouTube searches (100 quota units each)."""

Familiarity = Literal["usual", "adjacent", "new"]
USUAL: Familiarity = "usual"
"""Ranked by taste: closest to what the user watched first."""
ADJACENT: Familiarity = "adjacent"
"""Related to the user's taste first: neither near-duplicates nor unrelated."""
NEW: Familiarity = "new"
"""Unlike what the user watched first, with no favourite-channel or closeness advantage."""


def search_source(query: str) -> str:
    """The source name of the YouTube search for one of the Request's searches."""
    return f"YouTube search for “{query}”"


def up_next_source(title: str) -> str:
    """The source name of the Up next of a watched video titled `title`."""
    return f"Up next of “{title}”"


@dataclass(frozen=True)
class SuggestSettings:
    """Every tunable number of suggest_videos, in one place for the replay script to vary."""

    count: int = 10
    """Suggestions returned."""
    per_channel: int = 2
    """At most this many Suggestions per channel, unless `count` can't be filled otherwise."""
    per_theme: int = 3
    """At most this many Suggestions per Theme, unless `count` can't be filled otherwise."""
    new_channel_slots: int = 2
    """Slots kept for channels never watched or liked, when such Candidates exist."""
    watched_most_of: int = 50
    """A Watch history entry with at least this Watch progress (%) shapes the taste, and
    seeds Up next. Liked videos always shape it."""
    neighbours: int = 5
    """A Candidate's similarity is the mean of its this many best weighted similarities to
    the videos shaping the taste."""
    recency_half_life: float = 250
    """A video this many entries below the newest (Watch history or Liked videos) weighs
    half as much above `recency_floor`."""
    recency_floor: float = 0.5
    """The weight of the oldest videos: old favourites still count, recent ones more."""
    favourite_channel_boost: float = 0.05
    """Added for a Candidate from a top channel of the taste profile."""
    source_boost: float = 0.03
    """Added for each source past the first that lists a Candidate."""
    theme_similarity: float = ATTACH_SIMILARITY
    """A Candidate belongs to the Theme whose centroid it is most similar to, at least this."""
    close_similarity: float = 0.5
    """A reason calls a Candidate close to its nearest video at this similarity or more."""
    rest_after_offers: int = 3
    """A video offered this many times unanswered rests: hidden from the Suggestions."""
    rest_days: float = 30
    """A resting video is hidden for this many days from its last offer; then its count of
    offers starts again."""
    request_fit: float = 0.4
    """A Candidate fits the Request when its fit reaches this: its similarity to the
    Request plus its search bonus. Candidates that fit come first, ordered by taste."""
    search_fit: float = 0.4
    """The search bonus of YouTube's top search result for the Request; it falls linearly
    to 0 at place `search_fit_places`. Short Requests match weakly by similarity alone."""
    search_fit_places: int = 20
    """Search results from this place (0 = top) on get no search bonus."""
    up_next_seeds: int = 3
    """Up next is read for this many of the latest videos watched most of."""
    time_limit_seconds: float = 30
    """The whole call answers within about this long; only the one-time first import of the
    Watch history is not covered. Whatever is late then is skipped (a refresh, a source,
    Candidates' details, ranking by taste) and named in the notice."""
    refresh_seconds: float = 10
    """The refresh of the Taste signals gets this long; then stored data serves."""
    finish_seconds: float = 5
    """Kept from the time limit for Candidates' details and embedding: sources unanswered
    by `time_limit_seconds - finish_seconds` are skipped."""
    poll_seconds: float = 0.1
    """How often the clock is checked against the time limit while waiting."""
    feedback_video_similarity: float = 0.75
    """A Candidate is very similar to a video given Feedback at this similarity or more."""
    feedback_subject_similarity: float = 0.5
    """A Candidate is about a subject given Feedback at this similarity or more."""
    feedback_request_similarity: float = 0.5
    """Negative Feedback on a subject is ignored when the Request is this similar to it:
    the Request asks for that subject."""
    feedback_positive_boost: float = 0.05
    """Added for a Candidate similar to a video or subject given positive Feedback, or from
    a channel given positive Feedback."""
    feedback_video_penalty: float = 0.05
    """Taken off a Candidate very similar to a video given negative Feedback."""
    feedback_subject_penalty: float = 0.15
    """Taken off a Candidate about a subject given negative Feedback (not blocked)."""
    searches_in_top: int = 5
    """With several searches, each one that has fitting Candidates has one among this many
    first Suggestions."""
    near_duplicate_similarity: float = 0.8
    """A Candidate this similar or more to a video shaping the taste is a near-duplicate of
    it (familiarity "adjacent" and "new")."""
    related_similarity: float = 0.4
    """A Candidate this similar or more to a video shaping the taste, but not a
    near-duplicate, is related to it; below, it is unrelated to what the user watched."""
    search_place_boost: float = 0.1
    """With familiarity "adjacent" or "new", added for YouTube's top search result; it falls
    linearly to 0 at place `search_fit_places`, so the oddest Candidate doesn't win."""
    popular_boost: float = 0.1
    """With "popular", added for a Candidate with `popular_views` views or more; less by
    the log of its views (1,000 views get 3/7 of it), nothing when unknown."""
    popular_views: int = 10_000_000
    """See `popular_boost`."""


@dataclass(frozen=True)
class Candidate:
    """A video being considered, with every source that listed it and its place (0 = top)
    in each, in source order. `vector` is None when it couldn't be embedded."""

    video: VideoDetails
    places: Mapping[str, int]
    vector: NDArray[np.float32] | None = None


VIDEO, CHANNEL, SUBJECT = "video", "channel", "subject"
"""The kinds of Feedback."""


@dataclass(frozen=True)
class Feedback:
    """Feedback in effect, as ranking uses it: what it is about (a video, a channel or a
    subject), its sign, a label for reasons (video title, channel name, subject) and, for a
    video or subject, its vector (None when it couldn't be embedded: then it has no effect
    on ranking). Hiding videos and channels given negative Feedback is the caller's job,
    before ranking (`GivenFeedback.hide`); ranking only moves similar Candidates."""

    kind: str
    positive: bool
    label: str
    vector: NDArray[np.float32] | None = None


HIDDEN_VIDEOS = "hidden by your Feedback"
HIDDEN_CHANNELS = "from channels hidden by your Feedback"
"""Why `GivenFeedback.hide` left Candidates out, as counted."""


class GivenFeedback:
    """The Feedback in effect (`Store.feedback_in_effect`), as suggestions use it: hard
    blocks of videos and channels given negative Feedback, to apply before ranking
    (`hide`), and the rest for `rank` (`for_ranking`). Videos given any Feedback are
    answered: their offers never count toward resting (`answered`)."""

    def __init__(
        self,
        given: Sequence[StoredFeedback],
        vectors: Mapping[int, tuple[NDArray[np.float32], str]] | None = None,
    ):
        """`vectors`: (vector, model) by Feedback seq, embedded since `given` was read;
        they take the place of the stored ones."""
        self.given = list(given)
        self.answered = frozenset(f.target for f in given if f.kind == VIDEO)
        self.hidden_videos = frozenset(
            f.target for f in given if f.kind == VIDEO and not f.positive
        )
        self._hidden_channels = frozenset(
            f.target.casefold() for f in given if f.kind == CHANNEL and not f.positive
        )
        self._vectors = {
            f.seq: (f.vector, f.model)
            for f in given
            if f.kind != CHANNEL and f.text is not None and f.vector is not None
        }
        self._vectors.update(vectors or {})

    def hides_channel(self, channel: str) -> bool:
        return channel.casefold() in self._hidden_channels

    def hide(self, candidates: Iterable[Candidate]) -> tuple[list[Candidate], Counter[str]]:
        """The Candidates without the hidden videos and channels, and how many were left
        out, by why (`HIDDEN_VIDEOS`, `HIDDEN_CHANNELS`). Call it before `rank`."""
        kept, left_out = [], Counter[str]()
        for c in candidates:
            if c.video.id in self.hidden_videos:
                left_out[HIDDEN_VIDEOS] += 1
            elif self.hides_channel(c.video.channel):
                left_out[HIDDEN_CHANNELS] += 1
            else:
                kept.append(c)
        return kept, left_out

    @property
    def steering(self) -> list[StoredFeedback]:
        """Feedback that moves similar Candidates: videos and subjects with a text."""
        return [f for f in self.given if f.kind != CHANNEL and f.text is not None]

    def unembedded(self, model: str) -> list[StoredFeedback]:
        """Steering Feedback with no vector for `model`, e.g. saved while the Embedder was
        unavailable: to embed (from its `text`) before ranking."""
        return [f for f in self.steering if self._vectors.get(f.seq, (None, None))[1] != model]

    def for_ranking(self, model: str) -> list[Feedback]:
        """Feedback for `rank`: positive channels, and videos and subjects with their vector
        for `model` (None without one)."""
        found = []
        for f in self.given:
            if f.kind == CHANNEL and not f.positive:
                continue  # hidden by `hide`
            vector, of = self._vectors.get(f.seq, (None, None))
            found.append(Feedback(f.kind, f.positive, f.label, vector if of == model else None))
        return found


@dataclass(frozen=True)
class TasteVideo:
    """A video that shapes the taste: watched most of, or liked."""

    id: str
    title: str
    liked: bool
    weight: float
    vector: NDArray[np.float32]


@dataclass(frozen=True)
class Taste:
    videos: Sequence[TasteVideo]
    favourite_channels: frozenset[str]
    """The taste profile's top channels."""
    known_channels: frozenset[str]
    """Every channel in the Watch history or Liked videos."""
    themes: Sequence[NDArray[np.float32]] = field(default=())
    """Each Theme's centroid."""


@dataclass(frozen=True)
class Ranked:
    candidate: Candidate
    score: float | None
    """None when ranked in source order (no vectors)."""
    reason: str


def watched_most_of(video: Watched, settings: SuggestSettings) -> bool:
    """Whether a Watch history entry was watched most of: a regular video (not a Short or
    Music play) with a Watch progress of at least `settings.watched_most_of`."""
    return (
        not video.short
        and not is_music_play(video.channel, video.url)
        and video.watched_percent is not None
        and video.watched_percent >= settings.watched_most_of
    )


def build_taste(
    watched: Sequence[Watched],
    liked: Sequence[Liked],
    vectors: Mapping[str, NDArray[np.float32]],
    favourite_channels: Iterable[str],
    themes: Sequence[NDArray[np.float32]],
    settings: SuggestSettings,
) -> Taste:
    """The Taste from the Watch history (newest first) and Liked videos (most recently
    liked first): videos watched most of and Liked videos with a vector, weighted by
    recency. Barely watched entries, Shorts and Music plays don't shape it."""
    shaping: dict[str, TasteVideo] = {}

    def add(video: Watched | Liked, rank: int, is_liked: bool) -> None:
        if video.id not in vectors:
            return
        decay = 0.5 ** (rank / settings.recency_half_life)
        weight = settings.recency_floor + (1 - settings.recency_floor) * decay
        if old := shaping.get(video.id):
            weight, is_liked = max(weight, old.weight), is_liked or old.liked
        shaping[video.id] = TasteVideo(
            video.id, video.title, is_liked, weight, _unit(vectors[video.id])
        )

    for rank, w in enumerate(watched):
        if watched_most_of(w, settings):
            add(w, rank, False)
    for rank, v in enumerate(liked):
        if not is_short(v.url, v.duration_seconds) and not is_music_play(v.channel, v.url):
            add(v, rank, True)
    return Taste(
        videos=list(shaping.values()),
        favourite_channels=frozenset(favourite_channels),
        known_channels=frozenset(v.channel for v in [*watched, *liked]),
        themes=[_unit(t) for t in themes],
    )


def resting(
    offers: Iterable[tuple[str, datetime]],
    now: datetime,
    settings: SuggestSettings,
    zone: tzinfo = UTC,
) -> set[str]:
    """The videos resting at `now`, from their unanswered offers (video id, when offered):
    the `rest_after_offers`th offer since the last rest ended hides a video for `rest_days`.
    Offers of a video on one day in `zone` count as one (the first).

    Not a dislike: it says nothing about similar videos or the channel. Seen videos are
    left out anyway; offers answered by Feedback are for the caller to leave out."""
    rest = timedelta(days=settings.rest_days)
    count: Counter[str] = Counter()
    until: dict[str, datetime] = {}
    last_day: dict[str, date] = {}
    for video_id, at in sorted(offers, key=lambda o: o[1]):
        if video_id in until:
            if at < until[video_id]:
                continue  # offered while resting (e.g. settings changed): not counted
            del until[video_id]
        day = at.astimezone(zone).date()
        if last_day.get(video_id) == day:
            continue  # offered again the same day: one offer
        last_day[video_id] = day
        count[video_id] += 1
        if count[video_id] >= settings.rest_after_offers:
            until[video_id] = at + rest
            count[video_id] = 0
    return {v for v, end in until.items() if now < end}


@dataclass(frozen=True)
class Search:
    """A short YouTube query Claude made from the Request. `vector` is None when it
    couldn't be embedded (or before gathering embeds it)."""

    text: str
    vector: NDArray[np.float32] | None = None


@dataclass(frozen=True)
class Request:
    """What one suggest_videos call asks for: the user's own words (`text`, None when they
    asked for nothing in particular) and the inputs Claude translated them into. Gathering
    takes it without vectors and gives it to `rank` with them; the Suggestion log keeps only
    `text`. `vector` is None when `text` couldn't be embedded, or isn't (searches given).
    The Candidates' places in the search sources come with the Candidates.

    A Request with only `text` and `vector` is ranked as before these inputs existed."""

    text: str | None
    vector: NDArray[np.float32] | None = None
    searches: tuple[Search, ...] = ()
    """They replace `text` for searching and for fit: each is one YouTube search, its
    results listed by `search_source(text)`."""
    familiarity: Familiarity = USUAL
    max_age_days: int | None = None
    """Only videos published at most this many days ago; unknown dates are left out.
    Applied by gathering."""
    popular: bool = False
    """Boost Candidates by their view count (`popular_boost`)."""

    @property
    def targets(self) -> list[tuple[str, str, NDArray[np.float32] | None]]:
        """What Candidates must fit, as (source listing its search results, text, vector):
        each search, else the Request's own words; empty when there is neither."""
        if self.searches:
            return [(search_source(s.text), s.text, s.vector) for s in self.searches]
        if self.text is not None:
            return [(YOUTUBE_SEARCH, self.text, self.vector)]
        return []


def rank(
    candidates: Sequence[Candidate],
    taste: Taste,
    settings: SuggestSettings,
    request: Request | None = None,
    feedback: Sequence[Feedback] = (),
) -> list[Ranked]:
    """Up to `settings.count` Candidates, best first, picked for variety.

    With something to fit (the Request's searches, else its words), Candidates that fit
    come first; the rest only fill the list, and there is no Theme limit. With several
    searches, each that some Candidate fits has one among the first `searches_in_top`.
    Within each, by taste when the Taste has videos and every Candidate a vector (the
    Request's familiarity deciding how); otherwise in source order (best place in any
    source, then the order Candidates are given in). When ranked by taste, `feedback` moves
    similar Candidates up or down; negative subject Feedback the Request asks for is
    ignored. With `popular`, the most viewed Candidates move up.
    """
    by_taste = bool(taste.videos) and all(c.vector is not None for c in candidates)
    fit = _fit(candidates, request, settings)
    scored = (
        _scored(candidates, taste, settings, feedback, request, fit)
        if by_taste and candidates
        else None
    )
    fits = fit.fits if fit else [True] * len(candidates)
    popular = request is not None and request.popular
    if scored is None:
        views = [_popularity(c, settings) if popular else 0.0 for c in candidates]
        order = sorted(
            range(len(candidates)),
            key=lambda i: (not fits[i], -views[i], _best_place(candidates[i]), i),
        )
        themes: list[int | None] = [None] * len(candidates)
    else:
        order = sorted(
            range(len(candidates)),
            key=lambda i: (not fits[i], scored.tiers[i], -scored.scores[i], i),
        )
        has_targets = request is not None and bool(request.targets)
        themes = [None] * len(candidates) if has_targets else scored.themes
    reserved = [] if fit is None else _reserved(candidates, order, fit.by_target, settings)
    new = [c.video.channel not in taste.known_channels for c in candidates]
    # The slots for never-watched channels go only to Candidates that fit the Request.
    slotted = [n and f for n, f in zip(new, fits, strict=True)]
    picked = _spread(
        _pick(candidates, order, themes, slotted, settings, reserved),
        reserved,
        settings.searches_in_top,
    )
    return [
        Ranked(
            candidates[i],
            None if scored is None else float(scored.scores[i]),
            _reason(
                candidates[i],
                i,
                scored,
                None if fit is None else fit.fits[i],
                new[i],
                over,
                popular,
                settings,
            ),
        )
        for i, over in picked
    ]


def _vectors_known(candidates: Sequence[Candidate], request: Request) -> bool:
    targets = request.targets
    return (
        bool(targets)
        and all(v is not None for _, _, v in targets)
        and all(c.vector is not None for c in candidates)
    )


def fit_known(candidates: Sequence[Candidate], request: Request | None) -> bool:
    """Whether `rank` can tell which Candidates fit the Request: it has something to fit
    (searches or words), and either that and every Candidate have vectors or some
    Candidate is from one of its YouTube searches."""
    if request is None or not request.targets:
        return False
    sources = [source for source, _, _ in request.targets]
    return _vectors_known(candidates, request) or any(
        s in c.places for c in candidates for s in sources
    )


@dataclass(frozen=True)
class _Fit:
    fits: list[bool]
    """Whether each Candidate fits the Request: fits one of its targets."""
    by_target: list[list[bool]]
    """Whether each Candidate fits each target (`Request.targets`)."""
    similarity: list[float]
    """Each Candidate's best similarity to a target; 0 without vectors."""


def _fit(
    candidates: Sequence[Candidate], request: Request | None, settings: SuggestSettings
) -> _Fit | None:
    """How the Candidates fit the Request; None without one, or when fit is unknown (see
    `fit_known`). Without vectors, those a search listed fit it. A Candidate fits a target
    when its similarity to it plus its search bonus in that target's search reaches
    `request_fit`."""
    if request is None or not fit_known(candidates, request):
        return None
    targets = request.targets
    if not _vectors_known(candidates, request):
        by_target = [[source in c.places for source, _, _ in targets] for c in candidates]
        return _Fit([any(b) for b in by_target], by_target, [0.0] * len(candidates))
    wanted = [(source, _unit(v).astype(np.float64)) for source, _, v in targets]
    by_target, similarity = [], []
    for c in candidates:
        vector = _unit(c.vector).astype(np.float64)
        sims = [float(vector @ w) for _, w in wanted]
        # search_fit == request_fit by default: the top search result always fits. Tunable.
        by_target.append(
            [
                sim + settings.search_fit * _place_share(c, source, settings)
                >= settings.request_fit
                for (source, _), sim in zip(wanted, sims, strict=True)
            ]
        )
        similarity.append(max(sims))
    return _Fit([any(b) for b in by_target], by_target, similarity)


def _place_share(candidate: Candidate, source: str, settings: SuggestSettings) -> float:
    """1 for the top result of `source`, falling linearly to 0 at `search_fit_places`; 0
    when `source` doesn't list the Candidate."""
    place = candidate.places.get(source)
    return 0.0 if place is None else max(0.0, 1 - place / settings.search_fit_places)


def _reserved(
    candidates: Sequence[Candidate],
    order: list[int],
    by_target: list[list[bool]],
    settings: SuggestSettings,
) -> list[int]:
    """With several targets (searches), one Candidate kept for each that some Candidate
    fits, so that each is represented: in target order, a target no kept Candidate fits
    yet keeps its first fitting Candidate (in `order`) whose channel has room among those
    kept; if none has, its first fitting Candidate, past the channel limit."""
    targets = len(by_target[0]) if by_target else 0
    if targets < 2:
        return []
    kept: list[int] = []
    channels: Counter[str] = Counter()
    for t in range(targets):
        if any(by_target[i][t] for i in kept):
            continue
        fitting = [i for i in order if by_target[i][t]]
        if not fitting:
            continue
        room = [i for i in fitting if channels[candidates[i].video.channel] < settings.per_channel]
        chosen = (room or fitting)[0]
        kept.append(chosen)
        channels[candidates[chosen].video.channel] += 1
    return kept[: settings.count]


def _spread(
    picked: list[tuple[int, str | None]], reserved: list[int], top: int
) -> list[tuple[int, str | None]]:
    """`picked` with the `reserved` Candidates moved up among the first `top`, if they
    aren't there; the others keep their order."""
    if not reserved:
        return picked
    place = {i: n for n, (i, _) in enumerate(picked)}
    firsts = [p for p in picked if p[0] in reserved]
    others = [p for p in picked if p[0] not in reserved][: max(0, top - len(firsts))]
    head = sorted([*others, *firsts], key=lambda p: place[p[0]])
    return head + [p for p in picked if p not in head]


def _popularity(candidate: Candidate, settings: SuggestSettings) -> float:
    """The `popular_boost` share of a Candidate, by the log of its views."""
    views = candidate.video.view_count
    if not views:
        return 0.0
    return settings.popular_boost * min(1.0, log10(1 + views) / log10(1 + settings.popular_views))


NEAR_DUPLICATE, RELATED, UNRELATED = "near-duplicate", "related", "unrelated"
"""How close a Candidate is to the videos shaping the taste (familiarity)."""


@dataclass(frozen=True)
class _Scores:
    scores: NDArray[np.float64]
    tiers: list[int]
    """Sorted on before `scores`: how the familiarity ranks the Candidate's closeness."""
    familiarity: Familiarity
    closeness: list[str]
    """NEAR_DUPLICATE, RELATED or UNRELATED."""
    themes: list[int | None]
    nearest: list[TasteVideo]
    similarity: list[float]
    favourite: list[bool]
    feedback: list[list[str]]
    """What Feedback did to each Candidate, for its reason."""


_TIERS: dict[Familiarity, dict[str, int]] = {
    USUAL: {NEAR_DUPLICATE: 0, RELATED: 0, UNRELATED: 0},
    ADJACENT: {RELATED: 0, NEAR_DUPLICATE: 1, UNRELATED: 1},
    NEW: {UNRELATED: 0, RELATED: 1, NEAR_DUPLICATE: 2},
}


def _scored(
    candidates: Sequence[Candidate],
    taste: Taste,
    settings: SuggestSettings,
    feedback: Sequence[Feedback],
    request: Request | None,
    fit: _Fit | None,
) -> _Scores:
    matrix = np.stack([_unit(c.vector) for c in candidates])
    shaping = np.stack([v.vector for v in taste.videos])
    weights = np.array([v.weight for v in taste.videos])
    similarity = matrix.astype(np.float64) @ shaping.T.astype(np.float64)
    weighted = similarity * weights
    k = min(settings.neighbours, weighted.shape[1])
    top = -np.sort(-weighted, axis=1)[:, :k]
    nearest = weighted.argmax(axis=1)
    closest = similarity.max(axis=1)
    closeness = [
        NEAR_DUPLICATE
        if s >= settings.near_duplicate_similarity
        else RELATED
        if s >= settings.related_similarity
        else UNRELATED
        for s in closest
    ]
    favourite = [c.video.channel in taste.favourite_channels for c in candidates]
    familiarity = USUAL if request is None else request.familiarity
    sources = settings.source_boost * np.array([len(c.places) - 1 for c in candidates])
    taste_score = top.mean(axis=1) + settings.favourite_channel_boost * np.array(
        favourite, dtype=np.float64
    )
    if familiarity == USUAL:
        scores = taste_score + sources
    else:
        sources_searched = [s for s, _, _ in request.targets] if request is not None else []
        place = settings.search_place_boost * np.array(
            [
                max((_place_share(c, s, settings) for s in sources_searched), default=0.0)
                for c in candidates
            ]
        )
        if familiarity == ADJACENT:
            scores = taste_score + sources + place
        else:  # NEW: no closeness or favourite-channel advantage; fit to what was asked
            asked = np.array(fit.similarity if fit is not None else [0.0] * len(candidates))
            scores = asked + sources + place
    if request is not None and request.popular:
        scores = scores + np.array([_popularity(c, settings) for c in candidates])
    adjust, said = _feedback_effects(candidates, matrix, feedback, request, settings)
    themes: list[int | None] = [None] * len(candidates)
    if taste.themes:
        theme_fit = matrix @ np.stack(taste.themes).T
        for i, row in enumerate(theme_fit):
            best = int(row.argmax())
            if row[best] >= settings.theme_similarity:
                themes[i] = best
    return _Scores(
        scores=scores + adjust,
        tiers=[_TIERS[familiarity][c] for c in closeness],
        familiarity=familiarity,
        closeness=closeness,
        themes=themes,
        nearest=[taste.videos[int(n)] for n in nearest],
        similarity=[float(similarity[i, n]) for i, n in enumerate(nearest)],
        favourite=favourite,
        feedback=said,
    )


def _feedback_effects(
    candidates: Sequence[Candidate],
    matrix: NDArray[np.float32],
    feedback: Sequence[Feedback],
    request: Request | None,
    settings: SuggestSettings,
) -> tuple[NDArray[np.float64], list[list[str]]]:
    """What Feedback adds to each Candidate's score, and what to say about it.

    At most one boost and one penalty (the largest that applies) per Candidate, so that
    several Feedback on one subject don't pile up."""
    wanted = [
        _unit(v).astype(np.float64)
        for _, _, v in (request.targets if request is not None else [])
        if v is not None
    ]
    similarities = matrix.astype(np.float64)
    boost = np.zeros(len(candidates))
    penalty = np.zeros(len(candidates))
    up: list[str | None] = [None] * len(candidates)
    down: list[str | None] = [None] * len(candidates)
    for f in feedback:
        if f.kind == CHANNEL:
            if f.positive:
                for i, c in enumerate(candidates):
                    if c.video.channel.casefold() == f.label.casefold() and up[i] is None:
                        boost[i] = settings.feedback_positive_boost
                        up[i] = f"you said you like {f.label}"
            continue
        if f.vector is None:
            continue
        vector = _unit(f.vector).astype(np.float64)
        if (
            not f.positive
            and f.kind == SUBJECT
            and any(float(vector @ w) >= settings.feedback_request_similarity for w in wanted)
        ):
            continue  # the Request asks for this subject
        threshold = (
            settings.feedback_video_similarity
            if f.kind == VIDEO
            else settings.feedback_subject_similarity
        )
        what = f"“{f.label}”" if f.kind == VIDEO else f"the subject “{f.label}”"
        for i, similarity in enumerate(similarities @ vector):
            if similarity < threshold:
                continue
            if f.positive:
                if up[i] is None:
                    boost[i] = settings.feedback_positive_boost
                    up[i] = f"like {what}, which you said you liked"
            else:
                amount = (
                    settings.feedback_video_penalty
                    if f.kind == VIDEO
                    else settings.feedback_subject_penalty
                )
                if amount > penalty[i]:
                    penalty[i] = amount
                    down[i] = (
                        f"like {what}, which you didn't want"
                        if f.kind == VIDEO
                        else f"about {what}, which you wanted less of"
                    )
    said = [
        [*([f"ranked higher: {u}"] if u else []), *([f"ranked lower: {d}"] if d else [])]
        for u, d in zip(up, down, strict=True)
    ]
    return boost - penalty, said


_RESERVED = " (reserved)"
"""Marks the limit a reserved Candidate (`_reserved`) went over in `_pick`."""


def _pick(
    candidates: Sequence[Candidate],
    order: list[int],
    themes: list[int | None],
    new: list[bool],
    settings: SuggestSettings,
    reserved: Sequence[int] = (),
) -> list[tuple[int, str | None]]:
    """(index, limit it went over or None) of the picked Candidates, in `order`; a
    reserved Candidate's limit ends in `_RESERVED`.

    The `reserved` Candidates first (past the limits if need be), then up to
    `new_channel_slots` of the best never-watched-channel Candidates, then the best of the
    rest within the limits; the Theme limit, then the channel limit, are lifted only when
    `count` can't be filled otherwise."""
    picked: dict[int, str | None] = {}
    channels: Counter[str] = Counter()
    per_theme: Counter[int] = Counter()

    def over(i: int, channel_limit: bool, theme_limit: bool) -> str | None:
        theme = themes[i]
        if channel_limit and channels[candidates[i].video.channel] >= settings.per_channel:
            return "channel"
        if theme_limit and theme is not None and per_theme[theme] >= settings.per_theme:
            return "Theme"
        return None

    def take(i: int, went_over: str | None) -> None:
        picked[i] = went_over
        channels[candidates[i].video.channel] += 1
        if (theme := themes[i]) is not None:
            per_theme[theme] += 1

    for i in reserved:
        limit = over(i, True, True)
        take(i, None if limit is None else limit + _RESERVED)
    new_taken = 0
    for i in order:
        if new_taken >= min(settings.new_channel_slots, settings.count):
            break
        if new[i] and i not in picked and over(i, True, True) is None:
            take(i, None)
            new_taken += 1
    for channel_limit, theme_limit in ((True, True), (True, False), (False, False)):
        for i in order:
            if len(picked) >= settings.count:
                break
            if i not in picked and over(i, channel_limit, theme_limit) is None:
                take(i, over(i, True, True))
    return [(i, picked[i]) for i in order if i in picked]


def _reason(
    candidate: Candidate,
    i: int,
    scored: _Scores | None,
    fits: bool | None,
    new: bool,
    went_over: str | None,
    popular: bool,
    settings: SuggestSettings,
) -> str:
    parts = []
    if fits is not None:
        parts.append("Fits your Request" if fits else "Doesn't fit your Request; fills the list")
    if scored is None:
        by_views = "Sorted by view count, then " if popular else ""
        parts.append(f"{by_views}YouTube's order (not ranked by taste)")
    else:
        parts.append(_closeness(scored, i, settings))
        if scored.favourite[i] and scored.familiarity != NEW:
            parts.append(f"{candidate.video.channel} is one of your top channels")
        parts.extend(scored.feedback[i])
    if popular and candidate.video.view_count is not None:
        parts.append(f"{candidate.video.view_count:,} views")
    if new:
        parts.append("a channel you have never watched")
    sources = ", ".join(f"{name} #{place + 1}" for name, place in candidate.places.items())
    parts.append(f"listed in {sources}")
    if went_over and went_over.endswith(_RESERVED):
        limit = went_over.removesuffix(_RESERVED)
        parts.append(f"added past the per-{limit} limit so each search is represented")
    elif went_over:
        parts.append(f"added past the per-{went_over} limit to fill the list")
    return "; ".join(parts)


def _closeness(scored: _Scores, i: int, settings: SuggestSettings) -> str:
    """What the reason says about a Candidate's closeness to what the user watched, as
    the familiarity ranks it: "new" never praises closeness to a watched video."""
    nearest = scored.nearest[i]
    verb = "liked" if nearest.liked else "watched"
    closeness = scored.closeness[i]
    if scored.familiarity == NEW:
        return {
            UNRELATED: "Unlike what you usually watch",
            RELATED: "Somewhat like what you watch; ranked lower, as you asked for something new",
            NEAR_DUPLICATE: (
                "Much like what you already watch; ranked lower, as you asked for something new"
            ),
        }[closeness]
    if scored.familiarity == ADJACENT:
        return {
            RELATED: f"Related to “{nearest.title}”, which you {verb}, without repeating it",
            NEAR_DUPLICATE: (
                f"Much like “{nearest.title}”, which you {verb}; ranked lower, as you asked "
                "for something adjacent"
            ),
            UNRELATED: (
                "Unrelated to what you watch; ranked lower, as you asked for something adjacent"
            ),
        }[closeness]
    if scored.similarity[i] >= settings.close_similarity:
        return f"Close to “{nearest.title}”, which you {verb}"
    return f"Only loosely like what you watch (nearest: “{nearest.title}”)"


def _best_place(candidate: Candidate) -> int:
    return min(candidate.places.values())


def _unit(vector: NDArray[np.float32] | None) -> NDArray[np.float32]:
    assert vector is not None
    v = np.asarray(vector, np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v
