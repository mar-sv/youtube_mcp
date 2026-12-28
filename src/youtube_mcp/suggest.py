"""Suggestions: Candidates ranked by fit to the Request and by taste, then picked for
variety (ADR 0005).

Pure: no I/O, no clock. The server gathers Candidates and builds the Taste; the replay
scripts run the same `rank` on stored Candidates, varying `SuggestSettings`.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, tzinfo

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
"""The source name of the YouTube search for the Request."""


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
class Request:
    """What the user asked for. `vector` is None when it couldn't be embedded; the
    Candidates' places in the `YOUTUBE_SEARCH` source come with the Candidates."""

    text: str
    vector: NDArray[np.float32] | None = None


def rank(
    candidates: Sequence[Candidate],
    taste: Taste,
    settings: SuggestSettings,
    request: Request | None = None,
    feedback: Sequence[Feedback] = (),
) -> list[Ranked]:
    """Up to `settings.count` Candidates, best first, picked for variety.

    With a Request, Candidates that fit it come first; the rest only fill the list, and
    there is no Theme limit. Within each, by taste when the Taste has videos and every
    Candidate a vector; otherwise in source order (best place in any source, then the
    order Candidates are given in). When ranked by taste, `feedback` moves similar
    Candidates up or down; negative subject Feedback the Request asks for is ignored.
    """
    by_taste = bool(taste.videos) and all(c.vector is not None for c in candidates)
    scored = (
        _scored(candidates, taste, settings, feedback, request) if by_taste and candidates else None
    )
    fit = _fits(candidates, request, settings)
    fits = fit or [True] * len(candidates)
    if scored is None:
        order = sorted(
            range(len(candidates)), key=lambda i: (not fits[i], _best_place(candidates[i]), i)
        )
        themes: list[int | None] = [None] * len(candidates)
    else:
        order = sorted(range(len(candidates)), key=lambda i: (not fits[i], -scored.scores[i], i))
        themes = scored.themes if request is None else [None] * len(candidates)
    new = [c.video.channel not in taste.known_channels for c in candidates]
    # The slots for never-watched channels go only to Candidates that fit the Request.
    slotted = [n and f for n, f in zip(new, fits, strict=True)]
    picked = _pick(candidates, order, themes, slotted, settings)
    return [
        Ranked(
            candidates[i],
            None if scored is None else float(scored.scores[i]),
            _reason(
                candidates[i],
                i,
                scored,
                None if fit is None else fit[i],
                new[i],
                over,
                settings,
            ),
        )
        for i, over in picked
    ]


def _vectors_known(candidates: Sequence[Candidate], request: Request) -> bool:
    return request.vector is not None and all(c.vector is not None for c in candidates)


def fit_known(candidates: Sequence[Candidate], request: Request | None) -> bool:
    """Whether `rank` can tell which Candidates fit the Request: there is one, and either
    it and every Candidate have vectors or some Candidate is from YouTube's search."""
    return request is not None and (
        _vectors_known(candidates, request) or any(YOUTUBE_SEARCH in c.places for c in candidates)
    )


def _fits(
    candidates: Sequence[Candidate], request: Request | None, settings: SuggestSettings
) -> list[bool] | None:
    """Whether each Candidate fits the Request; None without one, or when fit is unknown
    (see `fit_known`). Without vectors, those YouTube's search listed fit."""
    if request is None or not fit_known(candidates, request):
        return None
    if not _vectors_known(candidates, request):
        return [YOUTUBE_SEARCH in c.places for c in candidates]
    wanted = _unit(request.vector).astype(np.float64)
    fits = []
    for c in candidates:
        similarity = float(_unit(c.vector).astype(np.float64) @ wanted)
        place = c.places.get(YOUTUBE_SEARCH)
        # search_fit == request_fit by default: the top search result always fits. Tunable.
        bonus = (
            0.0
            if place is None
            else settings.search_fit * max(0.0, 1 - place / settings.search_fit_places)
        )
        fits.append(similarity + bonus >= settings.request_fit)
    return fits


@dataclass(frozen=True)
class _Scores:
    scores: NDArray[np.float64]
    themes: list[int | None]
    nearest: list[TasteVideo]
    similarity: list[float]
    favourite: list[bool]
    feedback: list[list[str]]
    """What Feedback did to each Candidate, for its reason."""


def _scored(
    candidates: Sequence[Candidate],
    taste: Taste,
    settings: SuggestSettings,
    feedback: Sequence[Feedback],
    request: Request | None,
) -> _Scores:
    matrix = np.stack([_unit(c.vector) for c in candidates])
    shaping = np.stack([v.vector for v in taste.videos])
    weights = np.array([v.weight for v in taste.videos])
    similarity = matrix.astype(np.float64) @ shaping.T.astype(np.float64)
    weighted = similarity * weights
    k = min(settings.neighbours, weighted.shape[1])
    top = -np.sort(-weighted, axis=1)[:, :k]
    nearest = weighted.argmax(axis=1)
    favourite = [c.video.channel in taste.favourite_channels for c in candidates]
    scores = (
        top.mean(axis=1)
        + settings.favourite_channel_boost * np.array(favourite, dtype=np.float64)
        + settings.source_boost * np.array([len(c.places) - 1 for c in candidates])
    )
    adjust, said = _feedback_effects(candidates, matrix, feedback, request, settings)
    themes: list[int | None] = [None] * len(candidates)
    if taste.themes:
        fit = matrix @ np.stack(taste.themes).T
        for i, row in enumerate(fit):
            best = int(row.argmax())
            if row[best] >= settings.theme_similarity:
                themes[i] = best
    return _Scores(
        scores=scores + adjust,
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
    wanted = (
        None
        if request is None or request.vector is None
        else _unit(request.vector).astype(np.float64)
    )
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
            and wanted is not None
            and float(vector @ wanted) >= settings.feedback_request_similarity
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


def _pick(
    candidates: Sequence[Candidate],
    order: list[int],
    themes: list[int | None],
    new: list[bool],
    settings: SuggestSettings,
) -> list[tuple[int, str | None]]:
    """(index, limit it went over or None) of the picked Candidates, in `order`.

    Up to `new_channel_slots` of the best never-watched-channel Candidates first, then the
    best of the rest within the limits; the Theme limit, then the channel limit, are lifted
    only when `count` can't be filled otherwise."""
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

    new_taken = 0
    for i in order:
        if new_taken >= min(settings.new_channel_slots, settings.count):
            break
        if new[i] and over(i, True, True) is None:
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
    settings: SuggestSettings,
) -> str:
    parts = []
    if fits is not None:
        parts.append("Fits your Request" if fits else "Doesn't fit your Request; fills the list")
    if scored is None:
        parts.append("YouTube's order (not ranked by taste)")
    else:
        nearest = scored.nearest[i]
        verb = "liked" if nearest.liked else "watched"
        if scored.similarity[i] >= settings.close_similarity:
            parts.append(f"Close to “{nearest.title}”, which you {verb}")
        else:
            parts.append(f"Only loosely like what you watch (nearest: “{nearest.title}”)")
        if scored.favourite[i]:
            parts.append(f"{candidate.video.channel} is one of your top channels")
        parts.extend(scored.feedback[i])
    if new:
        parts.append("a channel you have never watched")
    sources = ", ".join(f"{name} #{place + 1}" for name, place in candidate.places.items())
    parts.append(f"listed in {sources}")
    if went_over:
        parts.append(f"added past the per-{went_over} limit to fill the list")
    return "; ".join(parts)


def _best_place(candidate: Candidate) -> int:
    return min(candidate.places.values())


def _unit(vector: NDArray[np.float32] | None) -> NDArray[np.float32]:
    assert vector is not None
    v = np.asarray(vector, np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v
