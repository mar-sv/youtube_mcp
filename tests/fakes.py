"""Fakes for the external adapters, used by tests through the MCP interface."""

import re
import zlib
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from datetime import UTC, date, datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from youtube_mcp.data_api import DataApiError, VideoDetails
from youtube_mcp.session import HistoryEntry, SessionExpired, UpNextEntry, UpNextUnavailable


class FakeDataApi:
    """In-memory Data API adapter that records every call."""

    def __init__(
        self,
        videos: Iterable[VideoDetails] = (),
        error: DataApiError | None = None,
        results: dict[str, list[str]] | None = None,
    ):
        self.videos = {v.id: v for v in videos}
        self.error = error
        self.results = results or {}
        """Search results: query -> video IDs, best first."""
        self.calls: list[list[str]] = []
        self.searches: list[tuple[str, int]] = []
        self.published_after: list[datetime | None] = []
        """Each search's `published_after`, in the order of `searches`."""

    def search(
        self, query: str, max_results: int, published_after: datetime | None = None
    ) -> list[str]:
        self.searches.append((query, max_results))
        self.published_after.append(published_after)
        if self.error:
            raise self.error
        return self.results.get(query, [])[:max_results]

    def get_videos(self, ids: list[str]) -> list[VideoDetails]:
        self.calls.append(list(ids))
        if self.error:
            raise self.error
        return [self.videos[i] for i in ids if i in self.videos]


class FakeSession:
    """In-memory YouTube session. `history` is the Watch history feed and `liked` the
    Liked videos feed, both newest first; `home` is the home feed, top first."""

    def __init__(self, history: Iterable[HistoryEntry] = (), liked: Iterable[HistoryEntry] = ()):
        self.history = list(history)
        self.liked = list(liked)
        self.home: list[HistoryEntry] = []
        self.expired = False
        self.history_fails_after: int | None = None
        """When set, reading the Watch history raises SessionExpired after this many entries."""
        self.up_next_lists: dict[str, list[UpNextEntry]] = {}
        """Up next per video ID; a video missing here has no readable Up next, as with the
        real adapter (UpNextUnavailable)."""
        self.up_next_error: Exception | None = None
        self.up_next_reads: list[str] = []
        self.history_reads = 0
        self.liked_reads = 0
        self.entries_read = 0

    def watch(self, *entries: HistoryEntry) -> None:
        """Put entries at the top of the feed, as watching them would."""
        self.history[:0] = entries

    def like(self, *entries: HistoryEntry) -> None:
        """Put entries at the top of the Liked videos feed, as liking them would."""
        self.liked[:0] = entries

    def watch_history(self) -> Iterator[HistoryEntry]:
        self.history_reads += 1
        if self.expired:
            raise SessionExpired()
        for n, entry in enumerate(self.history):
            if n == self.history_fails_after:
                raise SessionExpired()
            self.entries_read += 1
            yield entry

    def liked_videos(self) -> Iterator[HistoryEntry]:
        self.liked_reads += 1
        if self.expired:
            raise SessionExpired()
        yield from self.liked

    def up_next(self, video_id: str) -> list[UpNextEntry]:
        self.up_next_reads.append(video_id)
        if self.expired:
            raise SessionExpired()
        if self.up_next_error:
            raise self.up_next_error
        if video_id not in self.up_next_lists:
            raise UpNextUnavailable("The Up next response lists no videos.")
        return list(self.up_next_lists[video_id])

    def home_feed(self) -> Generator[HistoryEntry]:
        if self.expired:
            raise SessionExpired()
        yield from self.home


class FakeEmbedder:
    """Deterministic embedder. Texts sharing a subject word point the same way: running
    words, baking words, and each `subjectN` word have their own axis. Every text also gets
    a small push along an axis hashed from its whole text, so no two are identical; a text
    with no subject word points along that axis only, fitting no group."""

    SUBJECTS = {
        **dict.fromkeys(
            ("running", "marathon", "marathons", "ultra", "trail", "ultramaraton", "utmb"), 0
        ),
        **dict.fromkeys(("bread", "sourdough", "baking", "bagels"), 1),
        **dict.fromkeys(("rust", "cargo"), 2),
    }
    DIMENSIONS = 1024
    _SUBJECT_AXES = 64
    _SUBJECT_N = re.compile(r"subject(\d+)")

    def __init__(self, model: str = "fake-embedder"):
        self.model = model
        self.calls: list[list[str]] = []
        self.error: Exception | None = None

    @property
    def embedded(self) -> list[str]:
        """Every text embedded so far, in order."""
        return [t for call in self.calls for t in call]

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if self.error:
            raise self.error
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), self.DIMENSIONS), np.float32)
        for row, text in enumerate(texts):
            axes = set()
            for word in re.findall(r"\w+", text.casefold()):
                if word in self.SUBJECTS:
                    axes.add(self.SUBJECTS[word])
                elif m := self._SUBJECT_N.fullmatch(word):
                    axes.add(3 + int(m[1]))
            for axis in axes:
                vectors[row, axis] = 1.0
            own = self._SUBJECT_AXES + zlib.crc32(text.encode()) % (
                self.DIMENSIONS - self._SUBJECT_AXES
            )
            vectors[row, own] += 0.3 if axes else 1.0
        return vectors


def run_now(job: Callable[[], None]) -> None:
    """Runner that runs each job straight away, before returning."""
    job()


class HeldRunner:
    """Runner that holds jobs back until `run` is called."""

    def __init__(self) -> None:
        self.jobs: list[Callable[[], None]] = []

    def __call__(self, job: Callable[[], None]) -> None:
        self.jobs.append(job)

    def run(self) -> None:
        jobs, self.jobs = self.jobs, []
        for job in jobs:
            job()


class FakeClock:
    def __init__(self, now: datetime = datetime(2026, 1, 1, tzinfo=UTC)):
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta: float) -> None:
        self.now += timedelta(**delta)


def entry(
    id: str,
    title: str,
    channel: str = "Some Channel",
    *,
    music_play: bool = False,
    watch_day: date | None = None,
    short: bool = False,
    watched_percent: int | None = None,
) -> HistoryEntry:
    """A feed entry. A `short` one is linked as /shorts/ and lasts 30 seconds."""
    return HistoryEntry(
        id=id,
        title=title,
        channel=channel,
        url=f"https://www.youtube.com/{'shorts/' if short else 'watch?v='}{id}",
        duration_seconds=30 if short else 600,
        music_play=music_play,
        watch_day=watch_day,
        short=short,
        watched_percent=watched_percent,
    )


def video(
    id: str, title: str = "", channel: str = "Some Channel", duration: int | None = 600
) -> VideoDetails:
    return VideoDetails(
        id=id,
        title=title or f"Video {id}",
        channel=channel,
        tags=[],
        description="",
        duration_seconds=duration,
    )


RICK = VideoDetails(
    id="dQw4w9WgXcQ",
    title="Never Gonna Give You Up",
    channel="Rick Astley",
    tags=["rick astley", "80s"],
    description="The official video.",
    duration_seconds=213,
    topics=["Music", "Pop music"],
)


def up_next(id: str, *, short: bool = False) -> UpNextEntry:
    return UpNextEntry(id=id, short=short)
