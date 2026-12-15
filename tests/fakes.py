"""Fakes for the external adapters, used by tests through the MCP interface."""

from collections.abc import Generator, Iterable, Iterator
from datetime import UTC, date, datetime, timedelta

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

    def search(self, query: str, max_results: int) -> list[str]:
        self.searches.append((query, max_results))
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
)


def up_next(id: str, *, short: bool = False) -> UpNextEntry:
    return UpNextEntry(id=id, short=short)
