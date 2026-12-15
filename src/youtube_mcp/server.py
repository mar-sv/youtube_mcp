"""Server factory: builds the FastMCP server from its dependencies."""

import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from youtube_mcp.data_api import DataApi, DataApiError, VideoDetails
from youtube_mcp.session import HistoryEntry, SessionExpired, SessionUnavailable, YouTubeSession
from youtube_mcp.store import Store
from youtube_mcp.video_ids import parse_video_id

Clock = Callable[[], datetime]

log = logging.getLogger(__name__)

STALE_AFTER = timedelta(hours=1)
"""Taste-signal tools refresh first when the last refresh is older than this."""
RETRY_AFTER = timedelta(minutes=5)
"""After a failed automatic refresh, Taste-signal tools wait this long before retrying."""
STOP_AFTER_STORED = 20
"""A refresh stops after this many consecutive already-stored entries (about one feed page).

Spec story 20 says "stop at the first video already stored", but a rewatch puts a stored
video on top of the feed, above videos watched since the last refresh; stopping there would
lose those for good. A run of stored entries is a safe sign that the rest is already stored.
"""
WATCH_HISTORY_SOURCE = "watch_history"


class Video(BaseModel):
    id: str
    title: str
    channel: str
    tags: list[str]
    description: str
    duration_seconds: int | None
    url: str

    @classmethod
    def of(cls, d: VideoDetails) -> "Video":
        return cls(**d.model_dump(), url=d.url)


class HistoryItem(BaseModel):
    id: str
    title: str
    channel: str
    url: str
    watched_at: datetime = Field(
        description=(
            "Approximate time of the latest watch: when a refresh found it newly watched or "
            "rewatched. Entries from the first import carry the import time."
        )
    )


class HistorySearch(BaseModel):
    items: list[HistoryItem]
    hint: str | None = Field(None, description="Set when more matches exist than were returned.")
    notice: str | None = Field(
        None, description="Set when the Watch history could not be refreshed; data may be stale."
    )


class RefreshResult(BaseModel):
    watch_history_added: int
    watch_history_total: int


def create_server(
    *, store: Store, session: YouTubeSession, data_api: DataApi, clock: Clock
) -> FastMCP:
    mcp = FastMCP("youtube-mcp", mask_error_details=True)
    refresh_lock = threading.Lock()  # one refresh at a time; FastMCP runs tools in threads

    failure: tuple[datetime, str] | None = None  # last failed automatic refresh: when, notice

    def refresh_history() -> int:
        """Import Watch history entries watched since the last refresh; return how many are new.

        The first refresh reads the whole feed; later ones stop after STOP_AFTER_STORED
        consecutive stored entries. Rewatched videos move to the top. Raises
        SessionUnavailable.
        """
        nonlocal failure
        feed: list[tuple[HistoryEntry, int | None]] = []  # entry, stored seq
        ids: set[str] = set()
        stored_run = 0
        read_any = False
        for entry in session.watch_history():
            read_any = True
            if entry.music_play or entry.id in ids:
                continue
            ids.add(entry.id)
            seq = store.watched_seq(entry.id)
            feed.append((entry, seq))
            stored_run = stored_run + 1 if seq is not None else 0
            if stored_run >= STOP_AFTER_STORED:
                break
        if not read_any and store.count_watched():
            # The feed is never empty once something was watched: the session is logged out.
            raise SessionExpired()
        now = clock()
        added = store.record_watched(_watched_since_last_refresh(feed), watched_at=now)
        store.set_last_refresh(WATCH_HISTORY_SOURCE, now)
        failure = None
        return added

    def refresh_if_stale() -> str | None:
        """Refresh Taste signals if the last refresh is over an hour old.

        Returns a notice for the user when refreshing fails; stored data still serves.
        """
        nonlocal failure
        with refresh_lock:
            now = clock()
            last = store.last_refresh(WATCH_HISTORY_SOURCE)
            if last is not None and now - last <= STALE_AFTER:
                return None
            if failure is not None and now - failure[0] <= RETRY_AFTER:
                return failure[1]
            try:
                refresh_history()
            except SessionUnavailable as e:
                log.warning("Watch history refresh skipped: %s", e)
                failure = (now, f"Showing stored data; refresh failed. {e}")
                return failure[1]
            except Exception:
                log.exception("Watch history refresh failed")
                failure = (
                    now,
                    "Showing stored data; refreshing the Watch history failed unexpectedly.",
                )
                return failure[1]
        return None

    def get_details(ids: list[str]) -> dict[str, VideoDetails]:
        """Details for `ids`, from the cache where possible, else in one Data API batch."""
        found = store.cached_videos(ids)
        missing = [i for i in ids if i not in found]
        if missing:
            try:
                fetched = data_api.get_videos(missing)
            except DataApiError as e:
                raise ToolError(str(e)) from e
            store.cache_videos(fetched, fetched_at=clock())
            found.update((v.id, v) for v in fetched)
        return found

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Get video details",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def get_video(
        id_or_url: Annotated[
            str,
            Field(
                description="An 11-character video ID, or a YouTube watch, youtu.be or shorts URL.",
                max_length=500,
            ),
        ],
    ) -> Video:
        """Get a YouTube video's title, channel, tags, description, duration and URL.

        Use it to judge what a video is about, e.g. before suggesting similar ones.
        """
        video_id = parse_video_id(id_or_url)
        if video_id is None:
            raise ToolError(
                f"{id_or_url!r} is not a YouTube video ID or URL. "
                "Pass an 11-character ID or a watch, youtu.be or shorts URL."
            )
        details = get_details([video_id]).get(video_id)
        if details is None:
            raise ToolError(f"No video found with ID {video_id!r}.")
        return Video.of(details)

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Refresh Taste signals",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def refresh() -> RefreshResult:
        """Fetch new Watch history entries from the user's YouTube session now.

        Other tools already refresh by themselves when stored data is over an hour old;
        call this only to pick up something watched in the last hour.
        """
        with refresh_lock:
            try:
                added = refresh_history()
            except SessionUnavailable as e:
                raise ToolError(str(e)) from e
        return RefreshResult(watch_history_added=added, watch_history_total=store.count_watched())

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Search Watch history",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def search_history(
        query: Annotated[
            str,
            Field(
                description="Keywords matched against titles and channel names, e.g. 'rust async'.",
                min_length=1,
                max_length=200,
            ),
        ],
        limit: Annotated[int, Field(description="Most results to return.", ge=1, le=50)] = 10,
    ) -> HistorySearch:
        """Search the user's YouTube Watch history (Seen videos) by keyword.

        Every word must match a title or channel word (as a prefix); best matches first.
        Use it to find "that video about X I watched".
        """
        notice = refresh_if_stale()
        found = store.search_watched(query, limit + 1)
        items = [
            HistoryItem(
                id=w.id, title=w.title, channel=w.channel, url=w.url, watched_at=w.watched_at
            )
            for w in found[:limit]
        ]
        hint = (
            f"Showing the first {limit} matches; more exist. Raise limit or refine the query."
            if len(found) > limit
            else None
        )
        return HistorySearch(items=items, hint=hint, notice=notice)

    return mcp


def _watched_since_last_refresh(
    feed: list[tuple[HistoryEntry, int | None]],
) -> list[HistoryEntry]:
    """The top of the feed (newest first) that was watched since the last refresh.

    That is everything down to the lowest entry that is new, or stored but moved above an
    entry it used to be older than (a rewatch). Stored entries below it are untouched.
    """
    newest_below = -1
    for i in range(len(feed) - 1, -1, -1):
        seq = feed[i][1]
        if seq is None or seq < newest_below:
            return [e for e, _ in feed[: i + 1]]
        newest_below = max(newest_below, seq)
    return []
