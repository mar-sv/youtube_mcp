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
from youtube_mcp.taste import TasteProfile, taste_profile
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
LIKED_SOURCE = "liked_videos"


class Video(BaseModel):
    id: str
    title: str
    channel: str
    tags: list[str]
    description: str
    duration_seconds: int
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
        description="When a refresh first saw the entry (the import time for the first import)."
    )


class HistorySearch(BaseModel):
    items: list[HistoryItem]
    hint: str | None = Field(None, description="Set when more matches exist than were returned.")
    notice: str | None = Field(
        None, description="Set when the Watch history could not be refreshed; data may be stale."
    )


class LikedItem(BaseModel):
    id: str
    title: str
    channel: str
    url: str


class LikedList(BaseModel):
    items: list[LikedItem]
    hint: str | None = Field(None, description="Set when more Liked videos exist than returned.")
    notice: str | None = Field(
        None, description="Set when the Liked videos could not be refreshed; data may be stale."
    )


class RefreshResult(BaseModel):
    watch_history_added: int
    watch_history_total: int
    liked_added: int
    liked_removed: int = Field(description="Videos no longer liked, removed from the store.")
    liked_total: int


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
        return added

    def refresh_liked() -> tuple[int, int]:
        """Replace the stored Liked videos with the whole Liked videos feed, so unliked
        videos disappear. Returns how many were added and removed. Raises
        SessionUnavailable.
        """
        liked: dict[str, HistoryEntry] = {}
        for entry in session.liked_videos():
            liked.setdefault(entry.id, entry)
        if not liked and store.count_liked():
            # Unliking everything is far less likely than a logged-out session; keep the data.
            raise SessionExpired()
        added_removed = store.replace_liked(list(liked.values()))
        store.set_last_refresh(LIKED_SOURCE, clock())
        return added_removed

    def refresh_signals() -> RefreshResult:
        """Refresh every Taste signal. Raises SessionUnavailable."""
        nonlocal failure
        history_added = refresh_history()
        liked_added, liked_removed = refresh_liked()
        failure = None
        return RefreshResult(
            watch_history_added=history_added,
            watch_history_total=store.count_watched(),
            liked_added=liked_added,
            liked_removed=liked_removed,
            liked_total=store.count_liked(),
        )

    def is_fresh(now: datetime) -> bool:
        lasts = [store.last_refresh(s) for s in (WATCH_HISTORY_SOURCE, LIKED_SOURCE)]
        return all(last is not None and now - last <= STALE_AFTER for last in lasts)

    def refresh_if_stale() -> str | None:
        """Refresh Taste signals if the last refresh is over an hour old.

        Returns a notice for the user when refreshing fails; stored data still serves.
        """
        nonlocal failure
        with refresh_lock:
            now = clock()
            if is_fresh(now):
                return None
            if failure is not None and now - failure[0] <= RETRY_AFTER:
                return failure[1]
            try:
                refresh_signals()
            except SessionUnavailable as e:
                log.warning("Taste signal refresh skipped: %s", e)
                failure = (now, f"Showing stored data; refresh failed. {e}")
                return failure[1]
            except Exception:
                log.exception("Taste signal refresh failed")
                failure = (
                    now,
                    "Showing stored data; refreshing the Taste signals failed unexpectedly.",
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
        """Fetch new Watch history entries and the current Liked videos from the user's
        YouTube session now. Videos no longer liked are removed.

        Other tools already refresh by themselves when stored data is over an hour old;
        call this only to pick up something watched in the last hour.
        """
        with refresh_lock:
            try:
                return refresh_signals()
            except SessionUnavailable as e:
                raise ToolError(str(e)) from e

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

    @mcp.tool(
        annotations=ToolAnnotations(
            title="List Liked videos",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_liked(
        limit: Annotated[int, Field(description="Most videos to return.", ge=1, le=50)] = 10,
    ) -> LikedList:
        """List the videos the user gave a thumbs-up on YouTube, most recently liked first.

        A strong Taste signal: use it to learn what the user explicitly enjoyed.
        """
        notice = refresh_if_stale()
        found = store.liked(limit + 1)
        items = [LikedItem(id=v.id, title=v.title, channel=v.channel, url=v.url) for v in found]
        hint = (
            f"Showing the {limit} most recently liked videos; more exist. Raise limit to see more."
            if len(found) > limit
            else None
        )
        return LikedList(items=items[:limit], hint=hint, notice=notice)

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Get taste profile",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_taste_profile() -> TasteProfile:
        """Summarise the user's YouTube taste: top channels and topics from the Watch
        history and Liked videos, weighted towards recent viewing, Liked videos counting
        more than plain watches. Shorts and Music plays don't count.

        Call it first when suggesting videos, instead of loading the whole Watch history.
        """
        notice = refresh_if_stale()
        found = taste_profile(store.all_watched(), store.all_liked())
        found.notice = notice
        return found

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
