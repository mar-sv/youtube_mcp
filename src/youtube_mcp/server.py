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
from youtube_mcp.session import SessionExpired, YouTubeSession
from youtube_mcp.store import Store
from youtube_mcp.video_ids import parse_video_id

Clock = Callable[[], datetime]

log = logging.getLogger(__name__)

STALE_AFTER = timedelta(hours=1)
"""Taste-signal tools refresh first when the last refresh is older than this."""
HISTORY = "watch_history"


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


class RefreshResult(BaseModel):
    watch_history_added: int
    watch_history_total: int


def create_server(
    *, store: Store, session: YouTubeSession, data_api: DataApi, clock: Clock
) -> FastMCP:
    mcp = FastMCP("youtube-mcp", mask_error_details=True)
    refresh_lock = threading.Lock()  # one refresh at a time; FastMCP runs tools in threads

    def refresh_history() -> int:
        """Import Watch history entries newer than the newest stored one; return how many.

        Stops at the first entry already stored; the first refresh reads the whole feed.
        Raises SessionExpired.
        """
        new = []
        ids: set[str] = set()
        for entry in session.watch_history():
            if store.is_watched(entry.id):
                break
            if entry.music_play or entry.id in ids:
                continue
            ids.add(entry.id)
            new.append(entry)
        now = clock()
        added = store.add_watched(new, watched_at=now)
        store.set_last_refresh(HISTORY, now)
        return added

    def refresh_if_stale() -> str | None:
        """Refresh Taste signals if the last refresh is over an hour old.

        Returns a notice for the user when the session has expired; stored data still serves.
        """
        with refresh_lock:
            last = store.last_refresh(HISTORY)
            if last is not None and clock() - last <= STALE_AFTER:
                return None
            try:
                refresh_history()
            except SessionExpired as e:
                log.warning("Watch history refresh skipped: %s", e)
                return f"Showing stored data; refresh failed. {e}"
            except Exception:
                log.exception("Watch history refresh failed")
                return "Showing stored data; refreshing the Watch history failed unexpectedly."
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
            except SessionExpired as e:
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
