"""Server factory: builds the FastMCP server from its dependencies."""

import logging
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextlib import closing
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from itertools import batched, islice
from typing import Annotated, Literal, NamedTuple, TypeVar

import numpy as np
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from youtube_mcp.data_api import (
    BATCH_SIZE,
    SEARCH_MAX_RESULTS,
    ApiKeyMissing,
    DataApi,
    DataApiError,
    VideoDetails,
)
from youtube_mcp.descriptions import SHORT_DESCRIPTION, short_description
from youtube_mcp.embedder import Embedder, EmbedderUnavailable, Runner
from youtube_mcp.semantic import VectorIndex
from youtube_mcp.session import (
    HistoryEntry,
    SessionExpired,
    SessionUnavailable,
    UpNextUnavailable,
    YouTubeSession,
    day_zone,
)
from youtube_mcp.shorts import is_short
from youtube_mcp.store import (
    BARELY_WATCHED_PERCENT,
    Store,
    StoredFeedback,
    StoredWatch,
    Watched,
    embedded_details,
    embedding_text,
    feedback_key,
)
from youtube_mcp.suggest import (
    CHANNEL,
    HIDDEN_CHANNELS,
    HIDDEN_VIDEOS,
    HOME_FEED,
    MAX_SEARCHES,
    SUBJECT,
    USUAL,
    VIDEO,
    Candidate,
    Familiarity,
    Feedback,
    GivenFeedback,
    Request,
    Search,
    SuggestSettings,
    Taste,
    build_taste,
    fit_known,
    rank,
    resting,
    up_next_source,
    watched_most_of,
)
from youtube_mcp.taste import TasteProfile, taste_profile, taste_signals
from youtube_mcp.themes import Theme, themes_with_members
from youtube_mcp.video_ids import parse_video_id

Clock = Callable[[], datetime]
T = TypeVar("T")
_Sources = dict[str, list[tuple[str, bool]]]
"""Each answering source's (video id, linked as a Short) list, best first, by name."""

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
HOME_FEED_ENTRIES = 50
"""get_home_feed reads this many home feed entries: one Data API details batch."""
EMBED_BATCH = 64
"""Taste signals embedded per Embedder call; each batch is stored as it completes."""
THEMES_BUILDING = (
    "Themes are still being built from the Taste signals; ask again in a minute or two."
)
THEMES_UNAVAILABLE = "Themes are unavailable: {}"
EMBEDDING_FAILED = "embedding the Taste signals failed unexpectedly (see the server log)."


class VideoItem(BaseModel):
    """A concise video in a result list."""

    id: str
    title: str
    channel: str
    duration_seconds: int | None = Field(description="None when unknown, e.g. live streams.")
    url: str
    published_on: date | None = Field(
        description="The day the video was published (UTC); null if unknown."
    )
    description: str = Field(
        description=(
            f"The start of its description, without links or sponsor text (at most "
            f"{SHORT_DESCRIPTION} characters); empty if it has none. Call get_video for all."
        )
    )

    @classmethod
    def of(cls, details: VideoDetails) -> "VideoItem":
        published = details.published_at
        return cls(
            id=details.id,
            title=details.title,
            channel=details.channel,
            duration_seconds=details.duration_seconds,
            url=details.url,
            published_on=published.astimezone(UTC).date() if published else None,
            description=short_description(details.description),
        )


class VideoList(BaseModel):
    items: list[VideoItem]
    hint: str | None = Field(
        None, description="Set when results were cut to the limit or filtered out."
    )
    notice: str | None = Field(
        None,
        description=(
            "Set when the Taste signals (Watch history and Liked videos) could not be refreshed; "
            "data may be stale."
        ),
    )


class UpNextList(VideoList):
    fallback: str | None = Field(
        None,
        description=(
            "Set when YouTube's Up next could not be read; the items then come from a YouTube "
            "search for the video's title and channel instead."
        ),
    )


class Suggestion(VideoItem):
    reason: str = Field(
        description="Why it was suggested: what ranked it, and where YouTube listed it."
    )


class SuggestionList(BaseModel):
    items: list[Suggestion] = Field(description="Best first.")
    hint: str | None = Field(None, description="Set when Candidates were left out.")
    notice: str | None = Field(
        None,
        description=(
            "Set when a source was skipped (failed or too slow), when the list is not ranked "
            "by taste, or when the Taste signals could not be refreshed."
        ),
    )


class HistoryItem(BaseModel):
    id: str
    title: str
    channel: str
    url: str
    watched_on: date | None = Field(
        description="The Watch day of the latest watch (local calendar day); null if unknown."
    )
    watched_percent: int | None = Field(
        description=(
            "Where the latest watch stopped, as YouTube's red progress bar shows it (0-100; "
            "100 is finished, and YouTube shows at least 10 for a started video); null if "
            "unknown, e.g. Shorts. It is the resume point, not time spent watching."
        )
    )


class HistorySearch(BaseModel):
    items: list[HistoryItem]
    hint: str | None = Field(None, description="Set when more matches exist than were returned.")
    notice: str | None = Field(
        None,
        description=(
            "Set when the Taste signals (Watch history and Liked videos) could not be refreshed; "
            "data may be stale."
        ),
    )


class RecentItem(BaseModel):
    id: str
    title: str
    channel: str
    duration_seconds: int | None = Field(description="None when unknown, e.g. live streams.")
    url: str
    watched_on: date | None = Field(
        description="The Watch day of the latest watch (local calendar day); null if unknown."
    )
    watched_percent: int | None = Field(
        description=(
            "Where the latest watch stopped, as YouTube's red progress bar shows it (0-100; "
            "100 is finished, and YouTube shows at least 10 for a started video); null if "
            "unknown, e.g. Shorts. It is the resume point, not time spent watching."
        )
    )


class RecentList(BaseModel):
    items: list[RecentItem]
    hint: str | None = Field(None, description="Set when older entries exist past this page.")
    notice: str | None = Field(
        None,
        description=(
            "Set when the Taste signals (Watch history and Liked videos) could not be refreshed; "
            "data may be stale."
        ),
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
        None,
        description=(
            "Set when the Taste signals (Watch history and Liked videos) could not be refreshed; "
            "data may be stale."
        ),
    )


class RefreshResult(BaseModel):
    watch_history_added: int
    watch_history_total: int
    liked_added: int
    liked_removed: int = Field(description="Videos no longer liked, removed from the store.")
    liked_total: int = Field(description="All stored Liked videos, Shorts included.")


def create_server(
    *,
    store: Store,
    session: YouTubeSession,
    data_api: DataApi,
    clock: Clock,
    embedder: Embedder,
    runner: Runner,
    suggest: SuggestSettings | None = None,
) -> FastMCP:
    """Build the server. `runner` runs embedding of Taste signals, then building Themes,
    in the background: once now, and after each successful refresh. `suggest_videos`
    exists only when `suggest` gives its settings."""
    mcp = FastMCP("youtube-mcp", mask_error_details=True)
    refresh_lock = threading.Lock()  # one refresh at a time; FastMCP runs tools in threads
    embed_lock = threading.Lock()  # one background job (embedding, then Themes) at a time
    profile_lock = threading.Lock()
    # Store revision, profile without Themes (channels only)
    profile_cache: tuple[int, TasteProfile] | None = None
    # Store revision they were built at, Themes, their centroids; None until first built
    themes_cache: tuple[int, list[Theme], list[NDArray[np.float32]]] | None = None
    unavailable: str | None = None  # why the Embedder failed in the last embedding run
    search_lock = threading.Lock()
    # Store revision, Watch history by id, its vectors (None while still being built)
    search_cache: tuple[int, dict[str, Watched], VectorIndex | None] | None = None

    def update_themes() -> None:
        """Background job: fetch the details of Taste signals that have none, embed those
        with no up-to-date vector, then rebuild the Themes if the stored Taste signals
        changed since they were last built.
        Clustering takes seconds on a real history, so tool calls never do it."""
        with embed_lock:
            fetch_missing_details()
            if embed_missing():
                build_themes()

    def fetch_missing_details() -> None:
        """Fetch and cache the details (topics, tags) of Taste signals that have none, so
        that they are embedded with them. Without a key, or once the quota runs out, the
        rest stay embedded from title and channel until a later run fetches them."""
        try:
            for batch in batched(store.videos_without_details(), BATCH_SIZE, strict=False):
                fetched = data_api.get_videos(list(batch))
                store.cache_videos(fetched, fetched_at=clock())
                found = {v.id for v in fetched}
                store.mark_unavailable(i for i in batch if i not in found)
        except ApiKeyMissing:
            log.info("No YOUTUBE_API_KEY: Taste signals are embedded without their details")
        except DataApiError as e:
            log.warning("Fetching Taste signals' details stopped: %s", e)
        except Exception:
            log.exception("Fetching Taste signals' details failed")

    def embed_missing() -> bool:
        """Embed the Taste signals whose vector for the Embedder's model is missing or
        was embedded from other text; return whether every one is now up to date."""
        nonlocal unavailable
        try:
            missing = store.missing_embeddings(embedder.model)
            for batch in batched(missing, EMBED_BATCH, strict=False):
                ids, texts = [i for i, _ in batch], [t for _, t in batch]
                store.store_embeddings(embedder.model, ids, texts, embedder.embed(texts))
        except EmbedderUnavailable as e:
            unavailable = str(e)
            log.warning("Embedding Taste signals skipped: %s", e)
            return False
        except Exception:
            unavailable = EMBEDDING_FAILED
            log.exception("Embedding Taste signals failed")
            return False
        unavailable = None
        return True

    def build_themes() -> None:
        nonlocal themes_cache
        revision = store.revision  # read first: a change while building rebuilds next time
        if themes_cache is not None and themes_cache[0] == revision:
            return
        try:
            vectors = store.embeddings(embedder.model)
            built = themes_with_members(
                taste_signals(store.all_watched(), store.all_liked()), vectors
            )
            centroids = [np.mean([vectors[i] for i in ids], axis=0) for _, ids in built]
        except Exception:
            log.exception("Building Themes failed")
            return
        with profile_lock:
            themes_cache = (revision, [t for t, _ in built], centroids)

    failure: tuple[datetime, str] | None = None  # last failed automatic refresh: when, notice

    def refresh_history() -> int:
        """Import Watch history entries watched since the last refresh; return how many are new.

        Until the one-time backfill has succeeded, reads the whole feed and rebuilds the
        stored Watch history from it. After that, stops after STOP_AFTER_STORED consecutive
        stored entries; rewatched videos move to the top. Raises SessionUnavailable, leaving
        the stored data untouched.
        """
        backfill = not store.watch_history_backfilled()
        feed: list[tuple[HistoryEntry, StoredWatch | None]] = []
        ids: set[str] = set()
        stored_run = 0
        for entry in session.watch_history():
            if entry.music_play or entry.id in ids:
                continue
            ids.add(entry.id)
            stored = store.stored_watch(entry.id)
            feed.append((entry, stored))
            stored_run = stored_run + 1 if stored is not None else 0
            if not backfill and stored_run >= STOP_AFTER_STORED:
                break
        # An empty feed is a cleared or paused Watch history: the session adapter reports
        # logged-out answers itself. Stored entries are kept either way.
        now = clock()
        if backfill:
            added = store.backfill_watched([e for e, _ in feed], watched_at=now)
        else:
            added = store.record_watched(_watched_since_last_refresh(feed), watched_at=now)
            # Resuming a video moves its progress bar but not always its place in the feed.
            store.update_progress(e for e, _ in feed)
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
        runner(update_themes)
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

    def get_details(ids: list[str], views: bool = False) -> dict[str, VideoDetails]:
        """`fetch_details`; details newly fetched for a Taste signal that change its
        embedding text start the background job, as the job may have skipped them (no key,
        quota used up)."""
        found, changed = fetch_details(store, data_api, clock, ids, views)
        if store.taste_signal_ids(changed):
            runner(update_themes)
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
    ) -> VideoDetails:
        """Get a YouTube video's title, channel, tags, topics, description, duration, publish
        date, view count and URL.

        Use it to judge what a video is about, e.g. before suggesting similar ones.
        """
        video_id = _require_video_id(id_or_url)
        details = get_details([video_id]).get(video_id)
        if details is None:
            raise ToolError(f"No video found with ID {video_id!r}.")
        return details

    def search(query: str) -> list[str]:
        """IDs of YouTube's best matches for `query` (one Data API search: 100 units)."""
        try:
            return data_api.search(query, SEARCH_MAX_RESULTS)
        except DataApiError as e:
            raise ToolError(str(e)) from e

    def video_list(
        ids: list[str],
        *,
        include_seen: bool,
        include_shorts: bool,
        limit: int,
        shorts: set[str] | None = None,
    ) -> VideoList:
        """The shared result pipeline for search, home feed and Up next.

        Takes candidate IDs, best first. Leaves out Seen videos unless `include_seen`,
        then enriches the rest with details (cache first, one Data API batch for the rest)
        and leaves out Shorts unless `include_shorts`. `shorts` holds IDs already known to
        be Shorts (e.g. by their /shorts/ link): left out before enrichment, so they
        spend no quota.
        """
        ids = list(dict.fromkeys(ids))
        notice = None
        left_out: list[str] = []
        if not include_seen:
            notice = refresh_if_stale()
            seen = store.watched_ids(ids)
            ids = [i for i in ids if i not in seen]
            if seen:
                left_out.append(f"{len(seen)} Seen videos (pass include_seen=true to include)")
        linked_shorts = 0
        if not include_shorts and shorts:
            linked_shorts = sum(i in shorts for i in ids)
            ids = [i for i in ids if i not in shorts]
        details = get_details(ids) if ids else {}
        found = [d for d in (details.get(i) for i in ids) if d is not None]
        if not include_shorts:
            left_out_shorts: list[VideoDetails] = []
            kept: list[VideoDetails] = []
            for d in found:
                (left_out_shorts if is_short(d.url, d.duration_seconds) else kept).append(d)
            found = kept
            short_count = linked_shorts + len(left_out_shorts)
            if short_count:
                left_out.append(f"{short_count} Shorts (pass include_shorts=true to include)")
        items = [VideoItem.of(d) for d in found]
        hints = []
        if len(items) > limit:
            hints.append(f"Showing the first {limit} results; more exist. Raise limit for more.")
        if left_out:
            hints.append(f"Left out {' and '.join(left_out)}.")
        return VideoList(items=items[:limit], hint=" ".join(hints) or None, notice=notice)

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Search YouTube",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def search_youtube(
        query: Annotated[
            str,
            Field(
                description="What to search YouTube for, e.g. 'rust async tutorial'.",
                min_length=1,
                max_length=200,
            ),
        ],
        include_seen: Annotated[
            bool, Field(description="Also return Seen videos (in the Watch history).")
        ] = False,
        include_shorts: Annotated[bool, Field(description="Also return Shorts.")] = False,
        limit: Annotated[int, Field(description="Most results to return.", ge=1, le=50)] = 10,
    ) -> VideoList:
        """Search YouTube for videos; returns ID, title, channel, duration, URL, publish date
        and a short description of each.

        Seen videos and Shorts are left out unless asked for. Each call costs 100 of the
        daily 10,000 Data API quota units, so prefer one well-chosen query over many.
        """
        return video_list(
            search(query), include_seen=include_seen, include_shorts=include_shorts, limit=limit
        )

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Get Up next",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def get_up_next(
        video: Annotated[
            str,
            Field(
                description="An 11-character video ID, or a YouTube watch, youtu.be or shorts URL.",
                max_length=500,
            ),
        ],
        include_seen: Annotated[
            bool, Field(description="Also return Seen videos (in the Watch history).")
        ] = False,
        include_shorts: Annotated[bool, Field(description="Also return Shorts.")] = False,
        limit: Annotated[int, Field(description="Most results to return.", ge=1, le=50)] = 10,
    ) -> UpNextList:
        """YouTube's own personalised Up next list for a video: what YouTube would suggest
        watching after it. Returns ID, title, channel, duration, URL, publish date and a
        short description of each.

        Seen videos and Shorts are left out unless asked for. If Up next can't be read,
        falls back to a YouTube search (100 Data API quota units) and says so.
        """
        video_id = _require_video_id(video)
        session_notice = None
        try:
            found = [e for e in session.up_next(video_id) if e.id != video_id]
        except SessionUnavailable as e:
            log.warning("Up next unavailable, falling back to search: %s", e)
            session_notice = str(e)
        except Exception:
            log.exception("Reading Up next failed; falling back to search")
        else:
            if found:
                result = video_list(
                    [e.id for e in found],
                    include_seen=include_seen,
                    include_shorts=include_shorts,
                    limit=limit,
                    shorts={e.id for e in found if e.short},
                )
                return UpNextList(**result.model_dump())
            # An empty Up next is unreadable, not a real answer: YouTube always lists some.
            log.warning("Up next lists no other videos; falling back to search")

        try:
            source = get_details([video_id]).get(video_id)
            if source is None:
                raise ToolError(f"No video found with ID {video_id!r}.")
            result = video_list(
                [i for i in search(f"{source.title} {source.channel}") if i != video_id],
                include_seen=include_seen,
                include_shorts=include_shorts,
                limit=limit,
            )
        except ToolError as e:
            if session_notice:
                raise ToolError(f"{session_notice} Searching instead failed too: {e}") from e
            raise
        notice = result.notice
        if session_notice and (notice is None or session_notice not in notice):
            notice = f"{notice} {session_notice}" if notice else session_notice
        return UpNextList(
            **result.model_dump(exclude={"notice"}),
            notice=notice,
            fallback=(
                "YouTube's Up next could not be read, so these come from a YouTube search for "
                "the video's title and channel."
            ),
        )

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Get home feed",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def get_home_feed(
        include_seen: Annotated[
            bool, Field(description="Also return Seen videos (in the Watch history).")
        ] = False,
        include_shorts: Annotated[bool, Field(description="Also return Shorts.")] = False,
        limit: Annotated[int, Field(description="Most results to return.", ge=1, le=50)] = 10,
    ) -> VideoList:
        """Get the user's YouTube home feed: what YouTube currently thinks they'd like.

        Returns ID, title, channel, duration, URL, publish date and a short description of
        each video, top of the feed first.
        Seen videos and Shorts are left out unless asked for.
        """
        try:
            # Close the feed after the top entries, so no further page is fetched.
            with closing(session.home_feed()) as entries:
                feed = list(islice(entries, HOME_FEED_ENTRIES))
            if not feed:
                # A logged-in home feed is never empty: the session is logged out.
                raise SessionExpired()
        except SessionUnavailable as e:
            raise ToolError(str(e)) from e
        return video_list(
            [e.id for e in feed],
            include_seen=include_seen,
            include_shorts=include_shorts,
            limit=limit,
            shorts={e.id for e in feed if is_short(e.url, e.duration_seconds)},
        )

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
                description=(
                    "Words or a subject, matched against titles and channel names, "
                    "e.g. 'rust async' or 'ultra running'."
                ),
                min_length=1,
                max_length=200,
            ),
        ],
        limit: Annotated[int, Field(description="Most results to return.", ge=1, le=50)] = 10,
    ) -> HistorySearch:
        """Search the user's YouTube Watch history (Seen videos) by keyword and by meaning.

        Keyword matches come first: every word must match a title or channel word (as a
        prefix), best matches first. Then videos about the same subject by meaning, even
        with no shared words (e.g. 'ultra running' also finds "A Moab 240 Ultramarathon
        Documentary" or the Swedish "Vårt FÖRSTA Ultramaraton"), most similar first; right
        after a refresh these may be missing for a minute or two. Titles that don't name
        their subject may be missed by meaning.
        Use it to find "that video about X I watched". Shorts are included on purpose: the
        Watch history is a record of what was watched, not a suggestion.
        """
        notice = refresh_if_stale()
        found = store.search_watched(query, limit + 1)
        if len(found) <= limit:
            found += similar_watched(query, exclude={w.id for w in found})
        items = [
            HistoryItem(
                id=w.id,
                title=w.title,
                channel=w.channel,
                url=w.url,
                watched_on=w.watched_on,
                watched_percent=w.watched_percent,
            )
            for w in found[:limit]
        ]
        hint = (
            f"Showing the first {limit} matches; more exist. Raise limit or refine the query."
            if len(found) > limit
            else None
        )
        return HistorySearch(items=items, hint=hint, notice=notice)

    def similar_watched(query: str, exclude: set[str]) -> list[Watched]:
        """Watch history entries close in meaning to `query`, most similar first, leaving
        out `exclude`. Empty while vectors are still being built or the Embedder fails."""
        nonlocal search_cache
        with search_lock:
            revision = store.revision
            if search_cache is None or search_cache[0] != revision:
                watched = {w.id: w for w in store.all_watched()}
                index = None
                if not store.missing_embeddings(embedder.model):
                    vectors = store.embeddings(embedder.model)
                    index = VectorIndex({i: vectors[i] for i in watched if i in vectors})
                search_cache = (revision, watched, index)
            _, watched, index = search_cache
        if index is None:
            return []
        try:
            (vector,) = embedder.embed([query])
        except EmbedderUnavailable as e:
            log.warning("Search by meaning skipped: %s", e)
            return []
        except Exception:
            log.exception("Search by meaning failed")
            return []
        return [watched[i] for i in index.similar(vector) if i not in exclude]

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Get recent Watch history",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_recent_watch_history(
        limit: Annotated[int, Field(description="Most entries to return.", ge=1, le=50)] = 10,
        offset: Annotated[
            int, Field(description="Skip this many of the newest entries, to page back.", ge=0)
        ] = 0,
        include_shorts: Annotated[bool, Field(description="Also list Shorts.")] = False,
        include_barely_watched: Annotated[
            bool,
            Field(
                description=(
                    f"Also list videos watched {BARELY_WATCHED_PERCENT}% or less "
                    "(opened but barely watched)."
                )
            ),
        ] = False,
    ) -> RecentList:
        """List what the user watched most recently on YouTube (the Watch history), newest
        first, with each entry's Watch day and how far it was watched.

        Shows the latest watch of each video once; Music plays are not in the Watch history.
        Shorts, and videos watched 10% or less, are hidden unless asked for. Page back
        with offset.
        """
        notice = refresh_if_stale()
        found = store.recent_watched(
            limit + 1,
            offset,
            include_shorts=include_shorts,
            include_barely_watched=include_barely_watched,
        )
        items = [
            RecentItem(
                id=w.id,
                title=w.title,
                channel=w.channel,
                duration_seconds=w.duration_seconds,
                url=w.url,
                watched_on=w.watched_on,
                watched_percent=w.watched_percent,
            )
            for w in found[:limit]
        ]
        hint = (
            f"Older entries exist; call again with offset={offset + limit} for the next page."
            if len(found) > limit
            else None
        )
        return RecentList(items=items, hint=hint, notice=notice)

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
        Shorts are left out.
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
        """Summarise the user's YouTube taste: top channels, and Themes (groups of videos
        about the same subject, even across many channels) from the Watch history and Liked
        videos, weighted towards recent viewing, Liked videos counting more than plain
        watches. Shorts, Music plays and barely watched videos don't count.

        Themes are unnamed: name each one yourself from its sample titles and keywords
        (e.g. "ultra/trail running"). Pass a sample's ID to get_up_next for more like it.
        Call it first when suggesting videos, instead of loading the whole Watch history.
        """
        nonlocal profile_cache
        notices = [refresh_if_stale()]
        with profile_lock:
            revision = store.revision
            if profile_cache is None or profile_cache[0] != revision:
                profile_cache = (
                    revision,
                    taste_profile(store.all_watched(), store.all_liked(), vectors=None),
                )
            found = profile_cache[1].model_copy()
            if unavailable:
                notices.append(THEMES_UNAVAILABLE.format(unavailable))
            elif themes_cache is None:
                notices.append(THEMES_BUILDING)
            else:
                # While the background job rebuilds them, the last built Themes still serve.
                found.themes = themes_cache[1]
        found.notice = " ".join(n for n in notices if n) or None
        return found

    taste_lock = threading.Lock()
    # Store revision and Themes cache it was built from, Taste
    taste_cache: tuple[int, object, Taste] | None = None

    def current_taste(settings: SuggestSettings) -> Taste:
        nonlocal taste_cache
        with profile_lock:
            built = themes_cache
        with taste_lock:
            revision = store.revision
            if taste_cache is None or taste_cache[0] != revision or taste_cache[1] is not built:
                taste_cache = (
                    revision,
                    built,
                    taste_from_store(store, embedder.model, settings, built[2] if built else []),
                )
            return taste_cache[2]

    if suggest is not None:
        _add_suggest_videos(
            mcp,
            suggest,
            candidate_gatherer(
                suggest,
                store=store,
                session=session,
                clock=clock,
                embedder=embedder,
                search=lambda query, since: _search(data_api, query, since),
                refresh_if_stale=refresh_if_stale,
                get_details=get_details,
                taste=lambda: current_taste(suggest),
                embedder_unavailable=lambda: unavailable,
            ),
            store=store,
            clock=clock,
        )
        _add_feedback_tools(
            mcp, store=store, clock=clock, embedder=embedder, get_details=get_details
        )

    runner(update_themes)
    return mcp


def _search(data_api: DataApi, query: str, since: datetime | None) -> list[str]:
    """IDs of YouTube's best matches for `query`, published since `since` if given."""
    if since is None:
        return data_api.search(query, SEARCH_MAX_RESULTS)
    return data_api.search(query, SEARCH_MAX_RESULTS, published_after=since)


def fetch_details(
    store: Store, data_api: DataApi, clock: Clock, ids: list[str], views: bool = False
) -> tuple[dict[str, VideoDetails], list[str]]:
    """Details for `ids`, from the cache where possible, else in one Data API batch, and
    the ids whose fetched details are new or change their embedding text.

    Details cached before publish dates were fetched, and with `views` those cached before
    view counts were, are fetched again in that batch, so they are refetched as videos are
    needed, never all at once. If that fails, the cached details serve; a video gone since
    is recached as it was, with no publish date or view count, so it isn't asked again.
    Raises ToolError when details are missing and the Data API fails."""
    found = store.cached_videos(ids)
    missing = [i for i in ids if i not in found]
    stale = store.undated_videos(found) | (store.uncounted_videos(found) if views else set())
    if not missing and not stale:
        return found, []
    try:
        fetched = data_api.get_videos(missing + [i for i in ids if i in stale])
    except DataApiError as e:
        if missing:
            raise ToolError(str(e)) from e
        (log.info if isinstance(e, ApiKeyMissing) else log.warning)(
            "Fetching details again for their publish date or view count failed: %s", e
        )
        return found, []
    by_id = {v.id: v for v in fetched}
    # Recached whole: the missing publish date or view count is then stored as null.
    gone = [found[i] for i in stale - by_id.keys()]
    store.cache_videos([*fetched, *gone], fetched_at=clock())
    changed = [
        v.id
        for v in fetched
        if v.id not in found or embedded_details(v) != embedded_details(found[v.id])
    ]
    found.update(by_id)
    return found, changed


def taste_from_store(
    store: Store,
    model: str,
    settings: SuggestSettings,
    themes: Sequence[NDArray[np.float32]] | None = None,
) -> Taste:
    """The Taste from the stored Taste signals and their vectors for `model`. `themes` are
    the Themes' centroids; None builds them now (seconds on a real history)."""
    watched, liked = store.all_watched(), store.all_liked()
    vectors = store.embeddings(model)
    if themes is None:
        themes = theme_centroids(store, model)
    return build_taste(
        watched,
        liked,
        vectors,
        [c.channel for c in taste_profile(watched, liked, None).channels],
        themes,
        settings,
    )


def theme_centroids(store: Store, model: str) -> list[NDArray[np.float32]]:
    """Each Theme's centroid, from the stored Taste signals and their vectors for `model`
    (seconds on a real history)."""
    vectors = store.embeddings(model)
    built = themes_with_members(taste_signals(store.all_watched(), store.all_liked()), vectors)
    return [np.mean([vectors[i] for i in ids], axis=0) for _, ids in built]


def _require_video_id(id_or_url: str) -> str:
    video_id = parse_video_id(id_or_url)
    if video_id is None:
        raise ToolError(
            f"{id_or_url!r} is not a YouTube video ID or URL. "
            "Pass an 11-character ID or a watch, youtu.be or shorts URL."
        )
    return video_id


def _watched_since_last_refresh(
    feed: list[tuple[HistoryEntry, StoredWatch | None]],
) -> list[HistoryEntry]:
    """The top of the feed (newest first) that was watched since the last refresh.

    That is everything down to the lowest entry that is new, or stored but rewatched:
    moved above an entry it used to be older than, or filed under a later Watch day than
    the stored one. Stored entries below it are untouched.
    """
    newest_below = -1
    for i in range(len(feed) - 1, -1, -1):
        entry, stored = feed[i]
        if stored is None or stored.seq < newest_below or _later_day(entry, stored):
            return [e for e, _ in feed[: i + 1]]
        newest_below = max(newest_below, stored.seq)
    return []


def _later_day(entry: HistoryEntry, stored: StoredWatch) -> bool:
    """Whether the feed files a stored entry under a later Watch day than the stored one.

    A stored entry with no Watch day counts as later when the feed gives one, so it takes
    the day (once). Every legacy entry lacks one, so this would re-record up to
    STOP_AFTER_STORED of them per refresh; the one-time backfill runs first and fills them
    all, leaving only entries under an unparsed day header without a day.
    """
    day, stored_day = entry.watch_day, stored.watched_on
    return day is not None and (stored_day is None or day > stored_day)


SUGGEST_DESCRIPTION = """Suggest videos the user hasn't seen, ranked by their taste: {count}
Suggestions, best first, each with a reason.

Candidates come from the user's home feed, from Up next of the {seeds} latest videos they
watched most of and from YouTube searches (below). Seen and Liked videos, Shorts, and
videos and channels the user gave negative Feedback (give_feedback) are left out; with
max_minutes, so are longer videos and those of unknown length. Other Feedback moves similar
videos up or down. The list is varied: at most {per_channel} per channel, at most
{per_theme} per Theme (no Theme limit with a request or searches), and {new_slots} slots for
channels never watched. A video offered {rest_after} times (offers on one day count once)
without being watched or given Feedback rests for {rest_days} days: this is not a dislike,
and its channel and similar videos are unaffected.

Translate what the user says into the inputs; keep other nuances out of them:
- request: the user's own words, as they said them (they are logged). Leave out when they
  just want something good.
- searches: short YouTube queries for what they ask about, at most {max_searches}, e.g.
  "recent popular videos about bouldering" -> ["bouldering"]. Each costs 100 of the daily
  10,000 Data API quota units: use one, and more only for distinct subjects. They replace
  the request for searching and for judging fit; without them, a request is searched as
  said (one search). Candidates that fit come first; the rest only fill the list. With
  several searches, each that has fitting Candidates gets one among the first {searches_top}.
- familiarity: "usual" (default) ranks what is closest to what they watched first.
  "adjacent" when they want something related to their taste but not more of the same.
  "new" when they want something unlike what they usually watch: closeness and favourite
  channels then give no advantage, and you must pass searches on subjects outside their
  Themes (get_taste_profile), since the home feed and Up next echo their taste.
- max_age_days: when they ask for recent videos (e.g. "this week" -> 7). Applied in the
  searches and to every source; videos of unknown publish date are left out, and the list
  can then hold fewer than {count}.
- popular: when they ask for popular, well-known or much-viewed videos. A boost by view
  count, log-scaled.

Show the user about 5 of them, picking yourself and applying any nuances they asked for
(e.g. "no race recaps") from titles, descriptions and publish dates; mention a reason when
it helps. Takes up to about {seconds} seconds."""


class Gathered(NamedTuple):
    """What gathering found for one call: the Candidates, in order of first listing, and
    the Request with its vectors, both ready for `suggest.rank`."""

    candidates: list[Candidate]
    request: Request | None
    taste: Taste
    left_out: Counter[str]
    """How many Candidates were left out, by why."""
    notices: list[str | None]
    feedback: list[Feedback] = []
    """The Feedback in effect, for `suggest.rank`; the videos and channels it hides are
    already left out."""
    embedded_feedback: list[tuple[int, NDArray[np.float32], str]] = []
    """(seq, vector, model) of Feedback embedded during the call, for the caller to store if
    it owns the Store; gathering writes nothing."""


Gather = Callable[[Request | None, int | None], Gathered]
"""Gathers the Candidates for a Request (None: nothing asked; its text and searches
stripped and non-empty) and a `max_minutes`. The Request comes back in `Gathered` with its
vectors."""


def candidate_gatherer(
    settings: SuggestSettings,
    *,
    store: Store,
    session: YouTubeSession,
    clock: Clock,
    embedder: Embedder,
    search: Callable[[str, datetime | None], list[str]],
    refresh_if_stale: Callable[[], str | None],
    get_details: Callable[[list[str], bool], dict[str, VideoDetails]],
    taste: Callable[[], Taste],
    embedder_unavailable: Callable[[], str | None],
    always_embed: bool = False,
) -> Gather:
    """suggest_videos' gathering of Candidates (I/O), within its time limit: sources read
    in parallel (one YouTube search per target of the Request, `search(query, since)`),
    Seen and Liked videos, Shorts, resting videos and (with `max_minutes`, the Request's
    maximum age) longer and older videos left out, details fetched (`get_details(ids,
    with view counts)`) and Candidates embedded. Embedding is skipped when it can't change
    the ranking (no taste, nothing to fit) unless `always_embed`."""

    def started(job: Callable[[], T]) -> "Future[T]":
        """`job` running in a daemon thread: one that hangs never delays the server's exit."""
        future: Future[T] = Future()

        def run() -> None:
            try:
                future.set_result(job())
            except BaseException as e:
                future.set_exception(e)

        threading.Thread(target=run, name="youtube-mcp-suggest", daemon=True).start()
        return future

    def given_up(future: Future, what: str, expected: tuple[type[Exception], ...]) -> None:
        """Log `future`'s exception if its job fails after the call stopped waiting for it:
        nobody reads the result then. `expected` errors get the level they get on time."""

        def report(done: Future) -> None:
            e = done.exception()
            if e is None:
                return
            if isinstance(e, ToolError) and isinstance(e.__cause__, expected):
                e = e.__cause__  # e.g. fetch_details' Data API error, raised for the caller
            if isinstance(e, expected):
                (log.info if isinstance(e, ApiKeyMissing) else log.warning)(
                    "%s failed after the time limit: %s", what, e
                )
            else:
                log.error("%s failed unexpectedly after the time limit", what, exc_info=e)

        future.add_done_callback(report)

    def wait_until(deadline: datetime, futures: Iterable[Future]) -> None:
        """Wait until every one of `futures` is done or `deadline` passes on the clock; at
        least one poll, so that a quick job started just past the deadline still counts."""
        _, pending = wait(set(futures), timeout=settings.poll_seconds)
        while pending and clock() < deadline:
            _, pending = wait(pending, timeout=settings.poll_seconds, return_when=FIRST_COMPLETED)

    def home() -> list[tuple[str, bool]]:
        with closing(session.home_feed()) as entries:
            feed = list(islice(entries, HOME_FEED_ENTRIES))
        if not feed:
            raise SessionExpired()  # a logged-in home feed is never empty
        return [(e.id, is_short(e.url, e.duration_seconds)) for e in feed]

    def up_next(seed: Watched) -> Callable[[], list[tuple[str, bool]]]:
        def read() -> list[tuple[str, bool]]:
            found = [(e.id, e.short) for e in session.up_next(seed.id) if e.id != seed.id]
            if not found:
                raise UpNextUnavailable("it listed no other videos")
            return found

        return read

    def collected(futures: dict[str, Future[list[tuple[str, bool]]]]) -> tuple[_Sources, list[str]]:
        """The answers of the sources that answered, and why each other one was skipped."""
        answers: _Sources = {}
        skipped: list[str] = []
        for name, future in futures.items():
            if not future.done():
                given_up(
                    future,
                    f"Suggestion source {name}",
                    (SessionUnavailable, UpNextUnavailable, DataApiError),
                )
                skipped.append(f"{name} (no answer in time)")
                continue
            try:
                answers[name] = future.result()
            except (SessionUnavailable, UpNextUnavailable, DataApiError) as e:
                (log.info if isinstance(e, ApiKeyMissing) else log.warning)(
                    "Suggestion source %s skipped: %s", name, e
                )
                skipped.append(f"{name} ({e})")
            except Exception:
                log.exception("Suggestion source %s failed", name)
                skipped.append(f"{name} (failed unexpectedly; see the server log)")
        return answers, skipped

    def gather(request: Request | None, max_minutes: int | None) -> Gathered:
        notices: list[str | None] = []
        if not store.watch_history_backfilled():
            # The one-time first import may take minutes: not covered by the time limit.
            notices.append(refresh_if_stale())
        start = clock()
        end = start + timedelta(seconds=settings.time_limit_seconds)
        sources_end = end - timedelta(seconds=settings.finish_seconds)
        # The home feed doesn't depend on the Taste signals: read it while they refresh.
        futures = {HOME_FEED: started(home)}
        targets = [] if request is None else request.targets
        max_age = None if request is None else request.max_age_days
        since = None if max_age is None else start - timedelta(days=max_age)
        for source, text, _ in targets:
            futures[source] = started(lambda text=text: [(i, False) for i in search(text, since)])
        refreshing = started(refresh_if_stale)
        wait_until(
            min(start + timedelta(seconds=settings.refresh_seconds), sources_end), [refreshing]
        )
        if refreshing.done():
            notices.append(refreshing.result())
        else:
            notices.append(
                "Refreshing the Taste signals took too long, so stored data was used: "
                "videos watched in the last hour may be suggested."
            )
        seeds = [w for w in store.all_watched() if watched_most_of(w, settings)]
        for seed in seeds[: settings.up_next_seeds]:
            name = up_next_source(seed.title)
            futures[name if name not in futures else f"{name} ({seed.id})"] = started(up_next(seed))
        wait_until(sources_end, futures.values())
        answers, skipped = collected(futures)
        if not answers:
            raise ToolError(f"No source of Candidates answered: {'; '.join(skipped)}.")
        if skipped:
            notices.append(f"Skipped {'; '.join(skipped)}.")

        places: dict[str, dict[str, int]] = {}
        linked_shorts: set[str] = set()
        for name, found in answers.items():
            for place, (video_id, short) in enumerate(found):
                places.setdefault(video_id, {}).setdefault(name, place)
                if short:
                    linked_shorts.add(video_id)
        known = store.taste_signal_ids(places)  # Seen, or liked
        left_out = Counter[str]()
        left_out["Seen or liked"] = len(known)
        ids = [i for i in places if i not in known and i not in linked_shorts]
        left_out["Shorts"] = sum(i not in known for i in linked_shorts)
        given = GivenFeedback(store.feedback_in_effect())
        # Hidden before details are fetched; `hide` repeats it for the channels below.
        left_out[HIDDEN_VIDEOS] = sum(i in given.hidden_videos for i in ids)
        ids = [i for i in ids if i not in given.hidden_videos]
        rested = resting(  # offers answered by Feedback don't count
            (
                (s.video_id, s.offered_at)
                for s in store.logged_suggestions(ids)
                if s.video_id not in given.answered
            ),
            start,
            settings,
            day_zone(start),
        )
        ids = [i for i in ids if i not in rested]
        left_out[f"resting after {settings.rest_after_offers} offers"] = len(rested)
        details: dict[str, VideoDetails] = {}
        if ids:
            popular = request is not None and request.popular
            fetching = started(lambda: get_details(ids, popular))
            wait_until(end, [fetching])
            if fetching.done():
                details = fetching.result()  # a Data API error with nothing cached raises
            else:
                given_up(fetching, "Fetching the details of Candidates", (DataApiError,))
                details = store.cached_videos(ids)  # those cached before or by now
                if late := sum(i not in details for i in ids):
                    notices.append(
                        f"The details of {late} Candidates didn't arrive in time; left them out."
                    )
        videos = []
        for d in (details.get(i) for i in ids):
            if d is None:
                continue
            if is_short(d.url, d.duration_seconds):
                left_out["Shorts"] += 1
            elif given.hides_channel(d.channel):
                left_out[HIDDEN_CHANNELS] += 1
            elif max_minutes is not None and (
                d.duration_seconds is None or d.duration_seconds > max_minutes * 60
            ):
                left_out[f"longer than {max_minutes} min or of unknown length"] += 1
            elif since is not None and (d.published_at is None or d.published_at < since):
                left_out[f"older than {max_age} days or of unknown publish date"] += 1
            else:
                videos.append(d)

        current = taste()
        vectors: list[NDArray[np.float32] | None] = [None] * len(videos)
        unranked: list[str] = []  # why not ranked by taste; the order is told once fit is known
        if not current.videos:
            why = embedder_unavailable() or (
                "no video watched most of or liked has a vector yet (they may still be "
                "being embedded)."
            )
            unranked.append(f"Not ranked by taste: {why}")
        unembedded = given.unembedded(embedder.model)
        embedded: list[tuple[int, NDArray[np.float32], str]] = []
        targeted: list[NDArray[np.float32] | None] = []
        if videos and (current.videos or targets or always_embed):
            texts = [embedding_text(d.title, d.channel, d) for d in videos]
            texts += [f.text or "" for f in unembedded]  # Feedback saved while unembeddable
            texts += [text for _, text, _ in targets]  # their similarity decides fit
            embedding = started(lambda: embedder.embed(texts))
            wait_until(end, [embedding])
            try:
                if not embedding.done():
                    given_up(embedding, "Embedding Candidates", (EmbedderUnavailable,))
                    unranked.append("Not ranked by taste: embedding the Candidates took too long.")
                else:
                    found = list(embedding.result())
                    split = len(found) - len(targets)
                    found, targeted = found[:split], list(found[split:])
                    embedded = [
                        (f.seq, v, embedder.model)
                        for f, v in zip(unembedded, found[len(videos) :], strict=True)
                    ]
                    vectors = list(found[: len(videos)])
            except EmbedderUnavailable as e:
                log.warning("Ranking by taste skipped: %s", e)
                unranked.append(f"Not ranked by taste: {e}")
            except Exception:
                log.exception("Embedding Candidates failed")
                unranked.append(
                    "Not ranked by taste: embedding failed unexpectedly (see the server log)."
                )
        candidates = [Candidate(d, places[d.id], v) for d, v in zip(videos, vectors, strict=True)]
        fit = _with_vectors(request, targeted)
        by_views = request is not None and request.popular
        in_order = (
            "Listed by view count, then in YouTube's order"
            if by_views
            else "Listed in YouTube's order"
        ) + (", those fitting the Request first." if fit_known(candidates, fit) else ".")
        notices.extend(f"{why} {in_order}" for why in unranked)
        by_taste = bool(current.videos) and all(v is not None for v in vectors)
        if given.steering and videos and not by_taste:
            notices.append("Feedback on similar videos and subjects isn't applied either.")
        if request is not None and request.familiarity != USUAL and videos and not by_taste:
            notices.append(
                f"Familiarity “{request.familiarity}” couldn't be applied: it needs the list "
                "ranked by taste, so it is not ordered by how familiar the videos are."
            )
        given = GivenFeedback(given.given, {seq: (v, m) for seq, v, m in embedded})
        return Gathered(
            candidates,
            fit,
            current,
            left_out,
            notices,
            given.for_ranking(embedder.model),
            embedded,
        )

    return gather


def _with_vectors(
    request: Request | None, vectors: Sequence[NDArray[np.float32] | None]
) -> Request | None:
    """`request` with the vectors of its targets (`Request.targets`, in order) set; as it
    is when they weren't embedded."""
    if request is None or not vectors:
        return request
    if request.searches:
        searches = tuple(
            replace(s, vector=v) for s, v in zip(request.searches, vectors, strict=True)
        )
        return replace(request, searches=searches)
    return replace(request, vector=vectors[0])


def offline_gatherer(
    settings: SuggestSettings,
    *,
    store: Store,
    session: YouTubeSession,
    data_api: DataApi,
    clock: Clock,
    embedder: Embedder,
) -> Gather:
    """suggest_videos' gathering for scripts (the rating set), on a Store they own: the
    same sources, exclusions and details, but no refresh of the Taste signals, Themes
    built from the stored vectors, and every Candidate embedded. Logs no Suggestion."""
    taste = taste_from_store(store, embedder.model, settings)
    return candidate_gatherer(
        settings,
        store=store,
        session=session,
        clock=clock,
        embedder=embedder,
        search=lambda query, since: _search(data_api, query, since),
        refresh_if_stale=lambda: None,
        get_details=lambda ids, views: fetch_details(store, data_api, clock, ids, views)[0],
        taste=lambda: taste,
        embedder_unavailable=lambda: None,
        always_embed=True,
    )


MAX_AGE_DAYS = 36_500
"""suggest_videos' largest `max_age_days` (a century): larger ones overflow dates."""
REQUEST_MAX_LENGTH = 200
"""suggest_videos' longest `request`, in characters."""
SEARCH_MAX_LENGTH = 100
"""suggest_videos' longest search, in characters."""


def suggest_request(
    text: str | None,
    searches: Sequence[str],
    familiarity: Familiarity,
    max_age_days: int | None,
    popular: bool,
) -> Request | None:
    """The Request for gathering from suggest_videos' inputs (already validated): text and
    searches stripped, blank ones dropped, repeated searches given once; None when nothing
    is asked for."""
    text = (text or "").strip() or None
    queries = list(dict.fromkeys(q.strip() for q in searches if q.strip()))
    if (
        text is None
        and not queries
        and familiarity == USUAL
        and max_age_days is None
        and not popular
    ):
        return None
    return Request(
        text,
        searches=tuple(Search(q) for q in queries),
        familiarity=familiarity,
        max_age_days=max_age_days,
        popular=popular,
    )


def _add_suggest_videos(
    mcp: FastMCP, settings: SuggestSettings, gather: Gather, *, store: Store, clock: Clock
) -> None:
    """Register suggest_videos: gather Candidates (I/O), then `suggest.rank` (pure)."""

    @mcp.tool(
        description=SUGGEST_DESCRIPTION.format(
            count=settings.count,
            seeds=settings.up_next_seeds,
            per_channel=settings.per_channel,
            per_theme=settings.per_theme,
            new_slots=settings.new_channel_slots,
            rest_after=settings.rest_after_offers,
            rest_days=f"{settings.rest_days:g}",
            seconds=f"{settings.time_limit_seconds:g}",
            max_searches=MAX_SEARCHES,
            searches_top=settings.searches_in_top,
        ),
        annotations=ToolAnnotations(
            title="Suggest videos",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        ),
    )
    def suggest_videos(
        request: Annotated[
            str | None,
            Field(
                description=(
                    "What the user asks for, in their own words, e.g. 'nice running videos'. "
                    "Without searches, adds one YouTube search for it (100 Data API quota "
                    "units); leave out when the user just wants something good."
                ),
                max_length=REQUEST_MAX_LENGTH,
            ),
        ] = None,
        max_minutes: Annotated[
            int | None,
            Field(
                description=(
                    "Only videos at most this many minutes long; videos of unknown length "
                    "are left out too."
                ),
                ge=1,
            ),
        ] = None,
        searches: Annotated[
            list[Annotated[str, Field(max_length=SEARCH_MAX_LENGTH)]] | None,
            Field(
                description=(
                    "Short YouTube queries made from the request, used instead of it for "
                    "searching and fit; 100 Data API quota units each."
                ),
                max_length=MAX_SEARCHES,
            ),
        ] = None,
        familiarity: Annotated[
            Familiarity,
            Field(description="How familiar the videos should be to what the user watched."),
        ] = USUAL,
        max_age_days: Annotated[
            int | None,
            Field(
                description=(
                    "Only videos published at most this many days ago; those of unknown "
                    "date are left out too."
                ),
                ge=1,
                le=MAX_AGE_DAYS,
            ),
        ] = None,
        popular: Annotated[
            bool, Field(description="Prefer much-viewed videos (log-scaled view count).")
        ] = False,
    ) -> SuggestionList:
        asked = suggest_request(request, searches or [], familiarity, max_age_days, popular)
        text = None if asked is None else asked.text
        gathered = gather(asked, max_minutes)
        notices, left_out = gathered.notices, gathered.left_out
        ranked = rank(
            gathered.candidates, gathered.taste, settings, gathered.request, gathered.feedback
        )
        try:  # Feedback saved while unembeddable, embedded now: not again next time
            for seq, vector, model in gathered.embedded_feedback:
                store.set_feedback_vector(seq, vector, model)
        except Exception:
            log.exception("Storing the vectors of Feedback failed")
        try:
            # Every returned Suggestion, shown or not, with its Request (None without one).
            store.log_suggestions([r.candidate.video.id for r in ranked], text, clock())
        except Exception:
            log.exception("Logging the Suggestions failed")
            notices.append(
                "These Suggestions were not logged (see the server log), so videos offered "
                "repeatedly may not rest."
            )
        counts = [f"{n} {what}" for what, n in left_out.items() if n]
        return SuggestionList(
            items=[
                Suggestion(**VideoItem.of(r.candidate.video).model_dump(), reason=r.reason)
                for r in ranked
            ],
            hint=f"Left out {', '.join(counts)}." if counts else None,
            # A failed first import is reported by both refreshes: once is enough.
            notice=" ".join(n for n in dict.fromkeys(notices) if n) or None,
        )


FeedbackKind = Literal["video", "channel", "subject"]
Sentiment = Literal["positive", "negative"]

ONLY_WHEN_SAID = """Call it only when the user actually says it in the chat; never infer
Feedback from what they watch, skip or ignore, or from their taste."""

GIVE_FEEDBACK_DESCRIPTION = f"""Save Feedback the user gives on a video, a channel or a
subject, positive or negative, for suggest_videos. {ONLY_WHEN_SAID}

Effects on suggest_videos:
- video, negative ("never show this video"): never suggested again; very similar videos
  rank a bit lower.
- channel, negative ("never show this channel"): none of its videos is suggested again.
- subject, negative ("less of this subject"): videos about it rank lower but still appear;
  ignored when the request itself asks for that subject.
- positive ("I liked that", "more like this"): similar videos (or the channel's) rank a
  bit higher.
Feedback on a target replaces earlier Feedback on it until undone. It never changes the
taste profile, the Watch history or Themes. undo_feedback takes it back."""

UNDO_FEEDBACK_DESCRIPTION = f"""Undo Feedback saved with give_feedback, e.g. after a slip
or a change of mind: suggestions behave again as before it, and earlier Feedback on the
same target takes effect again. Give kind and target to undo the Feedback on that target;
leave both out to undo the latest Feedback in effect. {ONLY_WHEN_SAID}"""


class FeedbackItem(BaseModel):
    kind: FeedbackKind
    target: str = Field(description="Video ID, channel name or subject.")
    sentiment: Sentiment
    label: str = Field(description="The video's title, the channel or the subject.")
    given_at: datetime


class FeedbackSaved(BaseModel):
    feedback: FeedbackItem
    effect: str = Field(description="What it changes in suggest_videos.")
    notice: str | None = Field(None, description="Set when part of the effect is missing.")


class FeedbackUndone(BaseModel):
    undone: FeedbackItem
    in_effect: FeedbackItem | None = Field(
        description="Earlier Feedback on the same target, in effect again; null if none."
    )


def _item(f: StoredFeedback) -> FeedbackItem:
    return FeedbackItem.model_validate(
        {
            "kind": f.kind,
            "target": f.target,
            "sentiment": "positive" if f.positive else "negative",
            "label": f.label,
            "given_at": f.given_at,
        }
    )


_EFFECTS = {
    (VIDEO, False): "Never suggested again; very similar videos rank a bit lower.",
    (CHANNEL, False): "None of its videos is suggested again.",
    (SUBJECT, False): (
        "Videos about it rank lower but still appear; ignored when a request asks for it."
    ),
    (VIDEO, True): "Similar videos rank a bit higher.",
    (CHANNEL, True): "Its videos rank a bit higher.",
    (SUBJECT, True): "Videos about it rank a bit higher.",
}


def _add_feedback_tools(
    mcp: FastMCP,
    *,
    store: Store,
    clock: Clock,
    embedder: Embedder,
    get_details: Callable[[list[str]], dict[str, VideoDetails]],
) -> None:
    """Register give_feedback and undo_feedback. Feedback lives in its own table: it never
    touches the Taste signals, their vectors or Themes (ADR 0005)."""

    def target_of(kind: str, target: str) -> str:
        target = target.strip()
        if not target:
            raise ToolError("target is empty: give a video ID or URL, a channel or a subject.")
        return _require_video_id(target) if kind == VIDEO else target

    def same(f: StoredFeedback, kind: str, target: str) -> bool:
        return f.kind == kind and feedback_key(kind, f.target) == feedback_key(kind, target)

    @mcp.tool(
        description=GIVE_FEEDBACK_DESCRIPTION,
        annotations=ToolAnnotations(
            title="Give Feedback",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    def give_feedback(
        kind: Annotated[FeedbackKind, Field(description="What the Feedback is about.")],
        target: Annotated[
            str,
            Field(
                description=(
                    "video: its ID or URL. channel: its name as Suggestions show it. "
                    "subject: the user's words, e.g. 'race recaps'."
                ),
                max_length=200,
            ),
        ],
        sentiment: Annotated[Sentiment, Field(description="What the user said.")],
    ) -> FeedbackSaved:
        target = target_of(kind, target)
        positive = sentiment == "positive"
        current = next((f for f in store.feedback_in_effect() if same(f, kind, target)), None)
        if current is not None and current.positive == positive:
            return FeedbackSaved(
                feedback=_item(current),
                effect="Already saved. " + _EFFECTS[(kind, positive)],
                notice=None,
            )
        notices: list[str] = []
        label, text = target, None
        if kind == VIDEO:
            try:
                details = get_details([target]).get(target)
            except ToolError as e:
                details = None
                notices.append(f"Its details couldn't be fetched ({e}).")
            if details is None:
                notices.append("Similar videos are unaffected: only this video is.")
            else:
                label = details.title
                text = embedding_text(details.title, details.channel, details)
        elif kind == CHANNEL:
            stored = store.channel_name(target)
            if stored is None:
                notices.append(
                    f"No stored video is from a channel named {target!r}; it is matched by "
                    "that name, case ignored."
                )
            label = target = stored or target
        else:
            text = target
        vector, model = None, None
        if text is not None:
            try:
                vector, model = embedder.embed([text])[0], embedder.model
            except EmbedderUnavailable as e:
                log.warning("Embedding Feedback skipped: %s", e)
                notices.append(
                    f"Saved, but similar videos are affected only once the embedding model "
                    f"works again: {e}"
                )
            except Exception:
                log.exception("Embedding Feedback failed")
                notices.append(
                    "Saved, but embedding it failed unexpectedly (see the server log); similar "
                    "videos are affected once a later suggest_videos call embeds it."
                )
        saved = store.add_feedback(kind, target, positive, label, text, vector, model, clock())
        return FeedbackSaved(
            feedback=_item(saved),
            effect=_EFFECTS[(kind, positive)],
            notice=" ".join(notices) or None,
        )

    @mcp.tool(
        description=UNDO_FEEDBACK_DESCRIPTION,
        annotations=ToolAnnotations(
            title="Undo Feedback",
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=False,
            open_world_hint=False,
        ),
    )
    def undo_feedback(
        kind: Annotated[
            FeedbackKind | None,
            Field(description="What the Feedback to undo is about; give with target."),
        ] = None,
        target: Annotated[
            str | None,
            Field(description="As given to give_feedback; give with kind.", max_length=200),
        ] = None,
    ) -> FeedbackUndone:
        if (kind is None) != (target is None):
            raise ToolError("Give both kind and target, or neither to undo the latest Feedback.")
        in_effect = store.feedback_in_effect()
        if kind is not None and target is not None:
            wanted = target_of(kind, target)
            found = [f for f in in_effect if same(f, kind, wanted)]
            if not found:
                raise ToolError(f"No {kind} Feedback on {wanted!r} is in effect.")
        elif not (found := in_effect):
            raise ToolError("No Feedback is in effect.")
        undone = max(found, key=lambda f: f.seq)
        store.undo_feedback(undone.seq, clock())
        again = next(
            (f for f in store.feedback_in_effect() if same(f, undone.kind, undone.target)), None
        )
        return FeedbackUndone(
            undone=_item(undone), in_effect=None if again is None else _item(again)
        )
