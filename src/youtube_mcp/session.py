"""YouTube session adapter (cookies from a Firefox profile, see ADR 0001)."""

import logging
import re
from collections.abc import Callable, Iterable, Iterator
from typing import Any, Protocol

from pydantic import BaseModel
from yt_dlp import YoutubeDL
from yt_dlp.cookies import CookieLoadError
from yt_dlp.utils import YoutubeDLError


class HistoryEntry(BaseModel):
    """One entry of the Watch history feed."""

    id: str
    title: str
    channel: str
    url: str
    duration_seconds: int | None
    music_play: bool


class SessionExpired(Exception):
    """The logged-in YouTube session in Firefox is missing or has expired."""

    message = (
        "Your YouTube session in Firefox is missing or has expired: "
        "open Firefox and visit YouTube (log in if asked), then try again."
    )

    def __init__(self, message: str | None = None):
        super().__init__(message or self.message)


class YouTubeSession(Protocol):
    """Reads personal data from the user's logged-in YouTube session."""

    def watch_history(self) -> Iterator[HistoryEntry]:
        """The Watch history feed, newest first, fetched lazily page by page.

        Raises SessionExpired when the session can't be used.
        """
        ...


Extract = Callable[[str], Iterable[dict[str, Any]]]
"""Reads a yt-dlp feed keyword (e.g. ':ythis') and yields its flat entries, lazily."""

_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_AUTH_ERROR = re.compile(r"log ?in|sign in|cookies|authenticat", re.IGNORECASE)


class FirefoxSession:
    """Real session adapter: yt-dlp with cookies from a Firefox profile.

    `profile` is a Firefox profile name or path (YOUTUBE_MCP_FIREFOX_PROFILE); None means the
    default profile. Tests pass `extract` to replay recorded yt-dlp entries.
    """

    def __init__(self, profile: str | None = None, extract: Extract | None = None):
        self._extract = extract or _yt_dlp_feed(profile)

    def watch_history(self) -> Iterator[HistoryEntry]:
        try:
            for raw in self._extract(":ythis"):
                if entry := _history_entry(raw):
                    yield entry
        except CookieLoadError as e:
            raise SessionExpired() from e
        except YoutubeDLError as e:
            if _AUTH_ERROR.search(str(e)):
                raise SessionExpired() from e
            raise


def _history_entry(raw: dict[str, Any]) -> HistoryEntry | None:
    video_id = raw.get("id")
    if (
        not isinstance(video_id, str)
        or not _ID.fullmatch(video_id)
        or raw.get("ie_key") != "Youtube"
    ):
        return None
    url = raw.get("url") or f"https://www.youtube.com/watch?v={video_id}"
    channel = raw.get("channel") or raw.get("uploader") or ""
    duration = raw.get("duration")
    return HistoryEntry(
        id=video_id,
        title=raw.get("title") or "",
        channel=channel,
        url=url,
        duration_seconds=int(duration) if duration is not None else None,
        # Auto-generated "Artist - Topic" channels carry YouTube Music tracks.
        music_play=channel.endswith(" - Topic") or "music.youtube.com" in url,
    )


class _YtDlpLogger:
    """Routes yt-dlp output to logging (stderr); stdout belongs to MCP."""

    _log = logging.getLogger("youtube_mcp.yt_dlp")

    def __init__(self, ydl: object = None) -> None:
        pass

    def debug(self, message: str) -> None:
        self._log.debug(message)

    def info(self, message: str) -> None:
        self._log.info(message)

    def warning(self, message: str, *, once: bool = False, only_once: bool = False) -> None:
        self._log.warning(message)

    def error(self, message: str) -> None:
        self._log.error(message)

    def stdout(self, message: str) -> None:
        self._log.debug(message)

    def stderr(self, message: str) -> None:
        self._log.debug(message)


def _yt_dlp_feed(profile: str | None) -> Extract:

    def extract(feed: str) -> Iterator[dict[str, Any]]:
        with YoutubeDL(
            {
                "quiet": True,
                "noprogress": True,
                "logger": _YtDlpLogger(),
                "extract_flat": "in_playlist",
                "cookiesfrombrowser": ("firefox", profile) if profile else ("firefox",),
            }
        ) as ydl:
            info: dict[str, Any] = dict(ydl.extract_info(feed, download=False, process=False))
            # ':ythis' resolves to a url result for the feed page; follow it without
            # processing, so the entries stay a lazy page-by-page generator.
            while info.get("_type") in ("url", "url_transparent"):
                info = dict(
                    ydl.extract_info(
                        info["url"], download=False, process=False, ie_key=info.get("ie_key")
                    )
                )
            yield from info.get("entries") or ()

    return extract
