"""YouTube session adapter (cookies from a Firefox profile, see ADR 0001)."""

import logging
import re
from collections.abc import Callable, Generator, Iterator
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel
from yt_dlp import YoutubeDL
from yt_dlp.cookies import CookieLoadError
from yt_dlp.utils import ExtractorError, YoutubeDLError

if TYPE_CHECKING:
    from yt_dlp import _Params


class HistoryEntry(BaseModel):
    """One entry of a session feed: the Watch history or the Liked videos."""

    id: str
    title: str
    channel: str
    url: str
    duration_seconds: int | None
    music_play: bool


class SessionUnavailable(Exception):
    """The YouTube session can't be used; the message says how to fix it."""


class SessionExpired(SessionUnavailable):
    """The logged-in YouTube session in Firefox is missing or has expired."""

    def __init__(self) -> None:
        super().__init__(
            "Your YouTube session in Firefox is missing or has expired: "
            "open Firefox and visit YouTube (log in if asked), then try again."
        )


class CookiesUnavailable(SessionUnavailable):
    """Firefox's cookies could not be read at all (no Firefox, or no such profile)."""

    def __init__(self, profile: str | None) -> None:
        where = f"profile {profile!r}" if profile else "the default Firefox profile"
        super().__init__(
            f"Could not read YouTube cookies from {where}. Check that Firefox is installed and "
            "has been opened at least once, and that YOUTUBE_MCP_FIREFOX_PROFILE (in the "
            "server's env) is unset or names a profile listed in Firefox's about:profiles."
        )


class YouTubeSession(Protocol):
    """Reads personal data from the user's logged-in YouTube session."""

    def watch_history(self) -> Iterator[HistoryEntry]:
        """The Watch history feed, newest first, fetched lazily page by page.

        Raises SessionUnavailable when the session can't be used.
        """
        ...

    def liked_videos(self) -> Iterator[HistoryEntry]:
        """The Liked videos feed, most recently liked first, fetched lazily page by page.

        Raises SessionUnavailable when the session can't be used.
        """
        ...

    def home_feed(self) -> Generator[HistoryEntry]:
        """The user's YouTube home feed, top first, fetched lazily page by page.

        Raises SessionUnavailable when the session can't be used.
        """
        ...


_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_AUTH_ERROR = re.compile(r"log ?in|sign in|cookies|authenticat", re.IGNORECASE)
_COOKIES_REJECTED = "cookies are no longer valid"


class FirefoxSession:
    """Real session adapter: yt-dlp with cookies from a Firefox profile.

    `profile` is a Firefox profile name or path (YOUTUBE_MCP_FIREFOX_PROFILE); None means the
    default profile. Tests pass a fake `ydl_class` in place of yt_dlp.YoutubeDL.
    """

    def __init__(self, profile: str | None = None, *, ydl_class: Callable[..., Any] = YoutubeDL):
        self._profile = profile
        self._ydl_class = ydl_class

    def watch_history(self) -> Iterator[HistoryEntry]:
        return self._entries(":ythis")

    def liked_videos(self) -> Iterator[HistoryEntry]:
        return self._entries(":ytfav")

    def home_feed(self) -> Generator[HistoryEntry]:
        # yt-dlp serves ':ytrec' without a login, as a generic logged-out feed.
        return self._entries(":ytrec", check_login=True)

    def _entries(self, feed: str, *, check_login: bool = False) -> Generator[HistoryEntry]:
        """Video entries of a feed keyword, with yt-dlp errors mapped to SessionUnavailable.

        `check_login` raises SessionExpired up front when the cookies hold no YouTube login,
        for feeds that yt-dlp would otherwise fetch logged out.
        """
        try:
            for raw in self._feed(feed, check_login):
                if entry := _history_entry(raw):
                    yield entry
        except YoutubeDLError as e:
            if _caused_by_cookie_loading(e):
                raise CookiesUnavailable(self._profile) from e
            if _AUTH_ERROR.search(str(e)):
                raise SessionExpired() from e
            raise

    def _feed(self, feed: str, check_login: bool) -> Iterator[dict[str, Any]]:
        """The flat entries of a yt-dlp feed keyword such as ':ythis', fetched lazily."""
        logger = _YtDlpLogger()
        params: _Params = {
            "quiet": True,
            "noprogress": True,
            "logger": logger,
            "extract_flat": "in_playlist",
            "cookiesfrombrowser": ("firefox", self._profile) if self._profile else ("firefox",),
        }
        with self._ydl_class(params) as ydl:
            # yt-dlp's login test: LOGIN_INFO and a SAPISID cookie for youtube.com.
            if check_login and not ydl.get_info_extractor("YoutubeTab").is_authenticated:
                raise SessionExpired()
            info: dict[str, Any] = dict(ydl.extract_info(feed, download=False, process=False))
            # Feed keywords resolve to a url result for the feed page; follow it without
            # processing, so the entries stay a lazy page-by-page generator.
            while info.get("_type") in ("url", "url_transparent"):
                info = dict(
                    ydl.extract_info(
                        info["url"], download=False, process=False, ie_key=info.get("ie_key")
                    )
                )
            for entry in info.get("entries") or ():
                logger.raise_if_cookies_rejected()
                yield entry
            # YouTube may reject rotated cookies with only a warning and an empty feed.
            logger.raise_if_cookies_rejected()


def _caused_by_cookie_loading(error: BaseException) -> bool:
    """Whether yt-dlp failed to read Firefox's cookies. yt-dlp usually reports that as a
    DownloadError whose exc_info holds the CookieLoadError."""
    seen: set[int] = set()
    todo: list[BaseException | None] = [error]
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        if isinstance(e, CookieLoadError):
            return True
        seen.add(id(e))
        exc_info = getattr(e, "exc_info", None)
        todo += [e.__cause__, e.__context__, exc_info[1] if exc_info else None]
    return False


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
        music_play=is_music_play(channel, url),
    )


def is_music_play(channel: str, url: str) -> bool:
    """Whether a feed entry is a Music play, judged by its channel and URL."""
    # Auto-generated "Artist - Topic" channels carry YouTube Music tracks.
    return channel.endswith(" - Topic") or "music.youtube.com" in url


class _YtDlpLogger:
    """Routes yt-dlp output to logging (stderr; stdout is MCP's) and notices when YouTube
    rejects the cookies, which yt-dlp reports only as a warning."""

    _log = logging.getLogger("youtube_mcp.yt_dlp")

    def __init__(self, ydl: object = None) -> None:  # signature required by yt-dlp's stubs
        self.cookies_rejected = False

    def raise_if_cookies_rejected(self) -> None:
        if self.cookies_rejected:
            raise ExtractorError("YouTube rejected the account cookies", expected=True)

    def debug(self, message: str) -> None:
        self._log.debug(message)

    def info(self, message: str) -> None:
        self._log.info(message)

    def warning(self, message: str, *, once: bool = False, only_once: bool = False) -> None:
        if _COOKIES_REJECTED in message:
            self.cookies_rejected = True
        self._log.warning(message)

    def error(self, message: str) -> None:
        self._log.error(message)

    def stdout(self, message: str) -> None:
        self._log.debug(message)

    def stderr(self, message: str) -> None:
        self._log.debug(message)
