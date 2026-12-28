"""YouTube session adapter (cookies from a Firefox profile, see ADR 0001)."""

import logging
import re
from collections.abc import Callable, Generator, Iterator
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import BaseModel
from yt_dlp import YoutubeDL
from yt_dlp.cookies import CookieLoadError
from yt_dlp.utils import ExtractorError, YoutubeDLError

from youtube_mcp.shorts import is_short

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
    short: bool
    watch_day: date | None = None
    """The Watch day of a Watch history entry; None when unknown, and for other feeds."""
    watched_percent: int | None = None
    """Where the user's last watch stopped, as YouTube's progress bar shows it (0-100);
    None when the entry shows no bar (Shorts), and for other feeds."""


class UpNextEntry(BaseModel):
    """One video in a video's Up next list."""

    id: str
    short: bool
    """Linked as a /shorts/ URL, so a Short whatever its duration."""


class UpNextUnavailable(Exception):
    """YouTube's internal Up next endpoint failed or answered in a shape we can't read."""


class SessionUnavailable(Exception):
    """The YouTube session can't be used; the message says how to fix it."""


class SessionExpired(SessionUnavailable):
    """The logged-in YouTube session in Firefox is missing or has expired."""

    def __init__(self) -> None:
        super().__init__(
            "Your YouTube session in Firefox is missing or has expired: "
            "open Firefox and visit YouTube (log in if asked), then try again."
        )


class HistoryUnreadable(SessionUnavailable):
    """YouTube's Watch history page loaded, but in a layout the parser can't read."""

    def __init__(self) -> None:
        super().__init__(
            "Your YouTube Watch history could not be read: YouTube has likely changed the "
            "page's layout, and youtube_mcp needs an update to read it again."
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
        """The Watch history feed, newest first, fetched lazily page by page. Empty when
        the Watch history is cleared or paused.

        Raises SessionUnavailable when the session can't be used, including a logged-out
        answer: callers don't infer that from an empty feed.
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

    def up_next(self, video_id: str) -> list[UpNextEntry]:
        """YouTube's personalised Up next list for a video, best first.

        Raises SessionUnavailable when the session can't be used (no YouTube login in the
        cookies, or a logged-out answer), and UpNextUnavailable when the endpoint fails or
        can't be read. Other exceptions (bugs, or a yt-dlp change outside YoutubeDLError)
        may escape; callers that fall back should catch broadly.
        """
        ...


_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_AUTH_ERROR = re.compile(r"log ?in|sign in|cookies|authenticat", re.IGNORECASE)
_COOKIES_REJECTED = "cookies are no longer valid"


class FirefoxSession:
    """Real session adapter: yt-dlp with cookies from a Firefox profile.

    `profile` is a Firefox profile name or path (YOUTUBE_MCP_FIREFOX_PROFILE); None means the
    default profile. Tests pass a fake `ydl_class` in place of yt_dlp.YoutubeDL, and `now`,
    the current local time (timezone-aware), which resolves Watch days.
    """

    def __init__(
        self,
        profile: str | None = None,
        *,
        ydl_class: Callable[..., Any] = YoutubeDL,
        now: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    ):
        self._profile = profile
        self._ydl_class = ydl_class
        self._now = now

    def watch_history(self) -> Generator[HistoryEntry]:
        # Read from the internal browse endpoint, not yt-dlp's ':ythis' (ADR 0002).
        try:
            yield from self._history()
        except YoutubeDLError as e:
            self._raise_if_session_error(e)
            raise

    def _history(self) -> Iterator[HistoryEntry]:
        logger = _YtDlpLogger()
        with self._ydl_class(self._params(logger)) as ydl:
            youtube: Any = ydl.get_info_extractor("Youtube")
            youtube.initialize()
            if not youtube.is_authenticated:
                raise SessionExpired()
            query: dict[str, Any] = {"browseId": "FEhistory"}
            day: date | None = None
            seen_tokens: set[str] = set()
            while True:
                # Per page: a long read can cross midnight, which moves "Today".
                zone, offset_minutes, today = request_zone(self._now())
                context = youtube._extract_context()
                # yt-dlp forces UTC; ask for local days instead, with English day headers.
                context["client"].update(
                    {"hl": "en", "timeZone": zone, "utcOffsetMinutes": offset_minutes}
                )
                response = youtube._call_api("browse", query, "FEhistory", context=context)
                logger.raise_if_cookies_rejected()
                history_page = _history_page(response, today, day)
                yield from history_page.entries
                token = history_page.continuation
                if not token or token in seen_tokens:
                    return
                seen_tokens.add(token)
                day = history_page.last_day
                query = {"continuation": token}

    def liked_videos(self) -> Iterator[HistoryEntry]:
        return self._entries(":ytfav")

    def home_feed(self) -> Generator[HistoryEntry]:
        # yt-dlp serves ':ytrec' without a login, as a generic logged-out feed.
        return self._entries(":ytrec", check_login=True)

    def up_next(self, video_id: str) -> list[UpNextEntry]:
        try:
            logger = _YtDlpLogger()
            with self._ydl_class(self._params(logger)) as ydl:
                # yt-dlp's Youtube extractor signs internal API calls with the session cookies.
                youtube: Any = ydl.get_info_extractor("Youtube")
                # Sets PREF (hl/tz) like the other feeds and arms yt-dlp's rotated-cookies check.
                youtube.initialize()
                # yt-dlp's login test: LOGIN_INFO and a SAPISID cookie for youtube.com.
                if not youtube.is_authenticated:
                    raise SessionExpired()
                response = youtube._call_api("next", {"videoId": video_id}, video_id)
            logger.raise_if_cookies_rejected()
        except YoutubeDLError as e:
            self._raise_if_session_error(e)
            raise UpNextUnavailable(f"The Up next request failed: {e}") from e
        return _up_next_entries(response)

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
            self._raise_if_session_error(e)
            raise

    def _raise_if_session_error(self, error: YoutubeDLError) -> None:
        """Raise the SessionUnavailable that `error` means, if any."""
        if _caused_by_cookie_loading(error):
            raise CookiesUnavailable(self._profile) from error
        if _AUTH_ERROR.search(str(error)):
            raise SessionExpired() from error

    def _params(self, logger: "_YtDlpLogger") -> "_Params":
        return {
            "quiet": True,
            "noprogress": True,
            "logger": logger,
            "extract_flat": "in_playlist",
            "cookiesfrombrowser": ("firefox", self._profile) if self._profile else ("firefox",),
        }

    def _feed(self, feed: str, check_login: bool) -> Iterator[dict[str, Any]]:
        """The flat entries of a yt-dlp feed keyword such as ':ytfav', fetched lazily."""
        logger = _YtDlpLogger()
        with self._ydl_class(self._params(logger)) as ydl:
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


def _up_next_entries(response: Any) -> list[UpNextEntry]:
    """The videos in an internal `next` endpoint response, best first.

    Raises SessionExpired when YouTube answered as to a logged-out visitor (not
    personalised), and UpNextUnavailable when the response has no readable Up next.
    """
    context = _get(response, "responseContext", "mainAppWebResponseContext")
    if isinstance(context, dict) and context.get("loggedOut"):
        raise SessionExpired()
    results = _get(
        response, "contents", "twoColumnWatchNextResults", "secondaryResults", "secondaryResults",
        "results",
    )  # fmt: skip
    if not isinstance(results, list):
        raise UpNextUnavailable("The Up next response has no results list.")
    entries: dict[str, UpNextEntry] = {}
    for found in _videos_in(results):
        entries.setdefault(found.id, found)
    if not entries:
        raise UpNextUnavailable("The Up next response lists no videos.")
    return list(entries.values())


def _videos_in(node: Any) -> Iterator[UpNextEntry]:
    """Videos rendered anywhere in `node`, in order: video lockups (current layout),
    compact video renderers (older layout) and Shorts (shelf items, linked as /shorts/)."""
    if isinstance(node, list):
        for item in node:
            yield from _videos_in(item)
        return
    if not isinstance(node, dict):
        return
    for key, value in node.items():
        if not isinstance(value, dict):
            yield from _videos_in(value)
            continue
        if key == "lockupViewModel":
            if value.get("contentType") == "LOCKUP_CONTENT_TYPE_VIDEO":
                command = _get(value, "rendererContext", "commandContext", "onTap",
                               "innertubeCommand")  # fmt: skip
                yield from _video(value.get("contentId"), short=_is_shorts_command(command))
        elif key == "compactVideoRenderer":
            yield from _video(value.get("videoId"), short=False)
        elif key == "shortsLockupViewModel":
            command = _get(value, "onTap", "innertubeCommand")
            yield from _video(_get(command, "reelWatchEndpoint", "videoId"), short=True)
        elif key == "reelItemRenderer":
            yield from _video(value.get("videoId"), short=True)
        else:
            yield from _videos_in(value)


def _video(video_id: Any, *, short: bool) -> Iterator[UpNextEntry]:
    if isinstance(video_id, str) and _ID.fullmatch(video_id):
        yield UpNextEntry(id=video_id, short=short)


def _is_shorts_command(command: Any) -> bool:
    url = _get(command, "commandMetadata", "webCommandMetadata", "url")
    return _get(command, "reelWatchEndpoint") is not None or (
        isinstance(url, str) and url.startswith("/shorts/")
    )


def request_zone(now: datetime) -> tuple[str, int, date]:
    """The timezone to request the Watch history in, its UTC offset in minutes, and today
    there. YouTube files the history by the IANA `timeZone` (it ignores utcOffsetMinutes),
    and Python can't name the local zone portably, so a whole-hour local offset is sent as
    its fixed-offset zone ("Etc/GMT-1" is UTC+1). Other offsets fall back to UTC days."""
    offset = now.utcoffset() or timedelta()
    hours, rest = divmod(offset, timedelta(hours=1))
    if rest or not -12 <= hours <= 14:
        return "UTC", 0, now.astimezone(UTC).date()
    return ("UTC" if hours == 0 else f"Etc/GMT{-hours:+d}"), hours * 60, now.date()


def day_zone(now: datetime) -> tzinfo:
    """The zone the server files Watch days in at `now` (any timezone): the local zone with
    a whole-hour UTC offset, else UTC (`request_zone`). Offers of Suggestions are counted
    by day in it too."""
    _, minutes, _ = request_zone(now.astimezone())
    return timezone(timedelta(minutes=minutes))


class _HistoryPage(BaseModel):
    entries: list[HistoryEntry]
    continuation: str | None
    last_day: date | None
    """The Watch day of the page's last section, for a next page that continues it."""


def _history_page(response: Any, today: date, day: date | None) -> _HistoryPage:
    """The entries and continuation token of an FEhistory page (first or continuation).

    `day` is the Watch day a headerless first section continues. Raises SessionExpired for
    a logged-out answer, and HistoryUnreadable when the page has neither an entry nor a
    continuation, unless it shows the empty-state message (an empty or paused Watch
    history).
    """
    context = _get(response, "responseContext", "mainAppWebResponseContext")
    if isinstance(context, dict) and context.get("loggedOut"):
        raise SessionExpired()
    items = _get(
        _get(response, "contents", "twoColumnBrowseResultsRenderer", "tabs"), 0, "tabRenderer",
        "content", "sectionListRenderer", "contents",
    )  # fmt: skip
    if items is None:
        actions = _get(response, "onResponseReceivedActions")
        items = [
            item
            for action in (actions if isinstance(actions, list) else [])
            for item in _get(action, "appendContinuationItemsAction", "continuationItems") or []
        ]
    entries: list[HistoryEntry] = []
    continuation: str | None = None
    message = False
    for item in items if isinstance(items, list) else []:
        token = _get(item, "continuationItemRenderer", "continuationEndpoint",
                     "continuationCommand", "token")  # fmt: skip
        if isinstance(token, str) and token:
            continuation = token
        section = _get(item, "itemSectionRenderer")
        if not isinstance(section, dict):
            continue
        header = _get(section, "header", "itemSectionHeaderRenderer", "title")
        if header is not None:
            day = watch_day(_text(header), today)
        for video in _history_videos(section.get("contents")):
            entries.append(video.model_copy(update={"watch_day": day}))
        contents = section.get("contents")
        message = message or any(
            _get(c, "messageRenderer", "style", "value") == "RENDER_STYLE_EMPTY_STATE"
            for c in (contents if isinstance(contents, list) else [])
        )
    if not entries and not continuation and not message:
        raise HistoryUnreadable()
    return _HistoryPage(entries=entries, continuation=continuation, last_day=day)


def _history_videos(items: Any) -> Iterator[HistoryEntry]:
    """The videos in a Watch history day section, in order: video lockups and Shorts
    (shortsLockupViewModel, anywhere in the section, e.g. in a Shorts shelf)."""
    if isinstance(items, list):
        for item in items:
            yield from _history_videos(item)
        return
    if not isinstance(items, dict):
        return
    for key, value in items.items():
        if key == "lockupViewModel" and isinstance(value, dict):
            if entry := _lockup_entry(value):
                yield entry
        elif key == "shortsLockupViewModel" and isinstance(value, dict):
            if entry := _shorts_entry(value):
                yield entry
        else:
            yield from _history_videos(value)


_VIDEO_LOCKUPS = ("LOCKUP_CONTENT_TYPE_VIDEO", "LOCKUP_CONTENT_TYPE_SHORT")


def _lockup_entry(lockup: dict[str, Any]) -> HistoryEntry | None:
    video_id = lockup.get("contentId")
    content_type = lockup.get("contentType")
    if content_type not in _VIDEO_LOCKUPS or not (
        isinstance(video_id, str) and _ID.fullmatch(video_id)
    ):
        return None
    command = _get(lockup, "rendererContext", "commandContext", "onTap", "innertubeCommand")
    short = content_type == "LOCKUP_CONTENT_TYPE_SHORT" or _is_shorts_command(command)
    meta = _get(lockup, "metadata", "lockupMetadataViewModel")
    rows = _get(meta, "metadata", "contentMetadataViewModel", "metadataRows")
    channel = _text(_get(_get(_get(rows, 0, "metadataParts"), 0), "text"))
    return _entry(
        video_id,
        title=_text(_get(meta, "title")),
        channel=channel,
        duration_seconds=_duration(lockup.get("contentImage")),
        short=short,
    ).model_copy(update={"watched_percent": _progress(lockup.get("contentImage"))})


def _shorts_entry(lockup: dict[str, Any]) -> HistoryEntry | None:
    video_id = _get(lockup, "onTap", "innertubeCommand", "reelWatchEndpoint", "videoId")
    if not (isinstance(video_id, str) and _ID.fullmatch(video_id)):
        return None
    title = _text(_get(lockup, "overlayMetadata", "primaryText"))
    # Shorts shelf items don't name their channel.
    return _entry(video_id, title=title, channel="", duration_seconds=None, short=True)


def _entry(
    video_id: str, *, title: str, channel: str, duration_seconds: int | None, short: bool
) -> HistoryEntry:
    path = f"shorts/{video_id}" if short else f"watch?v={video_id}"
    url = f"https://www.youtube.com/{path}"
    return HistoryEntry(
        id=video_id,
        title=title,
        channel=channel,
        url=url,
        duration_seconds=duration_seconds,
        music_play=is_music_play(channel, url),
        short=short or is_short(url, duration_seconds),
    )


def _progress(node: Any) -> int | None:
    """The startPercent (0-100) of the first progress bar found in `node`."""
    if isinstance(node, list):
        for item in node:
            if (found := _progress(item)) is not None:
                return found
        return None
    if not isinstance(node, dict):
        return None
    percent = _get(node, "thumbnailOverlayProgressBarViewModel", "startPercent")
    if isinstance(percent, int | float) and not isinstance(percent, bool):
        return max(0, min(100, round(percent)))
    return _progress(list(node.values()))


_DURATION = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})")


def _duration(node: Any) -> int | None:
    """Seconds of the first duration badge ("1:02:03", "4:13") found in `node`."""
    if isinstance(node, list):
        for item in node:
            if (found := _duration(item)) is not None:
                return found
        return None
    if not isinstance(node, dict):
        return None
    badge = _get(node, "thumbnailBadgeViewModel", "text")
    if isinstance(badge, str) and (m := _DURATION.fullmatch(badge.strip())):
        hours, minutes, seconds = (int(g or 0) for g in m.groups())
        return hours * 3600 + minutes * 60 + seconds
    return _duration(list(node.values()))


_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_log = logging.getLogger(__name__)


def watch_day(header: str, today: date) -> date | None:
    """The Watch day a Watch history day header ("Today", "Monday", "Dec 8",
    "Dec 8, 2024") names, read in English against local `today`; None, with a warning,
    for any other header."""
    text = header.strip()
    lower = text.lower()
    if lower == "today":
        return today
    if lower == "yesterday":
        return today - timedelta(days=1)
    if lower in _WEEKDAYS:
        # The latest past day with that name: today's own name means a week ago.
        back = (today.weekday() - _WEEKDAYS.index(lower) - 1) % 7 + 1
        return today - timedelta(days=back)
    for fmt in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    for fmt in ("%b %d", "%B %d"):
        try:
            # Parsed with a year, as a bare "Feb 29" fails in strptime's default 1900.
            month_day = datetime.strptime(f"{text} 2000", f"{fmt} %Y").date()
        except ValueError:
            continue
        for year in (today.year, today.year - 1):
            try:
                day = month_day.replace(year=year)
            except ValueError:
                continue
            if day <= today:
                return day
        break
    _log.warning("Unrecognised Watch history day header %r: no Watch day", header)
    return None


def _text(node: Any) -> str:
    """The text of a YouTube text node: {"content"}, {"simpleText"} or {"runs": [...]}."""
    if isinstance(node, str):
        return node
    if not isinstance(node, dict):
        return ""
    for key in ("content", "simpleText"):
        if isinstance(node.get(key), str):
            return node[key]
    runs = node.get("runs")
    if isinstance(runs, list):
        return "".join(r.get("text", "") for r in runs if isinstance(r, dict))
    return ""


def _get(node: Any, *path: str | int) -> Any:
    """`node[path[0]][path[1]]...`, or None where the path doesn't exist. Integer keys
    index lists."""
    for key in path:
        if isinstance(key, int):
            if not isinstance(node, list) or not -len(node) <= key < len(node):
                return None
            node = node[key]
        elif isinstance(node, dict):
            node = node.get(key)
        else:
            return None
    return node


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
    duration_seconds = int(duration) if duration is not None else None
    return HistoryEntry(
        id=video_id,
        title=raw.get("title") or "",
        channel=channel,
        url=url,
        duration_seconds=duration_seconds,
        music_play=is_music_play(channel, url),
        short=is_short(url, duration_seconds),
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
