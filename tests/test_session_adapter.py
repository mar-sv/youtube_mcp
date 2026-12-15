"""refresh and search_history through the MCP interface, backed by the real session
adapter driving a fake yt-dlp that replays recorded feed entries."""

import json
from collections.abc import Iterable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError
from yt_dlp.cookies import CookieLoadError
from yt_dlp.utils import DownloadError, ExtractorError

from tests.conftest import MakeServer
from tests.fakes import RICK, FakeDataApi, video
from youtube_mcp.session import FirefoxSession

RECORDED = Path(__file__).parent / "recorded"
INVALID_COOKIES = (
    "[youtube:tab] The provided YouTube account cookies are no longer valid. They have likely "
    "been rotated in the browser as a security measure."
)

LIKED_PAGE = "https://www.youtube.com/playlist?list=LL"
HOME_PAGE = "https://www.youtube.com/feed/recommended"


class FakeYtDlp:
    """Stands in for yt_dlp.YoutubeDL: ':ytfav' and ':ytrec' resolve to their feed
    pages, whose entries (`liked` and `home`) are replayed lazily, and the Youtube
    extractor answers internal API calls: `browse` by browseId or continuation token (by
    default the recorded Watch history pages), others with `api_response`. Optionally raises, logs a
    warning while paging or calling the API, or has cookies without a login
    (`authenticated=False`). `cookie_error` is raised where yt-dlp loads the cookies: when
    extracting a feed, or when initializing an extractor."""

    def __init__(
        self,
        error: Exception | None = None,
        warning: str | None = None,
        liked: Iterable[dict[str, Any]] = (),
        home: Iterable[dict[str, Any]] = (),
        authenticated: bool = True,
        api_response: Any = None,
        cookie_error: Exception | None = None,
        browse: dict[str, Any] | None = None,
    ):
        self.pages = {LIKED_PAGE: list(liked), HOME_PAGE: list(home)}
        self.api_response = api_response
        self.browse = recorded_history_pages() if browse is None else browse
        self.api_calls: list[tuple[str, dict[str, Any]]] = []
        self.api_contexts: list[dict[str, Any] | None] = []
        self.error = error
        self.cookie_error = cookie_error
        self.warning = warning
        self.params: dict[str, Any] = {}
        self.urls: list[str] = []
        self.ie_keys: list[str | None] = []
        self.authenticated = authenticated

    def __call__(self, params: dict[str, Any]) -> "FakeYtDlp":
        self.params = params
        return self

    def __enter__(self) -> "FakeYtDlp":
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def extract_info(self, url: str, download: bool, process: bool, ie_key: str | None = None):
        assert download is False and process is False
        self.urls.append(url)
        self.ie_keys.append(ie_key)
        if self.cookie_error:
            raise self.cookie_error
        if self.error:
            raise self.error
        if url == ":ytfav":
            return {"_type": "url", "url": LIKED_PAGE, "ie_key": "YoutubeTab"}
        if url == ":ytrec":
            return {"_type": "url", "url": HOME_PAGE, "ie_key": "YoutubeTab"}
        return {"_type": "playlist", "id": url, "entries": self._pages(self.pages[url])}

    def get_info_extractor(self, ie_key: str) -> "FakeExtractor":
        assert ie_key in ("Youtube", "YoutubeTab"), f"no yt-dlp extractor {ie_key!r}"
        return FakeExtractor(self, ie_key)

    def _pages(self, entries: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        if self.warning:
            self.params["logger"].warning(self.warning)
        yield from entries


class FakeExtractor:
    """Stands in for yt-dlp's Youtube and YoutubeTab extractors: whether the cookies hold a
    login, and (Youtube) internal API calls signed with the session cookies."""

    def __init__(self, ydl: FakeYtDlp, ie_key: str):
        self.ydl = ydl
        self.ie_key = ie_key
        self.is_authenticated = ydl.authenticated
        self.initialized = False

    def initialize(self) -> None:
        if self.ydl.cookie_error:
            raise self.ydl.cookie_error
        self.initialized = True

    def _call_api(
        self, ep: str, query: dict[str, Any], video_id: str, context: dict[str, Any] | None = None
    ) -> Any:
        assert self.ie_key == "Youtube"
        # yt-dlp only notices rotated cookies (the INVALID_COOKIES warning) once initialized.
        assert self.initialized, "yt-dlp extractors must be initialize()d before use"
        self.ydl.api_calls.append((ep, query))
        self.ydl.api_contexts.append(context)
        if self.ydl.error:
            raise self.ydl.error
        if self.ydl.warning:
            self.ydl.params["logger"].warning(self.ydl.warning)
        if ep == "browse":
            return self.ydl.browse.get(query.get("continuation") or query["browseId"])
        return self.ydl.api_response

    def _extract_context(self) -> dict[str, Any]:
        """yt-dlp's default context, which forces English and UTC."""
        return {"client": {"clientName": "WEB", "hl": "en", "timeZone": "UTC",
                           "utcOffsetMinutes": 0}}  # fmt: skip


def cookie_load_failure() -> DownloadError:
    """What yt-dlp raises when Firefox's cookie database can't be found: report_error wraps
    the CookieLoadError in a DownloadError."""
    try:
        try:
            raise FileNotFoundError("could not find firefox cookies database in 'C:\\Profiles'")
        except FileNotFoundError:
            raise CookieLoadError("failed to load cookies") from None
    except CookieLoadError as e:
        assert e.__traceback__ is not None
        return DownloadError(
            "ERROR: could not find firefox cookies database in 'C:\\Profiles'",
            (type(e), e, e.__traceback__),
        )


def recorded(name: str) -> Any:
    return json.loads((RECORDED / name).read_text(encoding="utf-8"))


PAGE_2_TOKEN = "HISTORY_PAGE_2_TOKEN"


def recorded_history_pages() -> dict[str, Any]:
    """The FEhistory first page and its continuation: see recorded/history_pages.NOTE.txt."""
    return {
        "FEhistory": recorded("history_page1.json"),
        PAGE_2_TOKEN: recorded("history_page2.json"),
    }


async def test_imports_recorded_history_feed(make_server: MakeServer):
    ytdlp = FakeYtDlp()
    now = datetime(2026, 12, 15, 15, 30, tzinfo=timezone(timedelta(hours=1)))  # captured
    session = FirefoxSession(ydl_class=ytdlp, now=lambda: now)

    async with Client(make_server(session_=session)) as c:
        result = await c.call_tool("refresh", {})
        rust = await c.call_tool("search_history", {"query": "gjengset"})
        short = await c.call_tool("search_history", {"query": "shortest"})
        music = await c.call_tool("search_history", {"query": "bohemian"})

    assert [ep for ep, _ in ytdlp.api_calls] == ["browse", "browse"]
    assert ytdlp.urls == [":ytfav", LIKED_PAGE]
    assert ytdlp.params["cookiesfrombrowser"] == ("firefox",)
    assert ytdlp.params["quiet"] is True
    assert result.structured_content == {
        "watch_history_added": 9,  # 10 entries, less the Music play
        "watch_history_total": 9,
        "liked_added": 0,
        "liked_removed": 0,
        "liked_total": 0,
    }
    assert rust.structured_content is not None
    assert rust.structured_content["items"] == [
        {
            "id": "8KkKuTCFvzI",
            "title": "Crust of Rust: async/await",
            "channel": "Jon Gjengset",
            "url": "https://www.youtube.com/watch?v=8KkKuTCFvzI",
            "watched_on": "2026-12-14",
            "watched_percent": 37,
        },
        {
            "id": "rQ55cwW6Kds",
            "title": "Rust for Rustaceans: interior mutability",
            "channel": "Jon Gjengset",
            "url": "https://www.youtube.com/watch?v=rQ55cwW6Kds",
            "watched_on": "2026-12-08",
            "watched_percent": 10,
        },
    ]
    assert short.structured_content is not None
    (item,) = short.structured_content["items"]
    assert item["url"] == "https://www.youtube.com/shorts/tPEE9ZwTmy0"
    assert item["channel"] == "Shortest Channel"
    assert music.structured_content is not None
    assert music.structured_content["items"] == []


async def test_imports_recorded_liked_videos_feed(make_server: MakeServer):
    ytdlp = FakeYtDlp(liked=recorded("liked_entries.json"))

    async with Client(make_server(session_=FirefoxSession(ydl_class=ytdlp))) as c:
        result = await c.call_tool("refresh", {})
        liked = await c.call_tool("get_liked", {})

    assert ytdlp.urls == [":ytfav", LIKED_PAGE]
    assert ytdlp.ie_keys[1] == "YoutubeTab"
    assert result.structured_content is not None
    assert result.structured_content["liked_added"] == 3
    assert liked.structured_content is not None
    # The third recorded like is a Short (/shorts/ URL): stored, but left out of get_liked.
    assert liked.structured_content["items"] == [
        {
            "id": "rQ55cwW6Kds",
            "title": "Rust for Rustaceans: interior mutability",
            "channel": "Jon Gjengset",
            "url": "https://www.youtube.com/watch?v=rQ55cwW6Kds",
        },
        {
            "id": "Ks-_Mh1QhMc",
            "title": "Your body language may shape who you are",
            "channel": "TED",
            "url": "https://www.youtube.com/watch?v=Ks-_Mh1QhMc",
        },
    ]


async def test_reads_recorded_home_feed(make_server: MakeServer):
    # home_entries.json is hand-written, not captured (see home_entries.NOTE.txt); the live
    # test checks the real feed has this shape.
    ytdlp = FakeYtDlp(home=recorded("home_entries.json"))
    data_api = FakeDataApi(
        [
            video("rQ55cwW6Kds", "Rust for Rustaceans: interior mutability", "Jon Gjengset", 5410),
            video("tPEE9ZwTmy0", "Shortest video on YouTube", "", 19),
            video("Ks-_Mh1QhMc", "Your body language may shape who you are", "TED", 1262),
        ]
    )

    async with Client(make_server(data_api, session_=FirefoxSession(ydl_class=ytdlp))) as c:
        found = await c.call_tool("get_home_feed", {"include_seen": True})

    assert ytdlp.urls == [":ytrec", HOME_PAGE]
    assert found.structured_content is not None
    # The Short (/shorts/ link) is left out unfetched; the playlist entry is not a video.
    assert [i["id"] for i in found.structured_content["items"]] == ["rQ55cwW6Kds", "Ks-_Mh1QhMc"]
    assert data_api.calls == [["rQ55cwW6Kds", "Ks-_Mh1QhMc"]]


async def test_logged_out_home_feed_becomes_open_firefox_hint(make_server: MakeServer):
    # yt-dlp serves ':ytrec' without a login (no "Login details are needed" error), as a
    # generic logged-out feed: the cookies without a login give the session away.
    ytdlp = FakeYtDlp(home=recorded("home_entries.json"), authenticated=False)

    async with Client(make_server(session_=FirefoxSession(ydl_class=ytdlp))) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("get_home_feed", {"include_seen": True})

    assert HOME_PAGE not in ytdlp.urls  # no feed fetched for a logged-out session


async def test_empty_home_feed_becomes_open_firefox_hint(make_server: MakeServer):
    ytdlp = FakeYtDlp(home=[])

    async with Client(make_server(session_=FirefoxSession(ydl_class=ytdlp))) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("get_home_feed", {"include_seen": True})


async def test_reads_cookies_from_the_configured_profile(make_server: MakeServer):
    ytdlp = FakeYtDlp()
    async with Client(make_server(session_=FirefoxSession("work", ydl_class=ytdlp))) as c:
        await c.call_tool("refresh", {})

    assert ytdlp.params["cookiesfrombrowser"] == ("firefox", "work")


@pytest.mark.parametrize(
    "error",
    [
        DownloadError(
            "ERROR: [youtube:history] :ythis: Login details are needed to download this "
            "content. Use --cookies-from-browser or --cookies for the authentication."
        ),
        ExtractorError("Sign in to confirm you're not a bot", expected=True),
    ],
)
async def test_session_errors_become_open_firefox_hint(make_server: MakeServer, error: Exception):
    session = FirefoxSession(ydl_class=FakeYtDlp(error=error))

    async with Client(make_server(session_=session)) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})


async def test_liked_feed_login_required_becomes_open_firefox_hint(make_server: MakeServer):
    error = DownloadError(
        "ERROR: [youtube:favorites] :ytfav: Login details are needed to download this "
        "content. Use --cookies-from-browser or --cookies for the authentication."
    )

    class LikedFails(FakeYtDlp):
        def extract_info(self, url: str, download: bool, process: bool, ie_key=None):
            if url == ":ytfav":
                raise error
            return super().extract_info(url, download, process, ie_key)

    ytdlp = LikedFails()
    async with Client(make_server(session_=FirefoxSession(ydl_class=ytdlp))) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})


async def test_cookies_rejected_by_youtube_become_open_firefox_hint(make_server: MakeServer):
    ytdlp = FakeYtDlp(warning=INVALID_COOKIES)

    async with Client(make_server(session_=FirefoxSession(ydl_class=ytdlp))) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})


@pytest.mark.parametrize(
    ("profile", "named", "error"),
    [
        ("work", "'work'", cookie_load_failure()),
        (None, "the default Firefox profile", cookie_load_failure()),
        (None, "the default Firefox profile", CookieLoadError("failed to load cookies")),
    ],
)
async def test_unreadable_cookies_name_the_profile_variable(
    make_server: MakeServer, profile: str | None, named: str, error: Exception
):
    ytdlp = FakeYtDlp(cookie_error=error)
    session = FirefoxSession(profile, ydl_class=ytdlp)

    async with Client(make_server(session_=session)) as c:
        with pytest.raises(ToolError) as raised:
            await c.call_tool("refresh", {})
        found = await c.call_tool("search_history", {"query": "x"})

    assert "YOUTUBE_MCP_FIREFOX_PROFILE" in str(raised.value)
    assert named in str(raised.value)
    assert found.structured_content is not None
    assert "YOUTUBE_MCP_FIREFOX_PROFILE" in found.structured_content["notice"]


async def test_other_yt_dlp_errors_are_masked(make_server: MakeServer):
    ytdlp = FakeYtDlp(error=DownloadError("ERROR: HTTP Error 500: secret"))

    async with Client(make_server(session_=FirefoxSession(ydl_class=ytdlp))) as c:
        with pytest.raises(ToolError) as raised:
            await c.call_tool("refresh", {})

    assert "secret" not in str(raised.value)
    assert "Firefox" not in str(raised.value)


SOURCE = "dQw4w9WgXcQ"
UP_NEXT_VIDEOS = ["iI2OLsmO8n0", "bDCMDP-j0e8", "7TnayC0imNQ"]
SHORT = "Sh0rtVid001"


def recorded_up_next(logged_out: bool = False) -> dict[str, Any]:
    """The recorded `next` response. Captured logged out, then hand-edited (loggedOut set
    false, synthetic Shorts shelf with SHORT): see recorded/up_next_response.NOTE.txt."""
    response = json.loads((RECORDED / "up_next_response.json").read_text(encoding="utf-8"))
    response["responseContext"]["mainAppWebResponseContext"]["loggedOut"] = logged_out
    return response


def up_next_api() -> FakeDataApi:
    """Knows every recorded Up next video, the source, and a fallback search result."""
    videos = [RICK, *(video(i) for i in UP_NEXT_VIDEOS), video(SHORT, duration=300)]
    return FakeDataApi(
        [*videos, video("fallback001")],
        results={f"{RICK.title} {RICK.channel}": ["fallback001"]},
    )


async def call_up_next(ytdlp: FakeYtDlp, make_server: MakeServer, **args) -> dict[str, Any]:
    session = FirefoxSession(ydl_class=ytdlp)
    async with Client(make_server(up_next_api(), session_=session)) as c:
        result = await c.call_tool("get_up_next", {"video": SOURCE, "include_seen": True, **args})
    assert result.structured_content is not None
    return result.structured_content


async def test_reads_recorded_up_next_response(make_server: MakeServer):
    ytdlp = FakeYtDlp(api_response=recorded_up_next())

    default = await call_up_next(ytdlp, make_server)
    with_shorts = await call_up_next(ytdlp, make_server, include_shorts=True)

    assert ytdlp.api_calls[0] == ("next", {"videoId": SOURCE})
    assert ytdlp.params["cookiesfrombrowser"] == ("firefox",)
    assert [i["id"] for i in default["items"]] == UP_NEXT_VIDEOS
    assert default["fallback"] is None
    # The Short is 300s long by its details, but linked as /shorts/ in Up next.
    assert [i["id"] for i in with_shorts["items"]] == [
        *UP_NEXT_VIDEOS[:2],
        SHORT,
        UP_NEXT_VIDEOS[2],
    ]


@pytest.mark.parametrize(
    "ytdlp",
    [
        FakeYtDlp(api_response={"responseContext": {}}),
        FakeYtDlp(api_response=None),
        FakeYtDlp(api_response={"contents": {"twoColumnWatchNextResults": "changed"}}),
        FakeYtDlp(error=ExtractorError("HTTP Error 500: secret")),
    ],
)
async def test_failing_or_unreadable_up_next_falls_back_to_search(
    make_server: MakeServer, ytdlp: FakeYtDlp
):
    result = await call_up_next(ytdlp, make_server)

    assert [i["id"] for i in result["items"]] == ["fallback001"]
    assert result["fallback"]
    assert result["notice"] is None


@pytest.mark.parametrize(
    "ytdlp",
    [
        # No login in the cookies: caught before calling the endpoint.
        FakeYtDlp(api_response=recorded_up_next(), authenticated=False),
        # Login cookies, but YouTube answers as to a logged-out visitor.
        FakeYtDlp(api_response=recorded_up_next(logged_out=True)),
        # Rotated cookies: yt-dlp warns (once the extractor is initialized) and answers anyway.
        FakeYtDlp(api_response=recorded_up_next(), warning=INVALID_COOKIES),
        FakeYtDlp(error=ExtractorError("Sign in to confirm you're not a bot", expected=True)),
    ],
    ids=["no-login", "logged-out-answer", "cookies-rotated", "sign-in-error"],
)
async def test_logged_out_up_next_falls_back_with_open_firefox_notice(
    make_server: MakeServer, ytdlp: FakeYtDlp
):
    result = await call_up_next(ytdlp, make_server)

    assert [i["id"] for i in result["items"]] == ["fallback001"]
    assert "open Firefox and visit YouTube" in result["notice"]


async def test_logged_out_up_next_does_not_call_the_endpoint(make_server: MakeServer):
    ytdlp = FakeYtDlp(api_response=recorded_up_next(), authenticated=False)

    await call_up_next(ytdlp, make_server)

    assert ytdlp.api_calls == []


async def test_unreadable_cookies_for_up_next_name_the_profile_variable(make_server: MakeServer):
    ytdlp = FakeYtDlp(cookie_error=cookie_load_failure())

    result = await call_up_next(ytdlp, make_server)

    assert [i["id"] for i in result["items"]] == ["fallback001"]
    assert "YOUTUBE_MCP_FIREFOX_PROFILE" in result["notice"]
    assert ytdlp.api_calls == []
