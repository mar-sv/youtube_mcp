"""refresh and search_history through the MCP interface, backed by the real session
adapter driving a fake yt-dlp that replays recorded feed entries."""

import json
from collections.abc import Iterable, Iterator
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

HISTORY_PAGE = "https://www.youtube.com/feed/history"
LIKED_PAGE = "https://www.youtube.com/playlist?list=LL"


class FakeYtDlp:
    """Stands in for yt_dlp.YoutubeDL: ':ythis' and ':ytfav' resolve to their feed pages,
    whose entries (`entries` and `liked`) are replayed lazily, and the Youtube extractor
    answers internal API calls with `api_response`. Optionally raises, or logs a warning
    while paging or calling the API."""

    def __init__(
        self,
        entries: Iterable[dict[str, Any]] = (),
        error: Exception | None = None,
        warning: str | None = None,
        liked: Iterable[dict[str, Any]] = (),
        api_response: Any = None,
    ):
        self.pages = {HISTORY_PAGE: list(entries), LIKED_PAGE: list(liked)}
        self.api_response = api_response
        self.api_calls: list[tuple[str, dict[str, Any]]] = []
        self.error = error
        self.warning = warning
        self.params: dict[str, Any] = {}
        self.urls: list[str] = []
        self.ie_keys: list[str | None] = []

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
        if self.error:
            raise self.error
        if url == ":ythis":
            return {"_type": "url", "url": HISTORY_PAGE}
        if url == ":ytfav":
            return {"_type": "url", "url": LIKED_PAGE, "ie_key": "YoutubeTab"}
        return {"_type": "playlist", "id": url, "entries": self._pages(self.pages[url])}

    def get_info_extractor(self, ie_key: str) -> "FakeYoutubeIE":
        assert ie_key == "Youtube"
        return FakeYoutubeIE(self)

    def _pages(self, entries: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        if self.warning:
            self.params["logger"].warning(self.warning)
        yield from entries


class FakeYoutubeIE:
    """Stands in for yt-dlp's Youtube extractor, whose _call_api signs internal API calls
    with the session cookies."""

    def __init__(self, ydl: FakeYtDlp):
        self.ydl = ydl

    def _call_api(self, ep: str, query: dict[str, Any], video_id: str) -> Any:
        self.ydl.api_calls.append((ep, query))
        if self.ydl.error:
            raise self.ydl.error
        if self.ydl.warning:
            self.ydl.params["logger"].warning(self.ydl.warning)
        return self.ydl.api_response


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


def recorded(name: str) -> list[dict[str, Any]]:
    return json.loads((RECORDED / name).read_text(encoding="utf-8"))


async def test_imports_recorded_history_feed(make_server: MakeServer):
    ytdlp = FakeYtDlp(recorded("history_entries.json"))
    session = FirefoxSession(ydl_class=ytdlp)

    async with Client(make_server(session_=session)) as c:
        result = await c.call_tool("refresh", {})
        rust = await c.call_tool("search_history", {"query": "gjengset"})
        short = await c.call_tool("search_history", {"query": "shortest"})
        music = await c.call_tool("search_history", {"query": "bohemian"})

    assert ytdlp.urls == [":ythis", HISTORY_PAGE, ":ytfav", LIKED_PAGE]
    assert ytdlp.params["cookiesfrombrowser"] == ("firefox",)
    assert ytdlp.params["quiet"] is True
    assert result.structured_content == {
        "watch_history_added": 3,
        "watch_history_total": 3,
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
            "watched_at": "2026-01-01T00:00:00Z",
        }
    ]
    assert short.structured_content is not None
    (item,) = short.structured_content["items"]
    assert item["url"] == "https://www.youtube.com/shorts/tPEE9ZwTmy0"
    assert item["channel"] == ""
    assert music.structured_content is not None
    assert music.structured_content["items"] == []


async def test_imports_recorded_liked_videos_feed(make_server: MakeServer):
    ytdlp = FakeYtDlp(liked=recorded("liked_entries.json"))

    async with Client(make_server(session_=FirefoxSession(ydl_class=ytdlp))) as c:
        result = await c.call_tool("refresh", {})
        liked = await c.call_tool("get_liked", {})

    assert ytdlp.urls[2:] == [":ytfav", LIKED_PAGE]
    assert ytdlp.ie_keys[3] == "YoutubeTab"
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

    ytdlp = LikedFails(recorded("history_entries.json"))
    async with Client(make_server(session_=FirefoxSession(ydl_class=ytdlp))) as c:
        with pytest.raises(ToolError, match="open Firefox and visit YouTube"):
            await c.call_tool("refresh", {})


async def test_cookies_rejected_by_youtube_become_open_firefox_hint(make_server: MakeServer):
    ytdlp = FakeYtDlp(recorded("history_entries.json"), warning=INVALID_COOKIES)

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
    ytdlp = FakeYtDlp(error=error)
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
        FakeYtDlp(api_response=recorded_up_next(logged_out=True)),
        FakeYtDlp(api_response=recorded_up_next(), warning=INVALID_COOKIES),
        FakeYtDlp(error=ExtractorError("Sign in to confirm you're not a bot", expected=True)),
    ],
)
async def test_logged_out_up_next_falls_back_with_open_firefox_notice(
    make_server: MakeServer, ytdlp: FakeYtDlp
):
    result = await call_up_next(ytdlp, make_server)

    assert [i["id"] for i in result["items"]] == ["fallback001"]
    assert "open Firefox and visit YouTube" in result["notice"]


async def test_unreadable_cookies_for_up_next_name_the_profile_variable(make_server: MakeServer):
    result = await call_up_next(FakeYtDlp(error=cookie_load_failure()), make_server)

    assert [i["id"] for i in result["items"]] == ["fallback001"]
    assert "YOUTUBE_MCP_FIREFOX_PROFILE" in result["notice"]
