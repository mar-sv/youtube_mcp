"""The real session adapter reads the Watch history from YouTube's internal `browse`
endpoint (FEhistory, see ADR 0002), driven by a fake yt-dlp replaying recorded pages."""

import logging
from datetime import UTC, date, datetime, timedelta, timezone
from itertools import islice
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from tests.conftest import MakeServer
from tests.test_session_adapter import (
    INVALID_COOKIES,
    PAGE_2_TOKEN,
    FakeYtDlp,
    cookie_load_failure,
    recorded,
)
from youtube_mcp.session import (
    CookiesUnavailable,
    FirefoxSession,
    HistoryUnreadable,
    SessionExpired,
)

CET = timezone(timedelta(hours=1))
NOW = datetime(2026, 12, 16, 9, 30, tzinfo=CET)  # a Wednesday
CAPTURED = datetime(2026, 12, 15, 15, 30, tzinfo=CET)  # when the recorded pages were captured


def session(ytdlp: FakeYtDlp, now: datetime = NOW) -> FirefoxSession:
    return FirefoxSession(ydl_class=ytdlp, now=lambda: now)


def page(*sections: tuple[str, list[dict[str, Any]] | None]) -> dict[str, Any]:
    """A first FEhistory page with these day sections (header, items) and no continuation,
    built from the recorded page's layout. Items None means one recorded video."""
    response = recorded("history_page1.json")
    contents = response["contents"]["twoColumnBrowseResultsRenderer"]["tabs"][0]["tabRenderer"][
        "content"
    ]["sectionListRenderer"]["contents"]
    lockup = contents[1]["itemSectionRenderer"]["contents"][1]  # Crust of Rust, "Yesterday"
    contents[:] = [
        {
            "itemSectionRenderer": {
                "contents": [lockup] if items is None else items,
                "header": {"itemSectionHeaderRenderer": {"title": {"runs": [{"text": header}]}}},
            }
        }
        for header, items in sections
    ]
    return response


def test_reads_entries_with_channels_shorts_and_watch_days():
    entries = list(session(FakeYtDlp(), CAPTURED).watch_history())

    assert [
        (e.id, e.title, e.channel, e.duration_seconds, e.short, e.music_play, e.watch_day)
        for e in entries
    ] == [
        # Page one. A Short as a lockup has its channel; one in a Shorts shelf has none.
        ("tPEE9ZwTmy0", "Shortest video on YouTube", "Shortest Channel", None, True, False,
         date(2026, 12, 15)),
        ("Sh0rtVid002", "A short clip", "", None, True, False, date(2026, 12, 14)),
        ("8KkKuTCFvzI", "Crust of Rust: async/await", "Jon Gjengset", 12873, False, False,
         date(2026, 12, 14)),
        ("Sh0rtVid003", "Another short clip", "TED", None, True, False, date(2026, 12, 14)),
        ("Ks-_Mh1QhMc", "Your body language may shape who you are", "TED", 1262, False, False,
         date(2026, 12, 13)),
        ("rQ55cwW6Kds", "Rust for Rustaceans: interior mutability", "Jon Gjengset", 5410, False,
         False, date(2026, 12, 8)),
        ("fJ9rUzIMcZQ", "Bohemian Rhapsody", "Queen - Topic", 355, False, True,
         date(2026, 12, 8)),
        # The continuation page.
        ("dQw4w9WgXcQ", "Rick Astley - Never Gonna Give You Up (Official Video)", "Rick Astley",
         213, False, False, date(2026, 12, 7)),
        ("Sh0rtVid004", "A third short clip", "", None, True, False, date(2026, 12, 6)),
        ("9bZkp7q19f0", "PSY - GANGNAM STYLE(강남스타일) M/V", "officialpsy", 253, False, False,
         date(2026, 12, 6)),
    ]  # fmt: skip
    assert entries[0].url == "https://www.youtube.com/shorts/tPEE9ZwTmy0"
    assert entries[2].url == "https://www.youtube.com/watch?v=8KkKuTCFvzI"


def test_reads_the_watch_progress_bar():
    entries = list(session(FakeYtDlp(), CAPTURED).watch_history())

    # Shorts, the Music play and a video without a bar have no progress.
    assert {e.id: e.watched_percent for e in entries} == {
        "9bZkp7q19f0": None,
        "tPEE9ZwTmy0": None,
        "Sh0rtVid002": None,
        "8KkKuTCFvzI": 37,
        "Sh0rtVid003": None,
        "Ks-_Mh1QhMc": 100,
        "rQ55cwW6Kds": 10,
        "fJ9rUzIMcZQ": None,
        "dQw4w9WgXcQ": 51,
        "Sh0rtVid004": None,
    }


@pytest.mark.parametrize(
    ("header", "now", "watch_day"),
    [
        ("Today", NOW, date(2026, 12, 16)),
        ("Yesterday", NOW, date(2026, 12, 15)),
        ("Yesterday", datetime(2027, 1, 1, 0, 5, tzinfo=CET), date(2026, 12, 31)),
        ("Monday", NOW, date(2026, 12, 14)),
        ("Thursday", NOW, date(2026, 12, 10)),
        ("Wednesday", NOW, date(2026, 12, 9)),  # today's name: a week ago
        ("Dec 8", NOW, date(2026, 12, 8)),
        ("Dec 16", NOW, date(2026, 12, 16)),
        ("Dec 17", NOW, date(2025, 12, 17)),  # still ahead this year: last year
        ("Dec 30", datetime(2027, 1, 2, 12, 0, tzinfo=CET), date(2026, 12, 30)),
        ("Jan 2", datetime(2027, 1, 2, 12, 0, tzinfo=CET), date(2027, 1, 2)),
        ("Feb 29", NOW, None),  # neither 2026 nor 2025 has one
        ("Dec 8, 2024", NOW, date(2024, 12, 8)),
        ("Mar 1, 2027", NOW, date(2027, 3, 1)),  # taken as written
        ("Last week", NOW, None),
        ("", NOW, None),
    ],
)
def test_day_header_gives_the_watch_day(header: str, now: datetime, watch_day: date | None):
    ytdlp = FakeYtDlp(browse={"FEhistory": page((header, None))})

    (entry,) = session(ytdlp, now).watch_history()

    assert entry.watch_day == watch_day


def test_unknown_day_header_logs_a_warning(caplog: pytest.LogCaptureFixture):
    ytdlp = FakeYtDlp(browse={"FEhistory": page(("Last week", None))})

    with caplog.at_level(logging.WARNING):
        list(session(ytdlp).watch_history())

    assert "Last week" in caplog.text


def test_days_follow_the_local_date_not_utc():
    # 00:30 in UTC+1 is still yesterday in UTC.
    now = datetime(2026, 12, 16, 0, 30, tzinfo=CET)
    ytdlp = FakeYtDlp(browse={"FEhistory": page(("Today", None))})

    (entry,) = session(ytdlp, now).watch_history()

    assert entry.watch_day == date(2026, 12, 16)


@pytest.mark.parametrize(
    ("now", "zone", "offset"),
    [
        (NOW, "Etc/GMT-1", 60),  # Etc/GMT names have the sign flipped
        (datetime(2026, 7, 1, tzinfo=timezone(timedelta(hours=-4))), "Etc/GMT+4", -240),
        (datetime(2026, 7, 1, tzinfo=UTC), "UTC", 0),
        (datetime(2026, 7, 1, tzinfo=timezone(timedelta(hours=14))), "Etc/GMT-14", 840),
        # No fixed-offset zone name for half hours: UTC days.
        (datetime(2026, 7, 1, tzinfo=timezone(timedelta(hours=5, minutes=30))), "UTC", 0),
    ],
)
def test_requests_english_and_the_local_timezone(now: datetime, zone: str, offset: int):
    ytdlp = FakeYtDlp()

    list(session(ytdlp, now).watch_history())

    assert ytdlp.api_calls == [
        ("browse", {"browseId": "FEhistory"}),
        ("browse", {"continuation": PAGE_2_TOKEN}),
    ]
    for context in ytdlp.api_contexts:
        assert context is not None
        client = context["client"]
        assert client["hl"] == "en"
        assert client["timeZone"] == zone
        assert client["utcOffsetMinutes"] == offset


def test_half_hour_offset_resolves_days_in_utc():
    # 02:00 in UTC+5:30 is still the day before in UTC, where the headers are then filed.
    now = datetime(2026, 12, 16, 2, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    ytdlp = FakeYtDlp(browse={"FEhistory": page(("Today", None))})

    (entry,) = session(ytdlp, now).watch_history()

    assert entry.watch_day == date(2026, 12, 15)


def test_a_read_crossing_midnight_resolves_later_pages_against_the_new_day():
    times = iter(
        [datetime(2026, 12, 15, 23, 59, tzinfo=CET), datetime(2026, 12, 16, 0, 1, tzinfo=CET)]
    )
    response = page(("Today", None))
    ytdlp = FakeYtDlp(
        browse={
            "FEhistory": {**response, "contents": recorded("history_page1.json")["contents"]},
            PAGE_2_TOKEN: {
                "responseContext": response["responseContext"],
                "onResponseReceivedActions": [
                    {
                        "appendContinuationItemsAction": {
                            "continuationItems": response["contents"][
                                "twoColumnBrowseResultsRenderer"
                            ]["tabs"][0]["tabRenderer"]["content"]["sectionListRenderer"][
                                "contents"
                            ]
                        }
                    }
                ],
            },
        }
    )

    entries = list(FirefoxSession(ydl_class=ytdlp, now=lambda: next(times)).watch_history())

    assert entries[0].watch_day == date(2026, 12, 15)  # page one's "Today"
    assert entries[-1].watch_day == date(2026, 12, 16)  # page two's "Today", after midnight


def test_pages_lazily():
    ytdlp = FakeYtDlp()

    first = list(islice(session(ytdlp).watch_history(), 7))  # all of page one

    assert len(first) == 7
    assert ytdlp.api_calls == [("browse", {"browseId": "FEhistory"})]


def test_a_section_without_header_keeps_the_previous_watch_day():
    response = page(("Yesterday", None), ("", None))
    del response["contents"]["twoColumnBrowseResultsRenderer"]["tabs"][0]["tabRenderer"]["content"][
        "sectionListRenderer"
    ]["contents"][1]["itemSectionRenderer"]["header"]

    entries = list(session(FakeYtDlp(browse={"FEhistory": response})).watch_history())

    assert [e.watch_day for e in entries] == [date(2026, 12, 15)] * 2


@pytest.mark.parametrize(
    "response",
    [
        None,
        {"contents": {"twoColumnBrowseResultsRenderer": "changed"}},
        page(("Today", [{"someNewViewModel": {"videoId": "8KkKuTCFvzI"}}])),
        page(),
    ],
    ids=["no-response", "changed-root", "unknown-items", "no-sections"],
)
def test_changed_layout_raises_unreadable(response: Any):
    ytdlp = FakeYtDlp(browse={"FEhistory": response})

    with pytest.raises(HistoryUnreadable):
        list(session(ytdlp).watch_history())


def test_unreadable_continuation_page_raises_unreadable():
    ytdlp = FakeYtDlp(browse={**FakeYtDlp().browse, PAGE_2_TOKEN: {"changed": True}})

    with pytest.raises(HistoryUnreadable):
        list(session(ytdlp).watch_history())


def test_empty_watch_history_reads_as_empty():
    # A new, cleared or paused history shows a message, as the logged-out page does.
    response = recorded("history_logged_out.json")
    response["responseContext"]["mainAppWebResponseContext"]["loggedOut"] = False

    assert list(session(FakeYtDlp(browse={"FEhistory": response})).watch_history()) == []


def test_a_message_that_is_not_the_empty_state_raises_unreadable():
    response = recorded("history_logged_out.json")
    response["responseContext"]["mainAppWebResponseContext"]["loggedOut"] = False
    sections = response["contents"]["twoColumnBrowseResultsRenderer"]["tabs"][0]["tabRenderer"][
        "content"
    ]["sectionListRenderer"]["contents"]
    del sections[0]["itemSectionRenderer"]["contents"][0]["messageRenderer"]["style"]

    with pytest.raises(HistoryUnreadable):
        list(session(FakeYtDlp(browse={"FEhistory": response})).watch_history())


def test_logged_out_answer_raises_expired():
    ytdlp = FakeYtDlp(browse={"FEhistory": recorded("history_logged_out.json")})

    with pytest.raises(SessionExpired):
        list(session(ytdlp).watch_history())


def test_no_login_raises_expired_without_calling_youtube():
    ytdlp = FakeYtDlp(authenticated=False)

    with pytest.raises(SessionExpired):
        list(session(ytdlp).watch_history())

    assert ytdlp.api_calls == []


def test_rotated_cookies_raise_expired():
    ytdlp = FakeYtDlp(warning=INVALID_COOKIES)

    with pytest.raises(SessionExpired):
        list(session(ytdlp).watch_history())


def test_cookie_load_failure_raises_cookies_unavailable():
    ytdlp = FakeYtDlp(cookie_error=cookie_load_failure())

    with pytest.raises(CookiesUnavailable):
        list(session(ytdlp).watch_history())

    assert ytdlp.api_calls == []


def test_default_clock_is_local_time():
    ytdlp = FakeYtDlp(browse={"FEhistory": page(("Today", None))})

    (entry,) = FirefoxSession(ydl_class=ytdlp).watch_history()

    local_today = datetime.now(UTC).astimezone().date()
    assert entry.watch_day in (local_today, local_today - timedelta(days=1))
    context = ytdlp.api_contexts[0]
    assert context is not None
    offset = datetime.now().astimezone().utcoffset()
    assert offset is not None
    assert context["client"]["utcOffsetMinutes"] == offset // timedelta(minutes=1)


async def test_unreadable_history_serves_stored_data_with_a_notice(make_server: MakeServer):
    ytdlp = FakeYtDlp(browse={"FEhistory": {"changed": True}})

    async with Client(make_server(session_=session(ytdlp))) as c:
        with pytest.raises(ToolError, match="could not be read"):
            await c.call_tool("refresh", {})
        found = await c.call_tool("search_history", {"query": "x"})

    assert found.structured_content is not None
    assert "could not be read" in found.structured_content["notice"]
