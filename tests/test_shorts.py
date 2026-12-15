"""The Short rule: one definition, applied the same in Python and in the store's SQL."""

from pathlib import Path

import pytest

from youtube_mcp.session import HistoryEntry
from youtube_mcp.shorts import SHORT_MAX_SECONDS, is_short
from youtube_mcp.store import Store

WATCH = "https://www.youtube.com/watch?v=aaaaaaaaaaa"
SHORTS = "https://www.youtube.com/shorts/aaaaaaaaaaa"
UPPER_SHORTS = "https://www.youtube.com/Shorts/aaaaaaaaaaa"
"""The path match is case-sensitive: not a Short by its URL."""

CASES = [
    (WATCH, None, False),
    (WATCH, 0, False),
    (WATCH, 1, True),
    (WATCH, SHORT_MAX_SECONDS, True),
    (WATCH, SHORT_MAX_SECONDS + 1, False),
    (SHORTS, None, True),
    (SHORTS, 0, True),
    (SHORTS, 600, True),
    (UPPER_SHORTS, None, False),
    (UPPER_SHORTS, 600, False),
]


@pytest.mark.parametrize(("url", "duration", "expected"), CASES)
def test_is_short(url: str, duration: int | None, expected: bool):
    assert is_short(url, duration) is expected


@pytest.mark.parametrize(("url", "duration", "expected"), CASES)
def test_store_liked_leaves_out_exactly_the_shorts(
    tmp_path: Path, url: str, duration: int | None, expected: bool
):
    store = Store(tmp_path / "db.sqlite")
    store.replace_liked(
        [
            HistoryEntry(
                id="aaaaaaaaaaa",
                title="A video",
                channel="Some Channel",
                url=url,
                duration_seconds=duration,
                music_play=False,
                short=expected,
            )
        ]
    )
    assert (store.liked(10) == []) is expected
