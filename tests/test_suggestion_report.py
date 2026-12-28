"""The after-launch report on Suggestions, run through its entry point on a made-up Store
in a temporary folder (spec #26, ticket #37)."""

import re
import sqlite3
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from scripts.suggestion_report import main as report
from tests.fakes import entry, video
from youtube_mcp.store import Store

NOW = datetime(2026, 3, 1, 12, tzinfo=UTC)
"""Offers are made at noon UTC, so their day is the same in any timezone a test runs in."""


def days_ago(n: int) -> datetime:
    return NOW - timedelta(days=n)


def day(n: int) -> date:
    """The day `n` days before NOW's."""
    return days_ago(n).date()


class World:
    """A live Store, written through the Store as the server writes it."""

    def __init__(self, tmp_path: Path):
        self.path = tmp_path / "live" / "youtube_mcp.db"
        self.store = Store(self.path)

    def offer(self, ids: list[str], at: datetime, request: str | None = None) -> None:
        self.store.cache_videos(
            [video(i, f"Made-up title {i}", f"Channel of {i}") for i in ids], at
        )
        self.store.log_suggestions(ids, request, at)

    def watch(self, video_id: str, on: date | None, percent: int | None) -> None:
        self.store.record_watched(
            [entry(video_id, f"Made-up title {video_id}", f"Channel of {video_id}",
                   watch_day=on, watched_percent=percent)],
            NOW,
        )  # fmt: skip

    def feedback(self, kind: str, target: str, at: datetime, *, positive: bool = False) -> int:
        return self.store.add_feedback(kind, target, positive, target, None, None, None, at).seq

    def report(self, capsys: pytest.CaptureFixture[str], *args: str) -> str:
        self.store.close()
        report(["--store", str(self.path), "--now", NOW.isoformat(), *args])
        return capsys.readouterr().out


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def count(out: str, group: str) -> int:
    found = re.search(rf"^{group}: (\d+)", out, re.MULTILINE)
    assert found, f"no {group!r} line in:\n{out}"
    return int(found[1])


def test_groups_are_counted(world: World, capsys: pytest.CaptureFixture[str]):
    world.offer(["watched0001", "disliked001", "ignored0001"], days_ago(20))
    world.watch("watched0001", day(15), 80)
    world.feedback("video", "disliked001", days_ago(19))

    out = world.report(capsys)

    assert count(out, "Watched") == 1
    assert count(out, "Negative Feedback") == 1
    assert count(out, "Unknown") == 1
    assert count(out, "Still open") == 0
    assert "score" not in out.lower() and "%" not in out.split("How")[0]


def test_a_video_offered_several_times_counts_once(
    world: World, capsys: pytest.CaptureFixture[str]
):
    for n in (40, 30, 20):
        world.offer(["repeat00001", "ignored0001"], days_ago(n), "made-up request")
    world.watch("repeat00001", day(18), 60)  # within 14 days of the last offer only

    out = world.report(capsys, "--list")

    assert count(out, "Watched") == 1
    assert count(out, "Unknown") == 1
    assert "2 videos in 6 offers" in out
    assert out.count("repeat00001") == 1


def test_a_watch_on_the_day_of_an_offer_counts_as_after_it(
    world: World, capsys: pytest.CaptureFixture[str]
):
    world.offer(["sameday0001"], days_ago(20))
    world.watch("sameday0001", day(20), 50)

    out = world.report(capsys)

    assert count(out, "Watched") == 1
    assert "a watch on an offer's day counts as after it" in " ".join(out.split())


@pytest.mark.parametrize(
    ("watch_day", "percent"),
    [
        (5, 90),  # 15 days after the offer
        (21, 90),  # the day before the offer
        (15, 49),  # less than half
        (15, None),  # no progress known
        (None, 90),  # no Watch day known
    ],
)
def test_other_watches_are_not_watched(
    world: World, capsys: pytest.CaptureFixture[str], watch_day: int | None, percent: int | None
):
    world.offer(["video000001"], days_ago(20))
    world.watch("video000001", None if watch_day is None else day(watch_day), percent)

    out = world.report(capsys)

    assert count(out, "Watched") == 0
    assert count(out, "Unknown") == 1


def test_the_last_day_of_the_window_still_counts(world: World, capsys: pytest.CaptureFixture[str]):
    world.offer(["video000001"], days_ago(20))
    world.watch("video000001", day(6), 90)

    assert count(world.report(capsys), "Watched") == 1


def test_recent_unwatched_suggestions_are_listed_as_still_open(
    world: World, capsys: pytest.CaptureFixture[str]
):
    world.offer(["recent00001", "watched0001"], days_ago(3))
    world.offer(["oldbutnew01"], days_ago(30))
    world.offer(["oldbutnew01"], days_ago(10))  # offered again: open again
    world.watch("watched0001", day(1), 70)

    out = world.report(capsys)

    assert count(out, "Still open") == 2
    assert count(out, "Watched") == 1
    assert count(out, "Unknown") == 0
    listed = out.split("Still open:\n")[1]
    assert "recent00001" in listed and "11 days left" in listed
    assert "oldbutnew01" in listed and "4 days left" in listed
    assert "watched0001" not in out  # groups are listed only with --list


def test_negative_feedback_on_the_video_or_its_channel_after_the_offer_counts(
    world: World, capsys: pytest.CaptureFixture[str]
):
    ids = ["onvideo0001", "onchannel01", "undone00001", "before00001", "positive001"]
    world.feedback("channel", "channel of before00001", days_ago(25))  # case ignored
    world.offer(ids, days_ago(20))
    world.feedback("video", "onvideo0001", days_ago(19))
    world.feedback("channel", "CHANNEL OF ONCHANNEL01", days_ago(18))
    world.store.undo_feedback(world.feedback("video", "undone00001", days_ago(17)), days_ago(16))
    world.feedback("video", "positive001", days_ago(17), positive=True)

    out = world.report(capsys, "--list")

    assert count(out, "Negative Feedback") == 2
    assert count(out, "Unknown") == 3
    negative = out.split("Negative Feedback:\n")[1].split("\n\n")[0]
    assert "onvideo0001" in negative and "on the video" in negative
    assert "onchannel01" in negative and "on the channel" in negative


def test_a_watched_video_with_negative_feedback_counts_as_negative_only(
    world: World, capsys: pytest.CaptureFixture[str]
):
    world.offer(["both0000001"], days_ago(20))
    world.watch("both0000001", day(18), 100)
    world.feedback("video", "both0000001", days_ago(17))

    out = world.report(capsys)

    assert count(out, "Negative Feedback") == 1
    assert count(out, "Watched") == 0


def test_titles_and_requests_are_shown_only_when_asked(
    world: World, capsys: pytest.CaptureFixture[str]
):
    world.offer(["video000001"], days_ago(3), "made-up request")

    out = world.report(capsys, "--list")
    assert "Made-up title" not in out and "made-up request" not in out
    assert "Channel of" not in out

    world.store = Store(world.path)
    out = world.report(capsys, "--list", "--titles")
    assert "Made-up title video000001" in out and "made-up request" in out


def test_the_live_store_is_only_read(world: World, capsys: pytest.CaptureFixture[str]):
    world.offer(["video000001"], days_ago(20))
    world.store.close()
    folder = world.path.parent
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}

    world.report(capsys)

    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}
    assert after == before


def test_a_store_from_before_suggestion_logging_is_refused_not_migrated(
    world: World, capsys: pytest.CaptureFixture[str]
):
    world.store.close()
    with sqlite3.connect(world.path) as db:
        db.execute("DROP TABLE suggestion_log")
        db.execute("DROP TABLE feedback")
    db.close()
    before = world.path.read_bytes(), world.path.stat().st_mtime_ns

    with pytest.raises(SystemExit, match="different version.*no suggestion_log table.*never"):
        world.report(capsys)

    assert (world.path.read_bytes(), world.path.stat().st_mtime_ns) == before
    assert [p.name for p in world.path.parent.iterdir()] == [world.path.name]


def test_a_missing_store_is_reported(tmp_path: Path):
    with pytest.raises(SystemExit, match="No Store at"):
        report(["--store", str(tmp_path / "none.db"), "--now", NOW.isoformat()])
    assert not (tmp_path / "none.db").exists()


def test_only_what_happened_by_now_counts(world: World, capsys: pytest.CaptureFixture[str]):
    world.offer(["future00001"], NOW + timedelta(hours=1))
    world.offer(["latefb00001", "undone00001", "changed0001"], days_ago(20))
    world.offer(["latewatch01"], days_ago(13))
    world.feedback("video", "latefb00001", NOW + timedelta(hours=1))
    seq = world.feedback("video", "undone00001", days_ago(19))
    world.store.undo_feedback(seq, NOW + timedelta(hours=1))  # still in effect at NOW
    world.feedback("video", "changed0001", days_ago(19))
    world.feedback("video", "changed0001", days_ago(18), positive=True)
    world.watch("latewatch01", day(-1), 90)  # tomorrow, in the window: after the report

    out = world.report(capsys, "--list")

    assert "4 videos in 4 offers" in out and "future00001" not in out
    negative = out.split("Negative Feedback:\n")[1].split("\n\n")[0]
    assert "undone00001" in negative
    assert count(out, "Negative Feedback") == 1
    assert count(out, "Watched") == 0
    assert count(out, "Unknown") == 2
    assert count(out, "Still open") == 1


@pytest.fixture
def local_zone(monkeypatch: pytest.MonkeyPatch):
    """Sets this process's local timezone."""

    def set_zone(name: str) -> None:
        monkeypatch.setenv("TZ", name)
        time.tzset()

    yield set_zone
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize(
    ("zone", "watch_days", "watched"),
    [
        # +5:30: the server files Watch days as UTC days; the offer's UTC day is the 9th.
        ("Asia/Kolkata", (9, 23), True),
        ("Asia/Kolkata", (8, 24), False),
        # +3, a whole hour: Watch days are local days; the offer's local day is the 10th.
        ("Etc/GMT-3", (10, 24), True),
        ("Etc/GMT-3", (9, 25), False),
    ],
)
def test_offer_days_are_in_the_zone_watch_days_are_filed_in(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    local_zone: Callable[[str], None],
    zone: str,
    watch_days: tuple[int, ...],
    watched: bool,
):
    local_zone(zone)
    for watch_day in watch_days:
        world = World(tmp_path / str(watch_day))
        world.offer(["video000001"], datetime(2026, 2, 9, 22, tzinfo=UTC))
        world.watch("video000001", date(2026, 2, watch_day), 90)

        assert count(world.report(capsys), "Watched") == int(watched), (zone, watch_day)
