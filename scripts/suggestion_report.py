"""Report what happened to logged Suggestions after launch (spec #26, ADR 0005): how many
were watched, got negative Feedback, or are unknown. No combined score: not watching a
Suggestion says nothing about it.

Usage: uv run python -m scripts.suggestion_report [--store DB] [--now TIME] [--list]
    [--titles]

The Store (default ~/.youtube_mcp/youtube_mcp.db) is only read, through a read-only
connection, in one read transaction; it is never written or migrated, so the server may
keep running. A Store from before suggestion logging is refused with a message.

Each video counts once, however often it was offered, in exactly one group:

- Negative Feedback: Feedback on the video or on its channel, negative, given after the
  video's first offer and still in effect (undone Feedback doesn't count; a later Feedback
  on the same target replaces it). A video also watched counts here, not as watched:
  Feedback is what the user said about it, a watch only says it was played.
- Watched: Watch progress at least 50% on a Watch day 0 to 14 days after the day of one of
  its offers. Watch days have no time of day, so a watch on the day of an offer counts as
  after it: Seen videos are never suggested, so a watch recorded before the offer would
  have kept it out. The Store keeps a video's latest watch only: a rewatch after the window,
  or a later partial rewatch that lowers its progress, replaces a watch inside it, and the
  video counts as unknown.
- Unknown: neither, and the last offer at least 14 days before now.
- Still open: neither yet, and the last offer less than 14 days before now. Listed apart,
  not counted in the groups above.

Negative Feedback on a subject isn't counted: a subject can't be tied to one video.

Offer days are taken in the zone the server files Watch days in (`session.request_zone`:
the local zone with a whole-hour UTC offset, else UTC). `--now` (ISO time; without a
timezone, local) fixes the report's time; default: the current time. Offers, Feedback and
Watch days after it are ignored; watches are as of the Store's last refresh. Prints video
ids but no titles, channels or Requests unless `--titles` is passed.
"""

import argparse
import sqlite3
import textwrap
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from pathlib import Path

from youtube_mcp.session import request_zone
from youtube_mcp.store import default_path, feedback_key

WATCHED_PERCENT = 50
WINDOW = timedelta(days=14)
NEEDED = {
    "suggestion_log": {"video_id", "request", "offered_at"},
    "feedback": {"kind", "target", "positive", "given_at", "undone_at"},
    "watch_history": {"id", "title", "channel", "watched_on", "watched_percent"},
    "video_details": {"id", "details"},
}
"""The tables and columns read; a Store without them is from a different version."""
GROUPS = ("Watched", "Negative Feedback", "Unknown")
OPEN = "Still open"


@dataclass
class Feedback:
    kind: str
    target: str
    positive: bool
    given_at: datetime
    undone_at: datetime | None


@dataclass
class Offered:
    """One video and every offer of it."""

    video_id: str
    offers: list[datetime] = field(default_factory=list)
    """Oldest first."""
    requests: list[str | None] = field(default_factory=list)
    title: str | None = None
    channel: str | None = None
    watch_day: date | None = None
    watched_percent: int | None = None
    negative: Feedback | None = None
    group: str = ""


@dataclass
class Read:
    offered: dict[str, Offered]
    feedback: list[Feedback]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--store", type=Path, default=default_path(), help="the live Store")
    parser.add_argument(
        "--now",
        type=_time,
        help="the report's time (ISO); default: now. Watches are as of the Store's last refresh",
    )
    parser.add_argument("--list", action="store_true", help="list the videos of each group")
    parser.add_argument("--titles", action="store_true", help="show titles, channels, Requests")
    args = parser.parse_args(argv)
    now: datetime = args.now or datetime.now(UTC)

    zone = watch_zone(now)
    read = read_store(args.store.expanduser().resolve(), now)
    in_effect = _in_effect(read.feedback, now)
    today = now.astimezone(zone).date()
    for v in read.offered.values():
        if v.watch_day is not None and v.watch_day > today:  # watched after `now`
            v.watch_day = v.watched_percent = None
        classify(v, in_effect, now, zone)
    print(render(read.offered, now, args.store, zone, show_all=args.list, titles=args.titles))


def watch_zone(now: datetime) -> tzinfo:
    """The zone the server files Watch days in at `now`."""
    _, minutes, _ = request_zone(now.astimezone())
    return timezone(timedelta(minutes=minutes))


def read_store(path: Path, now: datetime) -> Read:
    """The offers made by `now` and the Feedback, read through a read-only connection."""
    if not path.is_file():
        raise SystemExit(f"No Store at {path}.")
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            db.isolation_level = None  # explicit transaction: one consistent snapshot
            db.execute("BEGIN")
            _check_schema(db, path)
            offered: dict[str, Offered] = {}
            for video_id, request, at in db.execute(
                "SELECT video_id, request, offered_at FROM suggestion_log ORDER BY seq"
            ):
                if (offered_at := _aware(at)) <= now:
                    v = offered.setdefault(video_id, Offered(video_id))
                    v.offers.append(offered_at)
                    v.requests.append(request)
            in_log = "IN (SELECT video_id FROM suggestion_log)"
            for video_id, title, channel, on, percent in db.execute(
                "SELECT id, title, channel, watched_on, watched_percent FROM watch_history "
                f"WHERE id {in_log}"
            ):
                if v := offered.get(video_id):
                    v.title, v.channel = title, channel or None
                    v.watch_day = date.fromisoformat(on) if on else None
                    v.watched_percent = percent
            for video_id, title, channel in db.execute(
                "SELECT id, json_extract(details, '$.title'), json_extract(details, '$.channel') "
                f"FROM video_details WHERE id {in_log}"
            ):
                if v := offered.get(video_id):
                    v.title, v.channel = title or v.title, channel or v.channel
            feedback = [
                Feedback(
                    kind, target, bool(positive), _aware(given), _aware(undone) if undone else None
                )
                for kind, target, positive, given, undone in db.execute(
                    "SELECT kind, target, positive, given_at, undone_at FROM feedback ORDER BY seq"
                )
            ]
            db.execute("COMMIT")
    except sqlite3.Error as e:
        hint = " The server is writing to it; run again." if "locked" in str(e) else ""
        raise SystemExit(f"Couldn't read the Store at {path}: {e}.{hint}") from None
    for v in offered.values():
        v.offers.sort()
    return Read(offered, feedback)


def classify(
    v: Offered, in_effect: dict[tuple[str, str], Feedback], now: datetime, zone: tzinfo
) -> None:
    """Put `v` in exactly one group (see the module docstring)."""
    first, last = v.offers[0], v.offers[-1]
    targets = [("video", v.video_id)] + ([("channel", v.channel)] if v.channel else [])
    for kind, target in targets:
        f = in_effect.get((kind, feedback_key(kind, target)))
        if f and not f.positive and f.given_at > first:
            v.negative = f
            v.group = "Negative Feedback"
            return
    if watched(v, zone):
        v.group = "Watched"
    elif now - last < WINDOW:
        v.group = OPEN
    else:
        v.group = "Unknown"


def watched(v: Offered, zone: tzinfo) -> bool:
    if v.watch_day is None or v.watched_percent is None:
        return False
    if v.watched_percent < WATCHED_PERCENT:
        return False
    return any(_day(o, zone) <= v.watch_day <= _day(o, zone) + WINDOW for o in v.offers)


def render(
    offered: dict[str, Offered],
    now: datetime,
    store: Path,
    zone: tzinfo,
    *,
    show_all: bool,
    titles: bool,
) -> str:
    groups = {g: [v for v in offered.values() if v.group == g] for g in (*GROUPS, OPEN)}
    offers = sum(len(v.offers) for v in offered.values())
    lines = [
        f"Suggestions offered by {_local(now):%Y-%m-%d %H:%M %Z}: {len(offered)} videos "
        f"in {offers} offers ({store})",
        "",
        *(f"{g}: {len(groups[g])}" for g in GROUPS),
        f"{OPEN}: {len(groups[OPEN])} (not counted above)",
    ]
    for g in (*GROUPS, OPEN) if show_all else (OPEN,):
        if groups[g]:
            lines += ["", f"{g}:"]
            for v in groups[g]:
                lines += _row(v, now, zone, titles)
    how = (
        "How: each video counts once, in one group. Watched: Watch progress at least "
        f"{WATCHED_PERCENT}% on a Watch day 0-{WINDOW.days} days after the day of one of its "
        "offers; Watch days have no time of day, so a watch on an offer's day counts as after "
        "it (Seen videos aren't suggested). Negative Feedback: on the video or its channel, "
        "given after its first offer, not undone; it wins over a watch (negative subject "
        "Feedback isn't counted: a subject can't be tied to one video). Unknown: neither, "
        f"last offer {WINDOW.days}+ days ago. Still open: neither yet, last offer less than "
        f"{WINDOW.days} days ago. The Store keeps a video's latest watch only: a rewatch "
        "after the window, or a later partial one, replaces a watch inside it, and the video "
        "counts as unknown. Offer days are in the zone Watch days are filed in."
    )
    lines += ["", *textwrap.wrap(how, 88)]
    return "\n".join(lines)


def _row(v: Offered, now: datetime, zone: tzinfo, titles: bool) -> list[str]:
    first, last = _day(v.offers[0], zone), _day(v.offers[-1], zone)
    parts = [f"offered {len(v.offers)}x, first {first}, last {last}"]
    if v.watch_day is not None or v.watched_percent is not None:
        percent = "?" if v.watched_percent is None else f"{v.watched_percent}%"
        parts.append(f"last watch {v.watch_day or 'day unknown'} at {percent}")
    if v.negative:
        parts.append(
            f"negative Feedback on the {v.negative.kind} {_day(v.negative.given_at, zone)}"
        )
    if v.group == OPEN:
        left = WINDOW - (now - v.offers[-1])
        parts.append(f"{left.days + (1 if left.seconds else 0)} days left")
    lines = [f"  {v.video_id}  {', '.join(parts)}"]
    if titles:
        requests = ", ".join(
            "(no Request)" if r is None else repr(r) for r in dict.fromkeys(v.requests)
        )
        lines.append(f"    {v.title or '(title unknown)'} | {v.channel or '(channel unknown)'}")
        lines.append(f"    Requests: {requests}")
    return lines


def _check_schema(db: sqlite3.Connection, path: Path) -> None:
    for table, columns in NEEDED.items():
        have = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        if missing := sorted(columns - have):
            what = f"no {table} table" if not have else f"{table} lacks {', '.join(missing)}"
            raise SystemExit(
                f"The Store at {path} is from a different version ({what}). Start the current "
                "server once to update it; this script only reads a Store, never migrates it."
            )


def _in_effect(feedback: list[Feedback], now: datetime) -> dict[tuple[str, str], Feedback]:
    """Per (kind, target key), the latest Feedback given by `now` and not undone by then."""
    latest: dict[tuple[str, str], Feedback] = {}
    for f in feedback:
        if f.given_at <= now and (f.undone_at is None or f.undone_at > now):
            latest[(f.kind, feedback_key(f.kind, f.target))] = f
    return latest


def _time(text: str) -> datetime:
    return _local(datetime.fromisoformat(text))


def _aware(text: str) -> datetime:
    """A stored time; one without a timezone is UTC, as the server's clock is."""
    at = datetime.fromisoformat(text)
    return at if at.tzinfo else at.replace(tzinfo=UTC)


def _local(at: datetime) -> datetime:
    return at.astimezone()


def _day(at: datetime, zone: tzinfo) -> date:
    """The day of `at` in `zone`, the zone Watch days are filed in."""
    return at.astimezone(zone).date()


if __name__ == "__main__":
    main()
