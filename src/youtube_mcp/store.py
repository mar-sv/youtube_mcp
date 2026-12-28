"""SQLite Store: local copy of Taste signals and the video details cache.

One connection, shared by FastMCP's worker threads, so every access holds a lock.
"""

import re
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from youtube_mcp.data_api import VideoDetails
from youtube_mcp.session import HistoryEntry
from youtube_mcp.shorts import SHORT_MAX_SECONDS, SHORTS_PATH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS video_details (
    id TEXT PRIMARY KEY,
    details TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
-- seq grows with recency: newest Watch history entry has the highest seq.
-- watched_at: when a refresh stored the latest watch (internal only).
-- watched_on: the Watch day of the latest watch, ISO date, or NULL when unknown.
-- watched_percent: YouTube's progress bar for the latest watch (0-100), or NULL.
CREATE TABLE IF NOT EXISTS watch_history (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    channel TEXT NOT NULL,
    url TEXT NOT NULL,
    duration_seconds INTEGER,
    watched_at TEXT NOT NULL,
    watched_on TEXT,
    short INTEGER NOT NULL DEFAULT 0,
    watched_percent INTEGER
);
CREATE VIRTUAL TABLE IF NOT EXISTS watch_history_fts USING fts5(
    title, channel, content='watch_history', content_rowid='seq'
);
CREATE TRIGGER IF NOT EXISTS watch_history_ai AFTER INSERT ON watch_history BEGIN
    INSERT INTO watch_history_fts (rowid, title, channel)
    VALUES (new.seq, new.title, new.channel);
END;
CREATE TRIGGER IF NOT EXISTS watch_history_ad AFTER DELETE ON watch_history BEGIN
    INSERT INTO watch_history_fts (watch_history_fts, rowid, title, channel)
    VALUES ('delete', old.seq, old.title, old.channel);
END;
-- position 0 is the most recently liked video, as in the Liked videos feed.
CREATE TABLE IF NOT EXISTS liked_videos (
    position INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    channel TEXT NOT NULL,
    url TEXT NOT NULL,
    duration_seconds INTEGER
);
CREATE TABLE IF NOT EXISTS refreshes (
    source TEXT PRIMARY KEY,
    refreshed_at TEXT NOT NULL
);
-- Vectors of Taste signals, per embedding model (ADR 0003).
-- text: what was embedded (`embedding_text`); a vector whose text is outdated is redone.
-- vector: little-endian float32 array.
CREATE TABLE IF NOT EXISTS embeddings (
    video_id TEXT NOT NULL,
    model TEXT NOT NULL,
    vector BLOB NOT NULL,
    text TEXT,
    PRIMARY KEY (video_id, model)
);
-- Videos the Data API returned no details for (deleted or private): not asked again.
CREATE TABLE IF NOT EXISTS unavailable_videos (
    id TEXT PRIMARY KEY
);
-- One-off facts about the Store, e.g. that the Watch history backfill is done.
CREATE TABLE IF NOT EXISTS marks (
    name TEXT PRIMARY KEY
);
-- Every Suggestion suggest_videos returned, shown to the user or not (ADR 0005).
-- request: the Request it answered, NULL without one. place: 0 is the top of the list.
-- offered_at: when it was returned, ISO date and time.
CREATE TABLE IF NOT EXISTS suggestion_log (
    seq INTEGER PRIMARY KEY,
    video_id TEXT NOT NULL,
    request TEXT,
    place INTEGER NOT NULL,
    offered_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS suggestion_log_video ON suggestion_log (video_id);
-- Feedback the user gave in chat, oldest first; undone rows are kept (ADR 0005).
-- kind: video, channel or subject. target: video id, channel name as stored, or subject
-- text. positive: 1 or 0. label: what reasons call it (video title, channel, subject).
-- text: what was embedded for it, NULL when nothing is (channels, videos without details).
-- vector, model: its vector (little-endian float32) and embedding model, NULL until
-- embedded. given_at, undone_at: ISO date and time; undone_at NULL while in effect.
CREATE TABLE IF NOT EXISTS feedback (
    seq INTEGER PRIMARY KEY,
    kind TEXT NOT NULL,
    target TEXT NOT NULL,
    positive INTEGER NOT NULL,
    label TEXT NOT NULL,
    text TEXT,
    vector BLOB,
    model TEXT,
    given_at TEXT NOT NULL,
    undone_at TEXT
);
"""

_BACKFILLED = "watch_history_backfilled"
"""Mark: the Watch history was rebuilt from a whole read of the raw (FEhistory) source."""
BARELY_WATCHED_PERCENT = 10
"""Progress at or below this is Barely watched. YouTube seems to floor a started video's
bar at 10%, so this means "opened, but watched little or none of it"."""
_WORD = re.compile(r"\w+")
_WATCHED_KEYS = (
    "id", "title", "channel", "url", "duration_seconds", "watched_on", "short", "watched_percent"
)  # fmt: skip
"""The watch_history columns a Watched is read from, in that order."""


class StoredWatch(NamedTuple):
    seq: int
    """Recency rank: higher is newer."""
    watched_on: date | None


class LoggedSuggestion(NamedTuple):
    """One Suggestion as returned by one suggest_videos call."""

    video_id: str
    request: str | None
    """The Request it answered; None without one."""
    place: int
    """0 is the top of the list."""
    offered_at: datetime


class StoredFeedback(NamedTuple):
    """One Feedback as given; `undone_at` is None while it is in effect."""

    seq: int
    kind: str
    """"video", "channel" or "subject"."""
    target: str
    """Video id, channel name as the Store has it, or subject text."""
    positive: bool
    label: str
    """What reasons call it: the video's title, the channel or the subject."""
    text: str | None
    """What its vector is embedded from; None when it has none (channels, videos whose
    details couldn't be fetched)."""
    vector: NDArray[np.float32] | None
    model: str | None
    """The embedding model of `vector`."""
    given_at: datetime
    undone_at: datetime | None


class Watched(BaseModel):
    """A stored Watch history entry."""

    id: str
    title: str
    channel: str
    url: str
    duration_seconds: int | None
    watched_on: date | None
    """The Watch day of the latest watch; None when unknown."""
    short: bool
    watched_percent: int | None
    """YouTube's progress bar for the latest watch (0-100); None when unknown."""


class Liked(BaseModel):
    """A stored Liked video."""

    id: str
    title: str
    channel: str
    url: str
    duration_seconds: int | None


def barely_watched(video: Watched | Liked) -> bool:
    """Whether `video` is a Barely watched Watch history entry; a Liked video never is."""
    return (
        isinstance(video, Watched)
        and video.watched_percent is not None
        and video.watched_percent <= BARELY_WATCHED_PERCENT
    )


EMBEDDED_TAGS = 10
"""At most this many of a video's tags (its first ones) are embedded."""


def embedding_text(title: str, channel: str, details: VideoDetails | None) -> str:
    """The text a Taste signal is embedded from: title and channel, then, once its details
    are fetched, its topics and first tags. Topics and tags place terse titles ("KING OF
    MOAB") by subject; descriptions, measured too, made Themes worse (#24)."""
    text = f"{title} — {channel}" if channel else title
    if details is None:
        return text
    return ". ".join(p for p in (text, embedded_details(details)) if p)


def embedded_details(details: VideoDetails) -> str:
    """The part of `embedding_text` that comes from a video's details: its topics and first
    tags. Details fetched again with the same part change no vector."""
    parts = [", ".join(details.topics), ", ".join(details.tags[:EMBEDDED_TAGS])]
    return ". ".join(p for p in parts if p)


def default_path() -> Path:
    """Absolute path of the Store under the user's home folder."""
    return Path.home().resolve() / ".youtube_mcp" / "youtube_mcp.db"


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._revision = 0
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)
            self._migrate()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _migrate(self) -> None:
        """Bring a Store created by an earlier version up to the current schema."""
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(watch_history)")}
        if "watched_on" not in columns:
            self._db.execute("ALTER TABLE watch_history ADD COLUMN watched_on TEXT")
        if "short" not in columns:
            self._db.execute(
                "ALTER TABLE watch_history ADD COLUMN short INTEGER NOT NULL DEFAULT 0"
            )
            # Same rule as `shorts.is_short`, in SQL.
            self._db.execute(
                "UPDATE watch_history SET short = 1 WHERE instr(url, ?) > 0 "
                "OR coalesce(duration_seconds > 0 AND duration_seconds <= ?, 0)",
                (SHORTS_PATH, SHORT_MAX_SECONDS),
            )
        if "watched_percent" not in columns:
            self._db.execute("ALTER TABLE watch_history ADD COLUMN watched_percent INTEGER")
            # Stored entries have no progress yet: read the whole feed once more to fill it.
            self._db.execute("DELETE FROM marks WHERE name = ?", (_BACKFILLED,))
        columns = {row[1] for row in self._db.execute("PRAGMA table_info(embeddings)")}
        if "text" not in columns:  # a Store from before #24
            # Earlier vectors' text is unknown (a video may have been retitled since): left
            # NULL, every one is embedded again once.
            self._db.execute("ALTER TABLE embeddings ADD COLUMN text TEXT")

    def cached_videos(self, ids: Iterable[str]) -> dict[str, VideoDetails]:
        """Cached details for those of `ids` that are in the cache."""
        ids = list(ids)
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT details FROM video_details WHERE id IN ({marks})", ids
            ).fetchall()
        videos = (VideoDetails.model_validate_json(details) for (details,) in rows)
        return {v.id: v for v in videos}

    def undated_videos(self, ids: Iterable[str]) -> set[str]:
        """Those of `ids` whose details were cached before publish dates were fetched
        (before #29; kept until replaced). A null publish date, as fetched, is not one."""
        return self._cached_without(ids, "published_at")

    def uncounted_videos(self, ids: Iterable[str]) -> set[str]:
        """Those of `ids` whose details were cached before view counts were fetched (before
        #41; kept until replaced). A null view count, as fetched (hidden), is not one."""
        return self._cached_without(ids, "view_count")

    def _cached_without(self, ids: Iterable[str], key: str) -> set[str]:
        ids = list(ids)
        if not ids:
            return set()
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT id FROM video_details WHERE id IN ({marks}) "
                "AND json_type(details, ?) IS NULL",
                [*ids, f"$.{key}"],
            ).fetchall()
        return {i for (i,) in rows}

    def cache_videos(self, videos: Iterable[VideoDetails], fetched_at: datetime) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO video_details (id, details, fetched_at) VALUES (?, ?, ?)",
                [(v.id, v.model_dump_json(), fetched_at.isoformat()) for v in videos],
            )

    def log_suggestions(
        self, video_ids: Sequence[str], request: str | None, offered_at: datetime
    ) -> None:
        """Log the Suggestions one call returned, top first, for `request` (None without
        one)."""
        with self._lock, self._db:
            self._db.executemany(
                "INSERT INTO suggestion_log (video_id, request, place, offered_at) "
                "VALUES (?, ?, ?, ?)",
                [(v, request, n, offered_at.isoformat()) for n, v in enumerate(video_ids)],
            )

    def logged_suggestions(self, video_ids: Iterable[str]) -> list[LoggedSuggestion]:
        """Every logged Suggestion of `video_ids`, oldest first."""
        ids = list(video_ids)
        if not ids:
            return []
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(
                "SELECT video_id, request, place, offered_at FROM suggestion_log "
                f"WHERE video_id IN ({marks}) ORDER BY seq",
                ids,
            ).fetchall()
        return [LoggedSuggestion(v, r, p, datetime.fromisoformat(at)) for v, r, p, at in rows]

    def add_feedback(
        self,
        kind: str,
        target: str,
        positive: bool,
        label: str,
        text: str | None,
        vector: NDArray[np.float32] | None,
        model: str | None,
        given_at: datetime,
    ) -> StoredFeedback:
        """Save one Feedback; it is in effect until undone, above any earlier one on the
        same target."""
        blob = None if vector is None else np.asarray(vector, dtype="<f4").tobytes()
        with self._lock, self._db:
            seq = self._db.execute(
                "INSERT INTO feedback "
                "(kind, target, positive, label, text, vector, model, given_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (kind, target, positive, label, text, blob, model, given_at.isoformat()),
            ).lastrowid
        assert seq is not None
        return StoredFeedback(
            seq, kind, target, positive, label, text, vector, model, given_at, None
        )

    def feedback(self) -> list[StoredFeedback]:
        """All Feedback ever given, undone included, oldest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT seq, kind, target, positive, label, text, vector, model, given_at, "
                "undone_at FROM feedback ORDER BY seq"
            ).fetchall()
        return [
            StoredFeedback(
                seq,
                kind,
                target,
                bool(positive),
                label,
                text,
                None if blob is None else np.frombuffer(blob, dtype="<f4"),
                model,
                datetime.fromisoformat(given_at),
                None if undone_at is None else datetime.fromisoformat(undone_at),
            )
            for seq, kind, target, positive, label, text, blob, model, given_at, undone_at in rows
        ]

    def feedback_in_effect(self, at: datetime | None = None) -> list[StoredFeedback]:
        """The Feedback in effect now, or at `at` (given by then and not undone by then),
        oldest first: per kind and target, the latest. Video ids match exactly; channels
        and subjects with case ignored."""
        latest: dict[tuple[str, str], StoredFeedback] = {}
        for f in self.feedback():
            if at is None:
                if f.undone_at is not None:
                    continue
            elif f.given_at > at or (f.undone_at is not None and f.undone_at <= at):
                continue
            latest.pop((key := (f.kind, feedback_key(f.kind, f.target))), None)
            latest[key] = f
        return list(latest.values())

    def undo_feedback(self, seq: int, at: datetime) -> None:
        """Mark one Feedback undone at `at`; an earlier one on its target takes effect again."""
        with self._lock, self._db:
            self._db.execute(
                "UPDATE feedback SET undone_at = ? WHERE seq = ? AND undone_at IS NULL",
                (at.isoformat(), seq),
            )

    def set_feedback_vector(self, seq: int, vector: NDArray[np.float32], model: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "UPDATE feedback SET vector = ?, model = ? WHERE seq = ?",
                (np.asarray(vector, dtype="<f4").tobytes(), model, seq),
            )

    def channel_name(self, name: str) -> str | None:
        """The Store's spelling of channel `name` (case and outer spaces ignored), from the
        Watch history, Liked videos or cached video details; None if no video has it."""
        wanted = name.strip().casefold()
        with self._lock:
            rows = self._db.execute(
                "SELECT channel FROM watch_history UNION SELECT channel FROM liked_videos "
                "UNION SELECT json_extract(details, '$.channel') FROM video_details"
            ).fetchall()
        return next((c for (c,) in rows if c and c.casefold() == wanted), None)

    def stored_watch(self, video_id: str) -> StoredWatch | None:
        """Recency rank and Watch day of a stored Watch history entry, or None."""
        with self._lock:
            row = self._db.execute(
                "SELECT seq, watched_on FROM watch_history WHERE id = ?", (video_id,)
            ).fetchone()
        if not row:
            return None
        seq, watched_on = row
        return StoredWatch(seq, date.fromisoformat(watched_on) if watched_on else None)

    def record_watched(self, entries: Sequence[HistoryEntry], watched_at: datetime) -> int:
        """Put entries watched since the last refresh (newest first) above all stored ones.

        New entries are added; stored ones (rewatches) move to the top and take the new
        Watch day. Returns how many were new.
        """
        rows = [
            (
                e.id,
                e.title,
                e.channel,
                e.url,
                e.duration_seconds,
                watched_at.isoformat(),
                e.watch_day.isoformat() if e.watch_day else None,
                e.short,
                e.watched_percent,
            )
            for e in reversed(entries)
        ]
        with self._lock, self._db:
            (before,) = self._db.execute("SELECT count(*) FROM watch_history").fetchone()
            for row in rows:
                old = self._db.execute(
                    "SELECT channel, duration_seconds, watched_percent FROM watch_history "
                    "WHERE id = ?",
                    (row[0],),
                ).fetchone()
                if old:
                    row = _keep_known(row, old)
                self._db.execute("DELETE FROM watch_history WHERE id = ?", (row[0],))
                self._db.execute(
                    "INSERT INTO watch_history "
                    "(seq, id, title, channel, url, duration_seconds, watched_at, watched_on, "
                    "short, watched_percent) "
                    "VALUES ((SELECT coalesce(max(seq), 0) + 1 FROM watch_history), "
                    "?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    row,
                )
            (after,) = self._db.execute("SELECT count(*) FROM watch_history").fetchone()
            if rows:
                self._revision += 1
        return after - before

    def watch_history_backfilled(self) -> bool:
        """Whether the Watch history was rebuilt from a whole read of the current source."""
        with self._lock:
            row = self._db.execute("SELECT 1 FROM marks WHERE name = ?", (_BACKFILLED,)).fetchone()
        return row is not None

    def backfill_watched(self, entries: Sequence[HistoryEntry], watched_at: datetime) -> int:
        """Rebuild the Watch history from the whole feed (newest first, no duplicate IDs)
        and mark it backfilled, in one transaction.

        Feed entries take the feed's order, channel, duration, Watch day and Short flag.
        Stored entries missing from the feed (deleted on YouTube) are kept below every feed
        entry, in their existing relative order. Returns how many feed entries were new.
        """
        feed_ids = {e.id for e in entries}
        new_rows = [
            (
                e.id,
                e.title,
                e.channel,
                e.url,
                e.duration_seconds,
                e.watch_day.isoformat() if e.watch_day else None,
                e.short,
                e.watched_percent,
            )
            for e in reversed(entries)
        ]
        with self._lock, self._db:
            old = self._db.execute(
                "SELECT id, title, channel, url, duration_seconds, watched_at, watched_on, short, "
                "watched_percent FROM watch_history ORDER BY seq"
            ).fetchall()
            old_watched_at = {row[0]: row[5] for row in old}
            old_known = {row[0]: (row[2], row[4], row[8]) for row in old}
            kept = [row for row in old if row[0] not in feed_ids]
            rows = kept + [
                (*r[:5], old_watched_at.get(r[0], watched_at.isoformat()), *r[5:])
                for r in (
                    _keep_known(r, old_known[r[0]]) if r[0] in old_known else r for r in new_rows
                )
            ]
            self._db.execute("DELETE FROM watch_history")
            self._db.executemany(
                "INSERT INTO watch_history "
                "(seq, id, title, channel, url, duration_seconds, watched_at, watched_on, short, "
                "watched_percent) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(seq, *row) for seq, row in enumerate(rows, start=1)],
            )
            self._db.execute("INSERT OR IGNORE INTO marks (name) VALUES (?)", (_BACKFILLED,))
            self._revision += 1
        return len(feed_ids - old_watched_at.keys())

    def watched_ids(self, ids: Iterable[str]) -> set[str]:
        """Those of `ids` that are in the Watch history (Seen videos)."""
        ids = list(ids)
        if not ids:
            return set()
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT id FROM watch_history WHERE id IN ({marks})", ids
            ).fetchall()
        return {i for (i,) in rows}

    def taste_signal_ids(self, ids: Iterable[str]) -> set[str]:
        """Those of `ids` that are stored Taste signals (in the Watch history or Liked)."""
        ids = list(ids)
        if not ids:
            return set()
        marks = ",".join("?" * len(ids))
        with self._lock:
            rows = self._db.execute(
                f"SELECT id FROM watch_history WHERE id IN ({marks}) "
                f"UNION SELECT id FROM liked_videos WHERE id IN ({marks})",
                ids + ids,
            ).fetchall()
        return {i for (i,) in rows}

    def count_watched(self) -> int:
        with self._lock:
            (n,) = self._db.execute("SELECT count(*) FROM watch_history").fetchone()
        return n

    def search_watched(self, query: str, limit: int) -> list[Watched]:
        """Watch history entries whose title or channel match every word of `query`,
        best match first. Words match as prefixes."""
        words = _WORD.findall(query)
        if not words:
            return []
        match = " ".join(f'"{w}"*' for w in words)
        with self._lock:
            rows = self._db.execute(
                f"SELECT {_columns('h.')} "
                "FROM watch_history_fts f JOIN watch_history h ON h.seq = f.rowid "
                "WHERE watch_history_fts MATCH ? ORDER BY f.rank, h.seq DESC LIMIT ?",
                (match, limit),
            ).fetchall()
        return [_watched(row) for row in rows]

    def recent_watched(
        self, limit: int, offset: int, *, include_shorts: bool, include_barely_watched: bool
    ) -> list[Watched]:
        """Up to `limit` Watch history entries, newest first, skipping the newest `offset`.
        Shorts, and Barely watched entries (progress known and at most
        BARELY_WATCHED_PERCENT), are left out (and not counted) unless asked for."""
        conditions = []
        if not include_shorts:
            conditions.append("NOT short")
        if not include_barely_watched:
            conditions.append(f"coalesce(watched_percent > {BARELY_WATCHED_PERCENT:d}, 1)")
        where = f"WHERE {' AND '.join(conditions)} " if conditions else ""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {_columns()} FROM watch_history {where}ORDER BY seq DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_watched(row) for row in rows]

    def update_progress(self, entries: Iterable[HistoryEntry]) -> None:
        """Take the feed's progress for stored entries that show one, wherever they are:
        resuming a video moves its bar without moving it in the feed."""
        rows = [
            (e.watched_percent, e.id, e.watched_percent)
            for e in entries
            if e.watched_percent is not None
        ]
        with self._lock, self._db:
            changed = self._db.executemany(
                "UPDATE watch_history SET watched_percent = ? "
                "WHERE id = ? AND watched_percent IS NOT ?",
                rows,
            ).rowcount
            if changed > 0:
                self._revision += 1

    def replace_liked(self, entries: Sequence[HistoryEntry]) -> tuple[int, int]:
        """Make the stored Liked videos exactly `entries` (the whole feed, newest first,
        no duplicate IDs). Returns how many were added and how many removed (unliked)."""
        rows = [
            (n, e.id, e.title, e.channel, e.url, e.duration_seconds) for n, e in enumerate(entries)
        ]
        with self._lock, self._db:
            stored = self._db.execute(
                "SELECT position, id, title, channel, url, duration_seconds FROM liked_videos "
                "ORDER BY position"
            ).fetchall()
            before = {row[1] for row in stored}
            if stored != rows:
                self._db.execute("DELETE FROM liked_videos")
                self._db.executemany(
                    "INSERT INTO liked_videos "
                    "(position, id, title, channel, url, duration_seconds) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
                self._revision += 1
        after = {e.id for e in entries}
        return len(after - before), len(before - after)

    def count_liked(self) -> int:
        with self._lock:
            (n,) = self._db.execute("SELECT count(*) FROM liked_videos").fetchone()
        return n

    def liked(self, limit: int) -> list[Liked]:
        """Stored Liked videos that are not Shorts, most recently liked first.

        Same rule as `shorts.is_short`, in SQL.
        """
        with self._lock:
            rows = self._db.execute(
                "SELECT id, title, channel, url, duration_seconds FROM liked_videos "
                "WHERE instr(url, ?) = 0 "
                "AND NOT coalesce(duration_seconds > 0 AND duration_seconds <= ?, 0) "
                "ORDER BY position LIMIT ?",
                (SHORTS_PATH, SHORT_MAX_SECONDS, limit),
            ).fetchall()
        keys = ("id", "title", "channel", "url", "duration_seconds")
        return [Liked.model_validate(dict(zip(keys, row, strict=True))) for row in rows]

    def last_refresh(self, source: str) -> datetime | None:
        with self._lock:
            row = self._db.execute(
                "SELECT refreshed_at FROM refreshes WHERE source = ?", (source,)
            ).fetchone()
        return datetime.fromisoformat(row[0]) if row else None

    def set_last_refresh(self, source: str, at: datetime) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO refreshes (source, refreshed_at) VALUES (?, ?)",
                (source, at.isoformat()),
            )

    @property
    def revision(self) -> int:
        """Grows whenever stored Taste signals or vectors change, and only then, so derived
        data (Themes) can be cached until then."""
        with self._lock:
            return self._revision

    def missing_embeddings(self, model: str) -> list[tuple[str, str]]:
        """(video id, text to embed) of each stored Taste signal whose vector for `model`
        is missing or was embedded from other text (`embedding_text`, e.g. before its
        details were fetched): Watch history newest first, then Liked videos not in it.

        Includes Shorts, Music-play likes and Barely watched entries, though they never
        count toward Themes: semantic `search_history` (#22) needs every stored video."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, title, channel FROM watch_history ORDER BY seq DESC"
            ).fetchall()
            rows += self._db.execute(
                "SELECT id, title, channel FROM liked_videos "
                "WHERE id NOT IN (SELECT id FROM watch_history) ORDER BY position"
            ).fetchall()
            details = dict(
                self._db.execute(
                    "SELECT id, details FROM video_details WHERE id IN "
                    "(SELECT id FROM watch_history UNION SELECT id FROM liked_videos)"
                ).fetchall()
            )
            embedded = dict(
                self._db.execute(
                    "SELECT video_id, text FROM embeddings WHERE model = ?", (model,)
                ).fetchall()
            )
        missing = []
        for id_, title, channel in rows:
            known = details.get(id_)
            text = embedding_text(
                title, channel, VideoDetails.model_validate_json(known) if known else None
            )
            if embedded.get(id_) != text:
                missing.append((id_, text))
        return missing

    def store_embeddings(
        self, model: str, ids: Sequence[str], texts: Sequence[str], vectors: NDArray[np.float32]
    ) -> None:
        """Store one vector (row of `vectors`) per id for `model`, with the text it was
        embedded from."""
        rows = [
            (id_, model, text, np.asarray(v, dtype="<f4").tobytes())
            for id_, text, v in zip(ids, texts, vectors, strict=True)
        ]
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO embeddings (video_id, model, text, vector) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )
            if rows:
                self._revision += 1

    def videos_without_details(self) -> list[str]:
        """Ids of stored Taste signals with no cached details, or details cached before
        topics were fetched (before #24; kept until replaced), that the Data API has not
        already reported unavailable: Watch history newest first, then Liked videos.

        Liked Shorts not in the Watch history are left out: neither Themes nor
        `search_history` use them, so their details would spend quota for nothing. Same
        rule as `shorts.is_short`, in SQL."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id FROM (SELECT id, 0 AS src, -seq AS pos FROM watch_history "
                "UNION ALL SELECT id, 1, position FROM liked_videos "
                "WHERE id NOT IN (SELECT id FROM watch_history) AND instr(url, ?) = 0 "
                "AND NOT coalesce(duration_seconds > 0 AND duration_seconds <= ?, 0)) "
                "WHERE id NOT IN (SELECT id FROM video_details "
                "WHERE json_type(details, '$.topics') IS NOT NULL) "
                "AND id NOT IN (SELECT id FROM unavailable_videos) ORDER BY src, pos",
                (SHORTS_PATH, SHORT_MAX_SECONDS),
            ).fetchall()
        return [id_ for (id_,) in rows]

    def mark_unavailable(self, ids: Iterable[str]) -> None:
        """Remember that the Data API returned no details for `ids` (deleted or private
        videos), so that `videos_without_details` stops listing them."""
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR IGNORE INTO unavailable_videos (id) VALUES (?)", [(i,) for i in ids]
            )

    def embeddings(self, model: str) -> dict[str, NDArray[np.float32]]:
        """Every stored vector for `model`, by video id."""
        with self._lock:
            rows = self._db.execute(
                "SELECT video_id, vector FROM embeddings WHERE model = ?", (model,)
            ).fetchall()
        return {id_: np.frombuffer(blob, dtype="<f4") for id_, blob in rows}

    def all_watched(self) -> list[Watched]:
        """The whole stored Watch history, newest first."""
        with self._lock:
            rows = self._db.execute(
                f"SELECT {_columns()} FROM watch_history ORDER BY seq DESC"
            ).fetchall()
        return [_watched(row) for row in rows]

    def all_liked(self) -> list[Liked]:
        """All stored Liked videos, most recently liked first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT id, title, channel, url, duration_seconds FROM liked_videos "
                "ORDER BY position"
            ).fetchall()
        keys = ("id", "title", "channel", "url", "duration_seconds")
        return [Liked.model_validate(dict(zip(keys, row, strict=True))) for row in rows]


def feedback_key(kind: str, target: str) -> str:
    """What Feedback targets are compared by: a video id exactly (ids are case-sensitive),
    a channel or subject with case ignored."""
    return target if kind == "video" else target.casefold()


def _columns(prefix: str = "") -> str:
    return ", ".join(prefix + k for k in _WATCHED_KEYS)


def _watched(row: Sequence[object]) -> Watched:
    return Watched.model_validate(dict(zip(_WATCHED_KEYS, row, strict=True)))


def _keep_known(row: tuple, stored: tuple) -> tuple:
    """`row` (id, title, channel, url, duration_seconds, ..., watched_percent) with a blank
    channel, unknown duration or unknown progress taken from the `stored` (channel,
    duration_seconds, watched_percent) instead. Shorts shelf items name none of them, and
    must not blank what an earlier read found."""
    channel = row[2] or stored[0]
    duration = row[4] if row[4] is not None else stored[1]
    percent = row[-1] if row[-1] is not None else stored[2]
    return (row[0], row[1], channel, row[3], duration, *row[5:-1], percent)
