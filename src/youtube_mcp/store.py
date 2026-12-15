"""SQLite Store: local copy of Taste signals and the video details cache.

One connection, shared by FastMCP's worker threads, so every access holds a lock.
"""

import re
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from youtube_mcp.data_api import VideoDetails
from youtube_mcp.session import HistoryEntry

_SCHEMA = """
CREATE TABLE IF NOT EXISTS video_details (
    id TEXT PRIMARY KEY,
    details TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
-- seq grows with recency: newest Watch history entry has the highest seq.
CREATE TABLE IF NOT EXISTS watch_history (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    channel TEXT NOT NULL,
    url TEXT NOT NULL,
    duration_seconds INTEGER,
    watched_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS watch_history_fts USING fts5(
    title, channel, content='watch_history', content_rowid='seq'
);
CREATE TRIGGER IF NOT EXISTS watch_history_ai AFTER INSERT ON watch_history BEGIN
    INSERT INTO watch_history_fts (rowid, title, channel)
    VALUES (new.seq, new.title, new.channel);
END;
CREATE TABLE IF NOT EXISTS refreshes (
    source TEXT PRIMARY KEY,
    refreshed_at TEXT NOT NULL
);
"""

_WORD = re.compile(r"\w+")


class Watched(BaseModel):
    """A stored Watch history entry."""

    id: str
    title: str
    channel: str
    url: str
    duration_seconds: int | None
    watched_at: datetime


def default_path() -> Path:
    """Absolute path of the Store under the user's home folder."""
    return Path.home().resolve() / ".youtube_mcp" / "youtube_mcp.db"


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)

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

    def cache_videos(self, videos: Iterable[VideoDetails], fetched_at: datetime) -> None:
        with self._lock, self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO video_details (id, details, fetched_at) VALUES (?, ?, ?)",
                [(v.id, v.model_dump_json(), fetched_at.isoformat()) for v in videos],
            )

    def is_watched(self, video_id: str) -> bool:
        with self._lock:
            row = self._db.execute(
                "SELECT 1 FROM watch_history WHERE id = ?", (video_id,)
            ).fetchone()
        return row is not None

    def add_watched(self, entries: Sequence[HistoryEntry], watched_at: datetime) -> int:
        """Add new Watch history entries (newest first) above the stored ones.

        Entries already stored are skipped. Returns how many were added.
        """
        rows = [
            (e.id, e.title, e.channel, e.url, e.duration_seconds, watched_at.isoformat())
            for e in reversed(entries)
        ]
        with self._lock, self._db:
            (before,) = self._db.execute("SELECT count(*) FROM watch_history").fetchone()
            self._db.executemany(
                "INSERT OR IGNORE INTO watch_history "
                "(id, title, channel, url, duration_seconds, watched_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
            (after,) = self._db.execute("SELECT count(*) FROM watch_history").fetchone()
        return after - before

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
                "SELECT h.id, h.title, h.channel, h.url, h.duration_seconds, h.watched_at "
                "FROM watch_history_fts f JOIN watch_history h ON h.seq = f.rowid "
                "WHERE watch_history_fts MATCH ? ORDER BY f.rank, h.seq DESC LIMIT ?",
                (match, limit),
            ).fetchall()
        keys = ("id", "title", "channel", "url", "duration_seconds", "watched_at")
        return [Watched.model_validate(dict(zip(keys, row, strict=True))) for row in rows]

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
