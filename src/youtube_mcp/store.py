"""SQLite Store: local copy of Taste signals and the video details cache."""

import sqlite3
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from youtube_mcp.data_api import VideoDetails

_SCHEMA = """
CREATE TABLE IF NOT EXISTS video_details (
    id TEXT PRIMARY KEY,
    details TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
"""


def default_path() -> Path:
    """Absolute path of the Store under the user's home folder."""
    return Path.home().resolve() / ".youtube_mcp" / "youtube_mcp.db"


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        with self._db:
            self._db.executescript(_SCHEMA)

    def cached_videos(self, ids: Iterable[str]) -> dict[str, VideoDetails]:
        """Cached details for those of `ids` that are in the cache."""
        ids = list(ids)
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self._db.execute(
            f"SELECT details FROM video_details WHERE id IN ({marks})", ids
        ).fetchall()
        videos = (VideoDetails.model_validate_json(details) for (details,) in rows)
        return {v.id: v for v in videos}

    def cache_videos(self, videos: Iterable[VideoDetails], fetched_at: datetime) -> None:
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO video_details (id, details, fetched_at) VALUES (?, ?, ?)",
                [(v.id, v.model_dump_json(), fetched_at.isoformat()) for v in videos],
            )
