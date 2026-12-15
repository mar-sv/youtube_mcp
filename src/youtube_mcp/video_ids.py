"""Parse a video ID out of a bare ID or any YouTube URL form."""

import re
from urllib.parse import parse_qs, urlparse

_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}


def parse_video_id(id_or_url: str) -> str | None:
    """Return the 11-character video ID, or None if the input is not recognised.

    Accepts a bare ID and watch, youtu.be and shorts URLs, with or without scheme.
    """
    text = id_or_url.strip()
    if _ID.fullmatch(text):
        return text
    url = urlparse(text if "://" in text else f"https://{text}")
    host = (url.hostname or "").lower()
    path = url.path.rstrip("/")
    candidate = None
    if host == "youtu.be":
        candidate = path.removeprefix("/")
    elif host in _YOUTUBE_HOSTS:
        if path == "/watch":
            candidate = parse_qs(url.query).get("v", [""])[0]
        elif path.startswith("/shorts/"):
            candidate = path.removeprefix("/shorts/")
    return candidate if candidate and _ID.fullmatch(candidate) else None
