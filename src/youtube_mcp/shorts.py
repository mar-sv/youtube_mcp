"""The Short rule, shared by the tools, the taste profile and the store.

Kept free of project imports so every module can use it without circular imports.
"""

SHORT_MAX_SECONDS = 60
"""A video with a known duration this long or shorter is a Short."""
SHORTS_PATH = "/shorts/"
"""A video whose URL has this path is a Short, whatever its duration."""


def is_short(url: str, duration_seconds: int | None) -> bool:
    """Whether a video is a Short: a /shorts/ URL, or a known duration of at most
    SHORT_MAX_SECONDS. Unknown duration (None, or legacy 0) alone does not make a Short."""
    d = duration_seconds
    return SHORTS_PATH in url or (d is not None and 0 < d <= SHORT_MAX_SECONDS)
