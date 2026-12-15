"""YouTube session adapter (cookies from a Firefox profile, see ADR 0001).

Watch history, Liked videos, home feed and Up next arrive in later tickets.
"""

from typing import Protocol


class YouTubeSession(Protocol):
    """Reads personal data from the user's logged-in YouTube session."""


class FirefoxSession:
    """Real session adapter; methods are added by later tickets."""
