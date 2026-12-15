"""Fakes for the external adapters, used by tests through the MCP interface."""

from collections.abc import Iterable

from youtube_mcp.data_api import DataApiError, VideoDetails


class FakeDataApi:
    """In-memory Data API adapter that records every call."""

    def __init__(self, videos: Iterable[VideoDetails] = (), error: DataApiError | None = None):
        self.videos = {v.id: v for v in videos}
        self.error = error
        self.calls: list[list[str]] = []

    def get_videos(self, ids: list[str]) -> list[VideoDetails]:
        self.calls.append(list(ids))
        if self.error:
            raise self.error
        return [self.videos[i] for i in ids if i in self.videos]


class FakeSession:
    """YouTube session adapter placeholder; later tickets add behaviour."""


RICK = VideoDetails(
    id="dQw4w9WgXcQ",
    title="Never Gonna Give You Up",
    channel="Rick Astley",
    tags=["rick astley", "80s"],
    description="The official video.",
    duration_seconds=213,
)
