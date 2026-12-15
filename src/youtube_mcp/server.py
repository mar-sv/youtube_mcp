"""Server factory: builds the FastMCP server from its dependencies."""

from collections.abc import Callable
from datetime import datetime
from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from youtube_mcp.data_api import DataApi, DataApiError, VideoDetails
from youtube_mcp.session import YouTubeSession
from youtube_mcp.store import Store
from youtube_mcp.video_ids import parse_video_id

Clock = Callable[[], datetime]


class Video(BaseModel):
    id: str
    title: str
    channel: str
    tags: list[str]
    description: str
    duration_seconds: int
    url: str

    @classmethod
    def of(cls, d: VideoDetails) -> "Video":
        return cls(**d.model_dump(), url=d.url)


def create_server(
    *, store: Store, session: YouTubeSession, data_api: DataApi, clock: Clock
) -> FastMCP:
    mcp = FastMCP("youtube-mcp", mask_error_details=True)

    def get_details(ids: list[str]) -> dict[str, VideoDetails]:
        """Details for `ids`, from the cache where possible, else in one Data API batch."""
        found = store.cached_videos(ids)
        missing = [i for i in ids if i not in found]
        if missing:
            try:
                fetched = data_api.get_videos(missing)
            except DataApiError as e:
                raise ToolError(str(e)) from e
            store.cache_videos(fetched, fetched_at=clock())
            found.update((v.id, v) for v in fetched)
        return found

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Get video details",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    def get_video(
        id_or_url: Annotated[
            str,
            Field(
                description="An 11-character video ID, or a YouTube watch, youtu.be or shorts URL.",
                max_length=500,
            ),
        ],
    ) -> Video:
        """Get a YouTube video's title, channel, tags, description, duration and URL.

        Use it to judge what a video is about, e.g. before suggesting similar ones.
        """
        video_id = parse_video_id(id_or_url)
        if video_id is None:
            raise ToolError(
                f"{id_or_url!r} is not a YouTube video ID or URL. "
                "Pass an 11-character ID or a watch, youtu.be or shorts URL."
            )
        details = get_details([video_id]).get(video_id)
        if details is None:
            raise ToolError(f"No video found with ID {video_id!r}.")
        return Video.of(details)

    return mcp
