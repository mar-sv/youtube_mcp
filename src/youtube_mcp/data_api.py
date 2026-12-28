"""YouTube Data API adapter: public search and video details."""

import logging
import re
from datetime import UTC, datetime
from typing import Any, Protocol
from urllib.parse import unquote

import httpx
from pydantic import BaseModel, Field, computed_field


class VideoDetails(BaseModel):
    """Details of one YouTube video."""

    id: str
    title: str
    channel: str
    tags: list[str]
    description: str
    duration_seconds: int | None = Field(description="None when unknown, e.g. live streams.")
    topics: list[str] = Field(
        default=[],
        description="YouTube's topic categories for the video (Wikipedia article names, "
        "e.g. 'Physical fitness'); often coarse.",
    )
    published_at: datetime | None = Field(
        default=None, description="When the video was published; null if unknown."
    )
    view_count: int | None = Field(
        default=None, description="How often the video was viewed; null if unknown or hidden."
    )

    @computed_field
    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.id}"


class DataApiError(Exception):
    """A Data API failure the user can fix; the message says how."""

    message = "The YouTube Data API request failed."

    def __init__(self, message: str | None = None):
        super().__init__(message or self.message)


class ApiKeyMissing(DataApiError):
    message = (
        "YOUTUBE_API_KEY is not set. Create a YouTube Data API v3 key in the Google Cloud "
        "console and add it to the server's env in your MCP client config (see README)."
    )


class ApiKeyInvalid(DataApiError):
    message = (
        "The YouTube Data API rejected YOUTUBE_API_KEY. Check the key is copied correctly, "
        "that the YouTube Data API v3 is enabled for its project, and that its API "
        "restrictions allow it (see README)."
    )


class QuotaExceeded(DataApiError):
    message = (
        "The YouTube Data API daily quota is used up. It resets at midnight Pacific time; "
        "try again then. Cached videos still work."
    )


class DataApi(Protocol):
    def get_videos(self, ids: list[str]) -> list[VideoDetails]:
        """Return details for the given video IDs; unknown IDs are left out."""
        ...

    def search(
        self, query: str, max_results: int, published_after: datetime | None = None
    ) -> list[str]:
        """Return IDs of videos matching `query`, best first (at most `max_results`); with
        `published_after`, only videos published since."""
        ...


# httpx logs every request URL at INFO, and Data API URLs carry the key.
logging.getLogger("httpx").setLevel(logging.WARNING)

API_URL = "https://www.googleapis.com/youtube/v3"
BATCH_SIZE = 50  # videos.list accepts at most 50 IDs; each call costs 1 quota unit
SEARCH_MAX_RESULTS = 50  # search.list returns at most 50 per page; each call costs 100 units

_QUOTA_REASONS = {"quotaExceeded", "dailyLimitExceeded"}
_KEY_REASONS = {
    "keyInvalid",
    "API_KEY_INVALID",
    "accessNotConfigured",
    "SERVICE_DISABLED",
    "API_KEY_SERVICE_BLOCKED",
    "API_KEY_HTTP_REFERRER_BLOCKED",
    "API_KEY_IP_ADDRESS_BLOCKED",
    "API_KEY_ANDROID_APP_BLOCKED",
    "API_KEY_IOS_APP_BLOCKED",
    "ipRefererBlocked",
}
_DURATION = re.compile(r"P(?:(?P<d>\d+)D)?(?:T(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:(?P<s>\d+)S)?)?")


def parse_duration(iso: str) -> int | None:
    """Seconds in an ISO 8601 duration such as PT1H2M3S.

    None if unparseable or zero: live streams and premieres report P0D.
    """
    match = _DURATION.fullmatch(iso)
    if not match:
        return None
    d, h, m, s = (int(match[g] or 0) for g in "dhms")
    return ((d * 24 + h) * 60 + m) * 60 + s or None


class HttpDataApi:
    """Data API adapter over HTTPS. The key normally comes from YOUTUBE_API_KEY."""

    def __init__(self, key: str | None, transport: httpx.BaseTransport | None = None):
        self._key = (key or "").strip()
        self._http = httpx.Client(base_url=API_URL, transport=transport, timeout=20)

    def get_videos(self, ids: list[str]) -> list[VideoDetails]:
        videos: list[VideoDetails] = []
        for start in range(0, len(ids), BATCH_SIZE):
            batch = ids[start : start + BATCH_SIZE]
            body = self._get(
                "/videos", part="snippet,contentDetails,topicDetails,statistics", id=",".join(batch)
            )
            videos.extend(_video(item) for item in body.get("items", []))
        return videos

    def search(
        self, query: str, max_results: int, published_after: datetime | None = None
    ) -> list[str]:
        since = {}
        if published_after is not None:
            since["publishedAfter"] = (
                published_after.astimezone(UTC).replace(microsecond=0).isoformat()
            ).replace("+00:00", "Z")
        body = self._get(
            "/search",
            part="id",
            type="video",
            q=query,
            maxResults=str(min(max_results, SEARCH_MAX_RESULTS)),
            **since,
        )
        return [
            item["id"]["videoId"]
            for item in body.get("items", [])
            if isinstance(item.get("id"), dict) and "videoId" in item["id"]
        ]

    def _get(self, path: str, **params: str) -> dict[str, Any]:
        if not self._key:
            raise ApiKeyMissing()
        try:
            response = self._http.get(path, params={**params, "key": self._key})
        except httpx.HTTPError as e:
            # Its message may name the request URL, which carries the key.
            raise DataApiError(
                f"The YouTube Data API could not be reached ({type(e).__name__})."
            ) from None
        if response.is_success:
            return response.json()
        reasons = _error_reasons(response)
        if reasons & _QUOTA_REASONS:
            raise QuotaExceeded()
        if reasons & _KEY_REASONS:
            raise ApiKeyInvalid()
        raise DataApiError(f"The YouTube Data API request failed (HTTP {response.status_code}).")


def _error_reasons(response: httpx.Response) -> set[str]:
    try:
        error = response.json().get("error", {})
    except ValueError:
        return set()
    entries = [*error.get("errors", []), *error.get("details", [])]
    return {e["reason"] for e in entries if isinstance(e, dict) and "reason" in e}


def _video(item: dict[str, Any]) -> VideoDetails:
    snippet = item.get("snippet", {})
    return VideoDetails(
        id=item["id"],
        title=snippet.get("title", ""),
        channel=snippet.get("channelTitle", ""),
        tags=snippet.get("tags", []),
        description=snippet.get("description", ""),
        duration_seconds=parse_duration(item.get("contentDetails", {}).get("duration", "")),
        topics=[
            unquote(url.rsplit("/", 1)[-1]).replace("_", " ")
            for url in item.get("topicDetails", {}).get("topicCategories", [])
        ],
        published_at=snippet.get("publishedAt"),
        view_count=_count(item.get("statistics", {}).get("viewCount")),
    )


def _count(value: Any) -> int | None:
    """A statistics count (the API sends them as strings); None when absent or hidden."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
