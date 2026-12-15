"""Manual live smoke test of the real Data API adapter.

Opt-in and excluded from the default run. Needs YOUTUBE_API_KEY and network:
    uv run pytest -m live
"""

import os

import pytest

from youtube_mcp.data_api import HttpDataApi

pytestmark = pytest.mark.live


@pytest.fixture
def api() -> HttpDataApi:
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:
        pytest.skip("YOUTUBE_API_KEY not set")
    return HttpDataApi(key)


def test_fetches_details_for_a_known_video(api: HttpDataApi):
    (video,) = api.get_videos(["jNQXAC9IVRw"])  # "Me at the zoo", the first upload

    assert video.id == "jNQXAC9IVRw"
    assert video.title
    assert video.channel
    assert video.duration_seconds is not None
    assert 0 < video.duration_seconds < 60


def test_search_finds_videos(api: HttpDataApi):
    ids = api.search("me at the zoo", 5)

    assert 0 < len(ids) <= 5
    assert all(len(i) == 11 for i in ids)
    assert api.get_videos(ids[:1])
