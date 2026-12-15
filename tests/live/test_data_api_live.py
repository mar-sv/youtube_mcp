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
    assert 0 < video.duration_seconds < 60
