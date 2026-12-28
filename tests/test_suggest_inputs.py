"""suggest_videos' inputs beyond the Request through the MCP interface: searches,
familiarity, maximum age and popular."""

from pathlib import Path

from fastmcp import Client

from tests.conftest import MakeServer
from tests.fakes import FakeSession, video
from tests.test_suggest_videos import cand, feed, ids, suggest
from youtube_mcp.store import Store
from youtube_mcp.suggest import SuggestSettings

ON = SuggestSettings()


async def test_searches_not_the_request_reach_youtube_and_the_log_keeps_the_users_words(
    make_server: MakeServer, session: FakeSession, tmp_path: Path
):
    api = feed(session, cand("home0000001", "Home"))
    api.results = {"log cabin build": ["srch0000001"], "timber framing": ["srch0000002"]}
    api.videos.update({i: video(i) for i in ("srch0000001", "srch0000002")})
    async with Client(make_server(api, suggest=ON)) as c:
        found = await suggest(
            c,
            request="something cosy to watch tonight",
            searches=["log cabin build", "timber framing"],
        )

    assert sorted(q for q, _ in api.searches) == ["log cabin build", "timber framing"]
    assert set(ids(found)) == {"home0000001", "srch0000001", "srch0000002"}
    hit = next(i for i in found["items"] if i["id"] == "srch0000002")
    assert "YouTube search for “timber framing” #1" in hit["reason"]
    logged = Store(tmp_path / "youtube_mcp.db").logged_suggestions(ids(found))
    assert {s.request for s in logged} == {"something cosy to watch tonight"}
