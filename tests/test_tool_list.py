from fastmcp import Client


async def test_get_video_is_listed_read_only_with_described_parameter(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["get_video"]

    assert tool.description
    assert "topics" in tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.open_world_hint is True
    param = tool.input_schema["properties"]["id_or_url"]
    assert param["type"] == "string"
    assert param["description"]
    assert tool.input_schema["required"] == ["id_or_url"]
    assert tool.output_schema is not None
    assert set(tool.output_schema["properties"]) == {
        "id",
        "title",
        "channel",
        "tags",
        "description",
        "duration_seconds",
        "topics",
        "published_at",
        "view_count",
        "url",
    }


async def test_refresh_is_annotated_not_read_only_not_destructive_idempotent(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["refresh"]

    assert tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is False
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    assert tool.input_schema.get("properties", {}) == {}


async def test_search_history_is_read_only_closed_world_with_bounded_limit(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["search_history"]

    assert tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.open_world_hint is False
    props = tool.input_schema["properties"]
    assert props["query"]["description"]
    assert props["limit"]["default"] == 10
    assert props["limit"]["maximum"] == 50
    assert tool.input_schema["required"] == ["query"]
    assert tool.output_schema is not None
    assert set(tool.output_schema["properties"]) == {"items", "hint", "notice"}


async def test_search_youtube_is_read_only_with_filters_off_and_bounded_limit(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["search_youtube"]

    assert tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.open_world_hint is True
    props = tool.input_schema["properties"]
    assert props["query"]["description"]
    assert props["include_seen"]["default"] is False
    assert props["include_shorts"]["default"] is False
    assert props["limit"]["default"] == 10
    assert props["limit"]["maximum"] == 50
    assert tool.input_schema["required"] == ["query"]
    assert tool.output_schema is not None
    assert set(tool.output_schema["properties"]) == {"items", "hint", "notice"}


async def test_get_liked_is_read_only_closed_world_with_bounded_limit(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["get_liked"]

    assert tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.open_world_hint is False
    props = tool.input_schema["properties"]
    assert set(props) == {"limit"}
    assert props["limit"]["default"] == 10
    assert props["limit"]["maximum"] == 50
    assert tool.input_schema.get("required", []) == []
    assert tool.output_schema is not None
    assert set(tool.output_schema["properties"]) == {"items", "hint", "notice"}


async def test_get_home_feed_is_read_only_with_filters_off_and_bounded_limit(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["get_home_feed"]

    assert tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.open_world_hint is True
    props = tool.input_schema["properties"]
    assert set(props) == {"include_seen", "include_shorts", "limit"}
    assert props["include_seen"]["default"] is False
    assert props["include_shorts"]["default"] is False
    assert props["limit"]["default"] == 10
    assert props["limit"]["maximum"] == 50
    assert tool.input_schema.get("required", []) == []
    assert tool.output_schema is not None
    assert set(tool.output_schema["properties"]) == {"items", "hint", "notice"}


async def test_get_taste_profile_is_read_only_closed_world_without_parameters(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["get_taste_profile"]

    assert tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.open_world_hint is False
    assert tool.input_schema.get("properties", {}) == {}
    assert tool.output_schema is not None
    assert set(tool.output_schema["properties"]) == {"channels", "themes", "notice"}


async def test_get_up_next_is_read_only_with_filters_off_and_bounded_limit(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["get_up_next"]

    assert tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.open_world_hint is True
    props = tool.input_schema["properties"]
    assert props["video"]["description"]
    assert props["include_seen"]["default"] is False
    assert props["include_shorts"]["default"] is False
    assert props["limit"]["default"] == 10
    assert props["limit"]["maximum"] == 50
    assert tool.input_schema["required"] == ["video"]
    assert tool.output_schema is not None
    assert set(tool.output_schema["properties"]) == {"items", "hint", "notice", "fallback"}


async def test_get_recent_watch_history_is_read_only_closed_world_with_paging(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["get_recent_watch_history"]

    assert tool.description and "Shorts" in tool.description
    assert tool.annotations is not None
    assert tool.annotations.read_only_hint is True
    assert tool.annotations.destructive_hint is False
    assert tool.annotations.idempotent_hint is True
    assert tool.annotations.open_world_hint is False
    props = tool.input_schema["properties"]
    assert set(props) == {"limit", "offset", "include_shorts", "include_barely_watched"}
    assert props["include_barely_watched"]["default"] is False
    assert props["limit"]["default"] == 10
    assert props["limit"]["minimum"] == 1
    assert props["limit"]["maximum"] == 50
    assert props["offset"]["default"] == 0
    assert props["offset"]["minimum"] == 0
    assert props["include_shorts"]["default"] is False
    assert tool.input_schema.get("required", []) == []
    assert tool.output_schema is not None
    assert set(tool.output_schema["properties"]) == {"items", "hint", "notice"}


async def test_get_taste_profile_describes_themes_for_the_client_to_name(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["get_taste_profile"]

    assert tool.description is not None
    assert "Themes" in tool.description
    assert "name each" in tool.description
