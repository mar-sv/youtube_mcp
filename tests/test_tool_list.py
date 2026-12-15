from fastmcp import Client


async def test_get_video_is_listed_read_only_with_described_parameter(client: Client):
    tools = {t.name: t for t in await client.list_tools()}
    tool = tools["get_video"]

    assert tool.description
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
        "url",
    }
