"""The real entry point over stdio: stdout carries only JSON-RPC messages."""

import json
import os
import subprocess
import sys
from pathlib import Path

MESSAGES = [
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"},
        },
    },
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
]


def test_stdout_is_pure_json_rpc_and_lists_tools(tmp_path: Path):
    env = {**os.environ, "USERPROFILE": str(tmp_path), "HOME": str(tmp_path)}
    env.pop("YOUTUBE_API_KEY", None)
    stdin = "".join(json.dumps(m) + "\n" for m in MESSAGES)

    proc = subprocess.run(
        [sys.executable, "-m", "youtube_mcp"],
        input=stdin,
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )

    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    responses = [json.loads(line) for line in lines]  # fails on any stray output
    assert all(r.get("jsonrpc") == "2.0" for r in responses)
    tools = next(r for r in responses if r.get("id") == 2)["result"]["tools"]
    assert {t["name"] for t in tools} == {
        "get_liked",
        "get_taste_profile",
        "get_video",
        "refresh",
        "search_history",
    }
    assert (tmp_path / ".youtube_mcp" / "youtube_mcp.db").exists()
