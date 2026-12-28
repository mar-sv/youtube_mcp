"""The real entry point over stdio: stdout carries only JSON-RPC messages."""

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

import pytest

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
TIMEOUT_SECONDS = 60


TOOLS = {
    "get_home_feed",
    "get_liked",
    "get_recent_watch_history",
    "get_taste_profile",
    "get_up_next",
    "get_video",
    "refresh",
    "search_history",
    "search_youtube",
}


@pytest.mark.parametrize(
    ("suggestions", "expected"),
    [
        (None, TOOLS),
        ("0", TOOLS),
        ("1", TOOLS | {"suggest_videos", "give_feedback", "undo_feedback"}),
    ],
)
def test_stdout_is_pure_json_rpc_and_lists_tools(
    tmp_path: Path, suggestions: str | None, expected: set[str]
):
    # HF_HUB_OFFLINE: the embedding model must not download here; it fails to load instead.
    env = {**os.environ, "USERPROFILE": str(tmp_path), "HOME": str(tmp_path), "HF_HUB_OFFLINE": "1"}
    env.pop("YOUTUBE_API_KEY", None)
    env.pop("YOUTUBE_MCP_SUGGESTIONS", None)
    if suggestions is not None:
        env["YOUTUBE_MCP_SUGGESTIONS"] = suggestions
    proc = subprocess.Popen(
        [sys.executable, "-m", "youtube_mcp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None
    lines: queue.Queue[str | None] = queue.Queue()
    stdout = proc.stdout

    def pump() -> None:
        try:
            for line in stdout:
                lines.put(line)
        except ValueError:  # stdout closed by the test
            pass
        lines.put(None)  # EOF

    threading.Thread(target=pump, daemon=True).start()
    try:
        # Keep stdin open until the answer arrives: the server may exit at EOF before answering.
        proc.stdin.write("".join(json.dumps(m) + "\n" for m in MESSAGES))
        proc.stdin.flush()
        responses = []
        while not any(r.get("id") == 2 for r in responses):
            try:
                line = lines.get(timeout=TIMEOUT_SECONDS)
            except queue.Empty:
                pytest.fail(f"server sent no tools/list reply within {TIMEOUT_SECONDS}s")
            if line is None:  # EOF
                pytest.fail(f"server exited (code {proc.poll()}) before replying to tools/list")
            if line.strip():
                responses.append(json.loads(line))  # fails on any stray output
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()

    assert all(r.get("jsonrpc") == "2.0" for r in responses)
    tools = next(r for r in responses if r.get("id") == 2)["result"]["tools"]
    assert {t["name"] for t in tools} == expected
    assert (tmp_path / ".youtube_mcp" / "youtube_mcp.db").exists()
