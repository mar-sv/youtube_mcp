"""The real entry point over Streamable HTTP, for remote clients (e.g. the Claude phone app)."""

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastmcp import Client

TIMEOUT_SECONDS = 60
SECRET_PATH = "/mcp-s3cret"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server_url(tmp_path: Path) -> Iterator[str]:
    port = _free_port()
    env = {
        **os.environ,
        "USERPROFILE": str(tmp_path),
        "HOME": str(tmp_path),
        "HF_HUB_OFFLINE": "1",
        "YOUTUBE_MCP_HTTP_PORT": str(port),
        "YOUTUBE_MCP_HTTP_PATH": SECRET_PATH,
        "YOUTUBE_MCP_ALLOWED_HOSTS": "yt.example.com",
    }
    env.pop("YOUTUBE_API_KEY", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "youtube_mcp"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                if proc.poll() is not None:
                    pytest.fail(f"server exited (code {proc.returncode}) before listening")
                if time.monotonic() > deadline:
                    pytest.fail(f"server not listening within {TIMEOUT_SECONDS}s")
                time.sleep(0.2)
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


async def test_lists_tools_at_configured_path(server_url: str):
    async with Client(server_url + SECRET_PATH) as client:
        tools = await client.list_tools()
    assert "get_taste_profile" in {t.name for t in tools}


def test_other_paths_are_not_served(server_url: str):
    assert httpx.post(server_url + "/mcp", json={}).status_code == 404


@pytest.mark.parametrize(("host", "accepted"), [("yt.example.com", True), ("evil.com", False)])
def test_accepts_only_configured_public_host(server_url: str, host: str, accepted: bool):
    response = httpx.post(
        server_url + SECRET_PATH,
        headers={
            "Host": host,
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
    )
    assert (response.status_code == 200) == accepted
