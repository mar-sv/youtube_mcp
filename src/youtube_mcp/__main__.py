"""Entry point: wires the real dependencies and serves over stdio, or over Streamable HTTP
when YOUTUBE_MCP_HTTP_PORT is set (for remote clients such as the Claude phone app).

stdout belongs to the MCP protocol, so all logging goes to stderr.
"""

import logging
import os
import sys
from datetime import UTC, datetime

from youtube_mcp.data_api import HttpDataApi
from youtube_mcp.embedder import thread_runner
from youtube_mcp.local_embedder import LocalEmbedder, default_cache_dir
from youtube_mcp.server import create_server
from youtube_mcp.session import FirefoxSession
from youtube_mcp.store import Store, default_path
from youtube_mcp.suggest import SuggestSettings


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    embedder = LocalEmbedder(default_cache_dir())
    # Load (or first download) the model in the background, even when nothing is left to
    # embed, so that search_history's first query doesn't wait for it.
    thread_runner(embedder.warm_up)
    server = create_server(
        store=Store(default_path()),
        session=FirefoxSession(os.environ.get("YOUTUBE_MCP_FIREFOX_PROFILE") or None),
        data_api=HttpDataApi(os.environ.get("YOUTUBE_API_KEY")),
        clock=lambda: datetime.now(UTC),
        embedder=embedder,
        runner=thread_runner,
        # Off until it beats YouTube's own order in a blind rating test (ADR 0005).
        suggest=SuggestSettings() if _on(os.environ.get("YOUTUBE_MCP_SUGGESTIONS")) else None,
    )
    port = os.environ.get("YOUTUBE_MCP_HTTP_PORT")
    if not port:
        server.run(transport="stdio", show_banner=False)
        return
    # Loopback only: a tunnel (e.g. cloudflared) publishes it. The path is the secret.
    hosts = os.environ.get("YOUTUBE_MCP_ALLOWED_HOSTS", "")
    server.run(
        transport="http",
        show_banner=False,
        host="127.0.0.1",
        port=int(port),
        path=os.environ.get("YOUTUBE_MCP_HTTP_PATH") or "/mcp",
        allowed_hosts=[h.strip() for h in hosts.split(",") if h.strip()] or None,
    )


def _on(setting: str | None) -> bool:
    return (setting or "").strip().casefold() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    main()
