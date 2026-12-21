"""Entry point: wires the real dependencies and serves over stdio.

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


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # httpx logs every request URL at INFO, and Data API URLs carry the key.
    logging.getLogger("httpx").setLevel(logging.WARNING)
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
    )
    server.run(transport="stdio", show_banner=False)


if __name__ == "__main__":
    main()
