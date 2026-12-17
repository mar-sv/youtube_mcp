"""Embedder port: turns texts into vectors for Themes (ADR 0003), plus the background
runner that embeds without blocking the server."""

import threading
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Runner = Callable[[Callable[[], None]], None]
"""Runs a job (embedding missing vectors) without blocking the caller."""


class EmbedderUnavailable(Exception):
    """The embedding model can't be used, e.g. it failed to load. The message is for the user."""


class Embedder(Protocol):
    @property
    def model(self) -> str:
        """Name of the model; stored vectors are keyed by it, so a new name re-embeds."""
        ...

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """One vector per text, as rows of a (len(texts), dimensions) array.

        Raises EmbedderUnavailable when the model can't be used.
        """
        ...


class UnavailableEmbedder:
    """Placeholder until a real model is wired in: every call is unavailable."""

    model = "unavailable"

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        raise EmbedderUnavailable("No embedding model is installed.")


def thread_runner(job: Callable[[], None]) -> None:
    """Production Runner: the job runs in a daemon thread."""
    threading.Thread(target=job, name="youtube-mcp-embed", daemon=True).start()
