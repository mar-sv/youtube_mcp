"""Production Embedder: a small multilingual sentence-embedding model run locally via ONNX
(fastembed, no torch). See ADR 0003."""

import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from youtube_mcp.embedder import EmbedderUnavailable

if TYPE_CHECKING:
    from fastembed import TextEmbedding

log = logging.getLogger(__name__)

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
"""Multilingual (50+ languages, Swedish and German included), 384 dimensions, ~220 MB."""


def default_cache_dir() -> Path:
    """Where the model is downloaded to, next to the Store."""
    return Path.home().resolve() / ".youtube_mcp" / "models"


class LocalEmbedder:
    """Loads the model on first use or on `warm_up` (downloading it once into `cache_dir`).
    Thread-safe. A model that fails to load raises EmbedderUnavailable on every call."""

    def __init__(self, cache_dir: Path, model: str = MODEL):
        self._name = model
        self._cache_dir = cache_dir
        self._lock = threading.Lock()  # one load, and one inference at a time
        self._model: TextEmbedding | None = None
        self._error: str | None = None

    @property
    def model(self) -> str:
        return self._name

    def warm_up(self) -> None:
        """Load the model now, so that the first tool call doesn't wait for it. Never
        raises: a failure is logged, and later calls report it."""
        try:
            with self._lock:
                self._load()
        except EmbedderUnavailable:
            pass

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        with self._lock:
            model = self._load()
            return np.asarray(list(model.embed(list(texts))), dtype=np.float32).reshape(
                len(texts), -1
            )

    def _load(self) -> "TextEmbedding":
        if self._error is not None:
            raise EmbedderUnavailable(self._error)
        if self._model is None:
            log.info("Loading embedding model %s (downloads once on first use)", self._name)
            try:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(self._name, cache_dir=str(self._cache_dir))
            except Exception as e:
                log.exception("Embedding model %s failed to load", self._name)
                self._error = f"The embedding model {self._name} failed to load: {e}"
                raise EmbedderUnavailable(self._error) from e
        return self._model
