"""The real Embedder adapter, offline: what happens when its model can't load."""

from pathlib import Path

import pytest

from youtube_mcp.embedder import EmbedderUnavailable
from youtube_mcp.local_embedder import MODEL, LocalEmbedder


def test_names_its_model():
    assert LocalEmbedder(Path("unused")).model == MODEL


def test_a_model_that_cannot_load_is_unavailable_on_every_call(tmp_path: Path):
    embedder = LocalEmbedder(tmp_path, model="no-such/model")

    for _ in range(2):
        with pytest.raises(EmbedderUnavailable, match="no-such/model"):
            embedder.embed(["Vårt FÖRSTA Ultramaraton"])


def test_warm_up_swallows_a_load_failure(tmp_path: Path):
    embedder = LocalEmbedder(tmp_path, model="no-such/model")

    embedder.warm_up()

    with pytest.raises(EmbedderUnavailable):
        embedder.embed(["x"])
