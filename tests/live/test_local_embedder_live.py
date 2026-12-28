"""Live test of the real local Embedder and the thresholds tuned against it.

Opt-in and excluded from the default run. Downloads the model (~220 MB) on first run:
    uv run pytest -m live tests/live/test_local_embedder_live.py
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from youtube_mcp.local_embedder import LocalEmbedder, default_cache_dir
from youtube_mcp.semantic import MIN_SIMILARITY
from youtube_mcp.themes import MIN_THEME_COHESION

pytestmark = pytest.mark.live

# Stored text is "title — channel", then topics and tags once fetched (store.embedding_text);
# these are the title-and-channel form, as embedded without a Data API key.
ULTRA = "Keep The Pace - A Moab 240 Ultramarathon Documentary — Wynn Media"
UTMB = "UTMB 2024 race highlights — UTMB World Series"
SWEDISH = "ULTRAVASAN 92km | Vårt FÖRSTA Ultramaraton — AP Athletics"
BAKING = "How to bake sourdough bread at home — Joshua Weissman"
RUNNING = [
    ULTRA,
    UTMB,
    SWEDISH,
    "100km Ultra Marathon full day — Running Life",
    "How to Win the Hottest Ultramarathon | Max Jolliffe — Max Jolliffe",
    "Day 1 of running 240 miles (Moab 240) — Trail Diaries",
]
UNRELATED = [
    BAKING,
    "Magnus Carlsen plays blitz — Chess24",
    "Rust async explained — Jon Gjengset",
    "Every Theory of Consciousness — Closer To Truth",
    "QGIS Interpolating to Raster from Points — GIS Tutorials",
    "Ricky Gervais Show Season 3 Episode 12 — HBO",
]


@pytest.fixture(scope="module")
def embedder() -> LocalEmbedder:
    return LocalEmbedder(default_cache_dir())


def unit(vectors: NDArray[np.float32]) -> NDArray[np.float32]:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def cohesion(vectors: NDArray[np.float32]) -> float:
    v = unit(vectors)
    n = len(v)
    return (float(np.sum(v @ v.T)) - n) / (n * (n - 1))


def test_running_titles_are_closer_to_each_other_than_to_baking(embedder: LocalEmbedder):
    ultra, utmb, swedish, baking = unit(embedder.embed([ULTRA, UTMB, SWEDISH, BAKING]))

    assert embedder.embed([ULTRA]).shape == (1, 384)
    assert ultra @ utmb > ultra @ baking
    assert swedish @ ultra > swedish @ baking
    assert swedish @ utmb > swedish @ baking


def test_theme_cohesion_cutoff_separates_a_subject_from_unrelated_videos(
    embedder: LocalEmbedder,
):
    assert cohesion(embedder.embed(RUNNING)) >= MIN_THEME_COHESION
    assert cohesion(embedder.embed(UNRELATED)) < MIN_THEME_COHESION


def test_search_threshold_matches_by_meaning_but_not_unrelated_videos(embedder: LocalEmbedder):
    query, ultra, swedish, *unrelated = unit(
        embedder.embed(["ultra running", ULTRA, SWEDISH, *UNRELATED])
    )

    assert query @ ultra >= MIN_SIMILARITY
    assert query @ swedish >= MIN_SIMILARITY
    assert all(query @ v < MIN_SIMILARITY for v in unrelated)
