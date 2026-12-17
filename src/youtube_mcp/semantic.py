"""Meaning-based matching for search_history (ADR 0003): cosine similarity of a query
vector against stored Watch history vectors."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

MIN_SIMILARITY = 0.5
"""A Watch history entry matches a query by meaning when the cosine similarity of their
vectors is at least this. Depends on the embedding model: retune when changing it. With
paraphrase-multilingual-MiniLM-L12-v2 over a real 6,000-video history, "ultra running"
matched 70 videos at 0.5 (64 with a running word in the title, the rest running too),
111 at 0.45; below 0.5, queries on subjects never watched ("sourdough") start matching
terse, unrelated titles. By meaning alone, titles that barely name their subject score
below it ("MOAB240: UNTIL I BREAK | An Ultra Running Documentary" 0.43, a Barkley
Marathons film 0.34): the first is still found by keyword, the second not at all
(ADR 0003)."""


class VectorIndex:
    """Vectors by video id, searchable by cosine similarity."""

    def __init__(self, vectors: Mapping[str, NDArray[np.float32]]):
        self._ids = list(vectors)
        matrix = (
            np.stack([vectors[i] for i in self._ids]).astype(np.float32)
            if self._ids
            else np.zeros((0, 0), np.float32)
        )
        self._matrix = _normalized(matrix)

    def similar(self, query: NDArray[np.float32]) -> list[str]:
        """Ids whose vector is at least MIN_SIMILARITY to `query`, most similar first."""
        if not self._ids:
            return []
        scores = self._matrix @ _normalized(np.asarray(query, np.float32).reshape(1, -1))[0]
        order = np.argsort(-scores, kind="stable")
        return [self._ids[n] for n in order if scores[n] >= MIN_SIMILARITY]


def _normalized(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(norms == 0, 1, norms)).astype(np.float32)
