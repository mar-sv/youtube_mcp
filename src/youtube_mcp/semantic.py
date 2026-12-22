"""Meaning-based matching for search_history (ADR 0003): cosine similarity of a query
vector against stored Watch history vectors."""

from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

MIN_SIMILARITY = 0.47
"""A Watch history entry matches a query by meaning when the cosine similarity of their
vectors is at least this. Depends on the embedding model and the embedded text: retune
when changing either. With paraphrase-multilingual-MiniLM-L12-v2 over a real 6,000-video
history embedded with topics and tags (#24), "ultra running" matched 76 videos at 0.47
(71 with a running word in the title), 42 at 0.5; "sourdough", never watched, matched 2
terse, unrelated titles, 8 at 0.42. (Title and channel alone gave 70 at 0.5, with 4 for
"sourdough": the longer text lowers a short query's similarity.) By meaning alone, titles
that barely name their subject score below it ("MOAB240: UNTIL I BREAK | An Ultra Running
Documentary" 0.49, a Barkley Marathons film 0.27): the first is still found
by keyword, the second not at all (ADR 0003)."""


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
