"""Themes: groups of Taste signals about the same subject, regardless of channel.

Found by density clustering (HDBSCAN) of the signals' vectors, merging groups about the
same subject, then joined by left-out videos close to a Theme (ADR 0003). Pure: the caller
supplies weighted signals and vectors.
"""

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from sklearn.cluster import HDBSCAN

from youtube_mcp.store import Liked, Watched, barely_watched

TOP_THEMES = 12
MIN_THEME_VIDEOS = 5
"""A Theme groups at least this many videos; smaller groups are left out. With the real
model, 8 or more already hides the running Theme (11-13 videos) in a 2,600-signal history."""
MIN_THEME_COHESION = 0.35
"""A group counts as a Theme only if its videos' mean pairwise cosine similarity reaches
this; below it, it is unrelated videos lumped together (HDBSCAN finds groups even among
random vectors). Depends on the embedding model: retune when changing it. With
paraphrase-multilingual-MiniLM-L12-v2, random groups of real videos score about 0.13
(99th percentile 0.25 for 5 videos) and real Themes 0.46-0.97. Rechecked with topics and
tags embedded (#24): random pairs score 0.16; on the labelled history 0.3, 0.35 and 0.4
give the same mean F1 (0.66 before merging), 0.45 drops it to 0.58."""
MIN_SAMPLES = 2
"""HDBSCAN's min_samples: a video is in a dense region when it has this many close
neighbours. The default (MIN_THEME_VIDEOS) kept only the tightest cores; with 2, on a
real history scored against 650 labelled videos (scripts/eval_themes.py), mean F1 rose
from 0.47 to 0.66 and subjects found from 13 to 19 of 20, but one subject then comes out
as several groups: see MERGE_SIMILARITY (#24)."""
MERGE_SIMILARITY = 0.75
"""Groups whose centroids are at least this cosine-similar are one subject and merged,
most similar pair first. On the labelled history 0.75 merged 93 groups into 76 and raised
mean F1 from 0.66 to 0.69; at 0.7 and below unrelated subjects merged and precision fell.
Depends on the embedding model and text: retune when changing them."""
ATTACH_SIMILARITY = 0.55
"""A video HDBSCAN leaves out joins the Theme whose centroid it is most similar to, if
the cosine similarity reaches this. HDBSCAN keeps only dense cores: on a real history it
put 13 of ~75 running videos in the running Theme; attaching at 0.55 brings in 46 at about
83% precision. Depends on the embedding model: retune when changing it. Rechecked with
topics and tags embedded (#24): on the labelled history 0.5 and 0.45 trade precision for
recall at the same mean F1 (0.66 before merging) and put fewer distinct subjects in the
top 12; 0.6 lowers F1 to 0.63."""
KEYWORDS = 5
SAMPLES = 5

_WORD = re.compile(r"[^\W\d_]{3,}")
"""A keyword candidate: a run of three or more letters."""
_FILLER = frozenset(
    """
    the and for with you your are was were this that these those from have has had not but
    all any can how why what when where who which will just more most than then into out
    about over after before our its his her their them they she him one two new
    get got make made best top full part video videos official episode live ever
    explained feat
    """.split()
)
"""Common English words and YouTube title filler, never keywords."""


class ThemeSample(BaseModel):
    """A video in a Theme: its ID (e.g. for `get_up_next`) and title."""

    id: str
    title: str


class Theme(BaseModel):
    videos: int = Field(description="Watched or Liked videos in this Theme.")
    channels: int = Field(description="Distinct channels those videos come from.")
    last_seen: date | None = Field(
        description="The latest Watch day of this Theme's Watch history entries; null if none "
        "is known."
    )
    keywords: list[str] = Field(
        description="Up to 5 title words more common in this Theme than overall, lowercased."
    )
    samples: list[ThemeSample] = Field(
        description="Up to 5 videos from this Theme, most recent first."
    )


@dataclass(frozen=True)
class Signal:
    """A Taste signal with its ranking weight and recency (1 = newest, falling with age)."""

    video: Watched | Liked
    weight: float
    recency: float


def themes(signals: Sequence[Signal], vectors: Mapping[str, NDArray[np.float32]]) -> list[Theme]:
    """The top Themes among `signals`, best first. Barely watched entries and signals
    without a vector don't count; videos that fit no group are left out."""
    return [theme for theme, _ in themes_with_members(signals, vectors)]


def themes_with_members(
    signals: Sequence[Signal], vectors: Mapping[str, NDArray[np.float32]]
) -> list[tuple[Theme, list[str]]]:
    """`themes`, each with the ids of all its videos (e.g. to place other videos in it)."""
    by_id = _counted(signals, vectors)
    ranked = _ranked_groups(by_id, vectors)[:TOP_THEMES]
    words = {i: _keywords_of(sigs[0].video) for i, sigs in by_id.items()}
    overall = Counter(w for ws in words.values() for w in ws)
    return [(_theme([by_id[i] for i in g], words, overall, len(by_id)), g) for g in ranked]


def theme_members(
    signals: Sequence[Signal], vectors: Mapping[str, NDArray[np.float32]]
) -> list[list[str]]:
    """The video ids of every group `themes` ranks, best first: its Themes are the first
    TOP_THEMES of these. For measuring the clustering against labelled videos."""
    return _ranked_groups(_counted(signals, vectors), vectors)


def _counted(
    signals: Sequence[Signal], vectors: Mapping[str, NDArray[np.float32]]
) -> dict[str, list[Signal]]:
    """The signals that count toward Themes, by video id."""
    by_id: dict[str, list[Signal]] = {}
    for s in signals:
        if s.video.id in vectors and not barely_watched(s.video):
            by_id.setdefault(s.video.id, []).append(s)
    return by_id


def _ranked_groups(
    by_id: dict[str, list[Signal]], vectors: Mapping[str, NDArray[np.float32]]
) -> list[list[str]]:
    """Every group found among `by_id`'s videos, highest summed signal weight first."""
    ids = list(by_id)
    if len(ids) < MIN_THEME_VIDEOS:
        return []
    points = np.stack([vectors[i] for i in ids]).astype(np.float64)
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    points /= np.where(norms == 0, 1.0, norms)
    groups = _attach_leftovers(_merged(_clusters(ids, points), ids, points), ids, points)
    weights = [sum(s.weight for i in g for s in by_id[i]) for g in groups]
    return [g for _, g in sorted(zip(weights, groups, strict=True), key=lambda p: -p[0])]


def _clusters(ids: list[str], points: NDArray[np.float64]) -> list[list[str]]:
    """Cohesive groups of `ids` whose unit-length `points` are dense together; noise and
    groups of unrelated videos are dropped.

    A single group is allowed only when no split into several is found: allowing it always
    lets HDBSCAN lump every Theme and all noise into one when the noise is evenly spread.
    """
    for single in (False, True):
        labels = (
            HDBSCAN(
                min_cluster_size=MIN_THEME_VIDEOS,
                min_samples=MIN_SAMPLES,
                allow_single_cluster=single,
                copy=True,
            )
            .fit(points)
            .labels_
        )
        groups: dict[int, list[int]] = {}
        for row, label in enumerate(labels):
            if label >= 0:
                groups.setdefault(int(label), []).append(row)
        if groups:
            return [
                [ids[r] for r in rows]
                for rows in groups.values()
                if _cohesion(points[rows]) >= MIN_THEME_COHESION
            ]
    return []


def _merged(
    groups: list[list[str]], ids: list[str], points: NDArray[np.float64]
) -> list[list[str]]:
    """`groups`, with every pair whose centroids reach MERGE_SIMILARITY merged, most
    similar pair first; a merged group's centroid is that of all its videos."""
    row = {i: r for r, i in enumerate(ids)}
    merged = [list(g) for g in groups]
    sums = [points[[row[i] for i in g]].sum(axis=0) for g in merged]
    while len(merged) > 1:
        centroids = np.stack(sums)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        similarity = centroids @ centroids.T
        np.fill_diagonal(similarity, -1.0)
        a, b = np.unravel_index(int(similarity.argmax()), similarity.shape)
        if similarity[a, b] < MERGE_SIMILARITY:
            break
        a, b = min(a, b), max(a, b)
        merged[a] += merged.pop(b)
        sums[a] = sums[a] + sums.pop(b)
    return merged


def _attach_leftovers(
    groups: list[list[str]], ids: list[str], points: NDArray[np.float64]
) -> list[list[str]]:
    """`groups`, each joined by the left-out `ids` most similar to its centroid, when that
    similarity reaches ATTACH_SIMILARITY. Centroids are those of the groups as found."""
    if not groups:
        return groups
    row = {i: r for r, i in enumerate(ids)}
    centroids = np.stack([points[[row[i] for i in g]].mean(axis=0) for g in groups])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    grouped = {i for g in groups for i in g}
    left = [r for r, i in enumerate(ids) if i not in grouped]
    joined = [list(g) for g in groups]
    if left:
        similarity = points[left] @ centroids.T
        for r, sims in zip(left, similarity, strict=True):
            best = int(sims.argmax())
            if sims[best] >= ATTACH_SIMILARITY:
                joined[best].append(ids[r])
    return joined


def _cohesion(points: NDArray[np.float64]) -> float:
    """Mean pairwise cosine similarity of unit-length `points` (at least two).

    The sum of all pairwise dot products, self-pairs included, is the squared length of
    the points' sum; each self-pair adds 1. No n x n matrix needed."""
    n = len(points)
    total = points.sum(axis=0)
    return (float(total @ total) - n) / (n * (n - 1))


def _theme(
    members: list[list[Signal]], words: dict[str, set[str]], overall: Counter[str], total: int
) -> Theme:
    videos = [s[0].video for s in members]
    days = [
        s.video.watched_on
        for sigs in members
        for s in sigs
        if isinstance(s.video, Watched) and s.video.watched_on is not None
    ]
    inside = Counter(w for v in videos for w in words[v.id])
    # Over-represented: share of this Theme's videos with the word, against the share overall.
    lift = {w: (n / len(videos)) / (overall[w] / total) for w, n in inside.items() if n >= 2}
    keywords = sorted((w for w in lift if lift[w] > 1), key=lambda w: (-inside[w] * lift[w], w))
    by_recency = sorted(members, key=lambda sigs: -max(s.recency for s in sigs))
    return Theme(
        videos=len(videos),
        channels=len({v.channel for v in videos}),
        last_seen=max(days, default=None),
        keywords=keywords[:KEYWORDS],
        samples=[
            ThemeSample(id=sigs[0].video.id, title=sigs[0].video.title)
            for sigs in by_recency[:SAMPLES]
        ],
    )


def _keywords_of(video: Watched | Liked) -> set[str]:
    return _words(video.title) - _words(video.channel) - _FILLER


def _words(text: str) -> set[str]:
    return {w.casefold() for w in _WORD.findall(text)}
