"""The rating set and its Ratings on disk (ADR 0005), shared by the measuring scripts.

A rating set is one folder (default ~/.youtube_mcp/rating_set: it holds personal data,
so never inside the repo) holding:

- `set.json`: the Requests and their Candidates (`load_set`). Per Request: its text
  (null: no Request) and vector, its Candidates with their details, every source that
  listed them with their place (0 = top) and their vectors, and `baseline`, the set's
  Candidates in YouTube's own order (home feed without a Request, YouTube search with one).
- `store-<token>.db`, named in `set.json`: a frozen copy of the Store taken when the set
  was collected, so that later watches can't leak into a replay (`frozen_store`). Each set
  has its own name, so a new set replaces an old one by replacing `set.json` alone.
- `ratings.json`: the Ratings, kept apart from the set so that nothing reading the set
  sees them (`load_ratings`), with the seed of the shuffled rating order and the name of
  the set they rate; Ratings of any other set are neither read nor saved there.
- `backup-<time>/`: a set replaced with `--overwrite`, with its frozen Store and Ratings;
  a set folder in its own right.

Vectors are stored as float32 values written as JSON numbers, which read back exactly.
"""

import json
import os
import random
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from youtube_mcp.data_api import VideoDetails
from youtube_mcp.store import Store
from youtube_mcp.suggest import HOME_FEED, YOUTUBE_SEARCH, Candidate, Request

SET_FILE = "set.json"
STORE_FILE = "store.db"
"""The frozen Store's name when `set.json` names none."""
RATINGS_FILE = "ratings.json"
FORMAT = 1
REPO = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class SetRequest:
    """A Request of the set and the Candidates gathered for it."""

    id: str
    text: str | None
    """None: suggestions asked for without a Request."""
    vector: NDArray[np.float32] | None
    candidates: list[Candidate]
    """In the order gathering first listed them."""
    baseline: list[str]
    """The video ids of the Candidates the baseline source listed, in its order."""
    notice: str | None = None
    """What gathering reported, e.g. a skipped source."""

    @property
    def request(self) -> Request | None:
        """The Request for `suggest.rank`."""
        return None if self.text is None else Request(self.text, self.vector)

    @property
    def baseline_source(self) -> str:
        return HOME_FEED if self.text is None else YOUTUBE_SEARCH


@dataclass(frozen=True)
class RatingSet:
    collected_at: datetime
    model: str
    """The Embedder model of every vector, in the set and in the frozen Store."""
    requests: list[SetRequest]
    sample_seed: int | None = None
    """Seeded the random sample of each Request's Candidates."""
    store_file: str = STORE_FILE
    """The frozen Store's file name in the set folder."""


@dataclass(frozen=True)
class Rating:
    would_watch: bool
    knew: bool
    """Whether the rater already knew the video."""
    rated_at: datetime


@dataclass(frozen=True)
class Ratings:
    seed: int
    """Seeds the shuffled rating order (`rating_order`)."""
    by_item: dict[tuple[str, str], Rating]
    """By (Request id, video id)."""
    set_name: str
    """The set they rate: its frozen Store's name (`store_file`), unique to each set.
    Request ids repeat across sets, so Ratings are only ever read or saved beside the set
    they name."""


class OtherSet(ValueError):
    """Ratings that don't name the set in the folder."""


def load_set(folder: Path) -> RatingSet:
    data = json.loads((folder / SET_FILE).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{folder / SET_FILE}: unknown format {data.get('format')!r}")
    return RatingSet(
        collected_at=datetime.fromisoformat(data["collected_at"]),
        model=data["model"],
        sample_seed=data.get("sample_seed"),
        store_file=data.get("store", STORE_FILE),
        requests=[
            SetRequest(
                id=r["id"],
                text=r["text"],
                vector=_vector(r["vector"]),
                candidates=[
                    Candidate(
                        VideoDetails.model_validate(c["video"]), c["places"], _vector(c["vector"])
                    )
                    for c in r["candidates"]
                ],
                baseline=r["baseline"],
                notice=r.get("notice"),
            )
            for r in data["requests"]
        ],
    )


def write_set(folder: Path, rating_set: RatingSet) -> None:
    data = {
        "format": FORMAT,
        "collected_at": rating_set.collected_at.isoformat(),
        "model": rating_set.model,
        "sample_seed": rating_set.sample_seed,
        "store": rating_set.store_file,
        "requests": [
            {
                "id": r.id,
                "text": r.text,
                "vector": _listed(r.vector),
                "baseline": r.baseline,
                "notice": r.notice,
                "candidates": [
                    {
                        "video": c.video.model_dump(mode="json", exclude={"url"}),
                        "places": dict(c.places),
                        "vector": _listed(c.vector),
                    }
                    for c in r.candidates
                ],
            }
            for r in rating_set.requests
        ],
    }
    atomic_write(folder / SET_FILE, json.dumps(data, ensure_ascii=False, indent=1))


def frozen_store(folder: Path) -> Store:
    """The Store as it was when the set was collected. Opening it may migrate this copy.
    Raises FileNotFoundError when it is missing, rather than opening a new, empty one."""
    path = folder / store_file(folder)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: the frozen Store named in {SET_FILE} is missing")
    return Store(path)


def store_file(folder: Path) -> str:
    """The name of the set's frozen Store."""
    data = json.loads((folder / SET_FILE).read_text(encoding="utf-8"))
    return Path(data.get("store") or STORE_FILE).name


def load_ratings(folder: Path) -> Ratings | None:
    """The Ratings of the set in `folder`, or None before rating started. Raises
    `OtherSet` for Ratings naming another set, or none (written before Ratings named
    their set: there is no telling which set they rate)."""
    path = folder / RATINGS_FILE
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path}: unknown format {data.get('format')!r}")
    name = data.get("set")
    if name is None:
        raise OtherSet(f"{path}: these Ratings name no set, so they may rate another one")
    if name != store_file(folder):
        raise OtherSet(f"{path}: these Ratings are of another set ({name})")
    return Ratings(
        set_name=name,
        seed=data["seed"],
        by_item={
            (r["request"], r["video"]): Rating(
                r["would_watch"], r["knew"], datetime.fromisoformat(r["rated_at"])
            )
            for r in data["ratings"]
        },
    )


def save_ratings(folder: Path, ratings: Ratings) -> None:
    """Raises `OtherSet`, saving nothing, when `folder` now holds another set than the one
    the Ratings rate (e.g. replaced while a rating page was running)."""
    if ratings.set_name != store_file(folder):
        raise OtherSet(f"{folder} now holds another set than the one being rated")
    data: dict[str, Any] = {
        "format": FORMAT,
        "set": ratings.set_name,
        "seed": ratings.seed,
        "ratings": [
            {
                "request": request,
                "video": video,
                "would_watch": r.would_watch,
                "knew": r.knew,
                "rated_at": r.rated_at.isoformat(),
            }
            for (request, video), r in ratings.by_item.items()
        ],
    }
    atomic_write(folder / RATINGS_FILE, json.dumps(data, indent=1))


def rating_order(rating_set: RatingSet, seed: int) -> list[tuple[str, str]]:
    """Every (Request id, video id) in the order they are rated: Requests in a shuffled
    order, each Request's Candidates shuffled, so no source's order shows."""
    rng = random.Random(seed)
    requests = list(rating_set.requests)
    rng.shuffle(requests)
    order = []
    for r in requests:
        ids = [c.video.id for c in r.candidates]
        rng.shuffle(ids)
        order += [(r.id, i) for i in ids]
    return order


def atomic_write(path: Path, text: str) -> None:
    """Write `text` to `path` so that it holds either the old or the whole new text."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def outside_repo(folder: Path) -> Path:
    """`folder`, resolved; refuses one inside the repo, which is public."""
    resolved = folder.expanduser().resolve()
    if resolved.is_relative_to(REPO):
        raise SystemExit(f"{folder} is inside the repo; rating data must stay outside it.")
    return resolved


def _vector(values: list[float] | None) -> NDArray[np.float32] | None:
    return None if values is None else np.asarray(values, np.float32)


def _listed(vector: NDArray[np.float32] | None) -> list[float] | None:
    return None if vector is None else np.asarray(vector, np.float32).tolist()
