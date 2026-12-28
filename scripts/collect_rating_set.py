"""Collect the rating set: about 20 Candidates for each of a few Requests, gathered as
suggest_videos gathers them, and a frozen copy of the Store (ADR 0005, layout in
`scripts/rating_set.py`).

Usage: uv run python -m scripts.collect_rating_set [--requests FILE] [--store DB]
    [--out FOLDER] [--per-request 20] [--baseline 5] [--overwrite] [--show-text]

Uses the real YouTube session (Firefox), the Data API (YOUTUBE_API_KEY; one search per
Request, 100 quota units each) and the local embedding model. The Requests file (default
~/.youtube_mcp/rating_requests.txt) holds one Request per line; `-` alone means no
Request; blank lines and lines starting with `#` are ignored.

The live Store (default ~/.youtube_mcp/youtube_mcp.db) is only read, through a read-only
connection, and copied into the set folder; everything else works on that copy, so the
server may keep running. Logs no Suggestion.

Each Request's Candidates are the baseline's top `--baseline` (home feed order without a
Request, YouTube search order with one), then the current ranking's picks, then a random
sample of the rest, up to `--per-request`.

Names Requests by id (r1, r2, ...) only: their text, the gathering notices and the logged
warnings (which can name watched videos) are printed only with --show-text; without it,
only the number of warnings is.
"""

import argparse
import logging
import os
import random
import secrets
import shutil
import sqlite3
import sys
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastmcp.exceptions import ToolError

from scripts.rating_set import (
    RATINGS_FILE,
    SET_FILE,
    RatingSet,
    SetRequest,
    outside_repo,
    write_set,
)
from youtube_mcp.data_api import DataApi
from youtube_mcp.embedder import Embedder
from youtube_mcp.server import Clock, Gathered, offline_gatherer
from youtube_mcp.session import YouTubeSession
from youtube_mcp.store import Store, default_path
from youtube_mcp.suggest import HOME_FEED, YOUTUBE_SEARCH, Request, SuggestSettings, rank

NO_REQUEST = "-"
SETTINGS = SuggestSettings(time_limit_seconds=120, finish_seconds=60)
"""suggest_videos' settings, with more time: a slow source would leave a hole in the set."""


def main(
    argv: Sequence[str] | None = None,
    *,
    session: YouTubeSession | None = None,
    data_api: DataApi | None = None,
    embedder: Embedder | None = None,
    clock: Clock | None = None,
) -> None:
    """Tests pass fakes; otherwise the real adapters are used."""
    home = default_path().parent
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--requests", type=Path, default=home / "rating_requests.txt")
    parser.add_argument("--store", type=Path, default=default_path(), help="the live Store")
    parser.add_argument("--out", type=Path, default=home / "rating_set")
    parser.add_argument("--per-request", type=int, default=20)
    parser.add_argument("--baseline", type=int, default=5)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing set in --out, moving it and its Ratings to a backup folder",
    )
    parser.add_argument(
        "--show-text",
        action="store_true",
        help="also print the Requests and the gathering notices (they can name watched videos)",
    )
    args = parser.parse_args(argv)
    with gathering_logs(args.show_text):
        _collect(args, session, data_api, embedder, clock)


class _Counter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        self.count += 1


@contextmanager
def gathering_logs(show_text: bool) -> Iterator[None]:
    """Log records (warnings and up) printed to stderr only if `show_text`: gathering's
    warnings name their sources, and an Up next source is named by a watched video's
    title. Otherwise they are only counted, and the count printed at the end."""
    handler: logging.Handler
    if show_text:
        handler = logging.StreamHandler(sys.stderr)
        handler.setLevel(logging.WARNING)
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    else:
        handler = _Counter()
    logging.root.addHandler(handler)  # replaces Python's last-resort handler
    try:
        yield
    finally:
        logging.root.removeHandler(handler)
        if isinstance(handler, _Counter) and handler.count:
            print(
                f"{handler.count} warnings were logged and not shown: they can name watched "
                "videos. Pass --show-text to see them.",
                file=sys.stderr,
            )


def _collect(
    args: argparse.Namespace,
    session: YouTubeSession | None,
    data_api: DataApi | None,
    embedder: Embedder | None,
    clock: Clock | None,
) -> None:
    out = outside_repo(args.out)
    live = args.store.expanduser().resolve()
    if not live.is_file():
        raise SystemExit(f"No Store at {live}.")
    if live.parent == out:
        raise SystemExit("--out must not be the live Store's folder.")
    requests = read_requests(args.requests)
    existing = [p.name for p in set_files(out)]
    if existing and not args.overwrite:
        raise SystemExit(
            f"{out} already holds {', '.join(existing)}; pass --overwrite to replace the set "
            "(it and its Ratings are moved to a backup folder)."
        )

    if session is None:
        from youtube_mcp.session import FirefoxSession

        session = FirefoxSession(os.environ.get("YOUTUBE_MCP_FIREFOX_PROFILE") or None)
    if data_api is None:
        from youtube_mcp.data_api import HttpDataApi

        data_api = HttpDataApi(os.environ.get("YOUTUBE_API_KEY"))
    if embedder is None:
        from youtube_mcp.local_embedder import LocalEmbedder, default_cache_dir

        embedder = LocalEmbedder(default_cache_dir())
    clock = clock or (lambda: datetime.now(UTC))

    out.mkdir(parents=True, exist_ok=True)
    work = out / ".collecting"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    frozen = f"store-{secrets.token_hex(4)}.db"
    try:
        freeze(live, work / frozen)
        store = Store(work / frozen)
        try:
            gather = offline_gatherer(
                SETTINGS,
                store=store,
                session=session,
                data_api=data_api,
                clock=clock,
                embedder=embedder,
            )
            seed = secrets.randbelow(2**32)
            rng = random.Random(seed)
            collected = []
            for n, text in enumerate(requests, start=1):
                shown = f": {text or '(none)'}" if args.show_text else ""
                print(f"Request r{n}{shown}", file=sys.stderr)
                try:
                    gathered = gather(None if text is None else Request(text), None)
                except ToolError as e:  # no source answered; the message names them all
                    if args.show_text:
                        raise SystemExit(f"r{n} ({text or 'no Request'}): {e}") from None
                    raise SystemExit(
                        f"No source of Candidates answered for r{n} (pass --show-text to see "
                        "which failed and why)."
                    ) from None
                # Feedback saved without a vector, embedded to rank: saved in the frozen
                # copy (never the live Store), so the replay applies it as collection did.
                for seq, vector, model in gathered.embedded_feedback:
                    store.set_feedback_vector(seq, vector, model)
                collected.append(
                    pick(f"r{n}", gathered, args.per_request, args.baseline, rng, args.show_text)
                )
        finally:
            store.close()
        write_set(work, RatingSet(clock(), embedder.model, collected, seed, frozen))
        backup = install(work, out, frozen)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    total = sum(len(r.candidates) for r in collected)
    print(f"Collected {total} Candidates for {len(collected)} Requests in {out}.")
    if backup:
        print(f"The previous set and its Ratings are in {backup}.")


def set_files(folder: Path) -> list[Path]:
    """The files of a set in `folder`: set, frozen Stores and Ratings (not backups)."""
    found = [folder / n for n in (SET_FILE, RATINGS_FILE) if (folder / n).exists()]
    return found + sorted(folder.glob("store*.db"))


def install(work: Path, out: Path, frozen: str) -> Path | None:
    """Move the new set from `work` into `out`; returns the backup folder holding the set
    it replaces, with its frozen Store and Ratings, if there was one.

    At every step `out` holds a complete set: the old one is linked into the backup first,
    its Ratings moved there (they don't belong to the new set), the new frozen Store moved
    in under its own name, then `set.json` replaced in one step, and only then the old
    Stores removed."""
    old = set_files(out)
    backup = None
    if old:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup = out / f"backup-{stamp}"
        n = 1
        while backup.exists():
            n += 1
            backup = out / f"backup-{stamp}-{n}"
        backup.mkdir()
        for path in old:
            if path.name != RATINGS_FILE:
                try:
                    os.link(path, backup / path.name)
                except OSError:
                    shutil.copy2(path, backup / path.name)
        if (out / RATINGS_FILE).exists():
            (out / RATINGS_FILE).replace(backup / RATINGS_FILE)
    (work / frozen).replace(out / frozen)
    (work / SET_FILE).replace(out / SET_FILE)
    for path in old:
        if path.name not in (SET_FILE, RATINGS_FILE, frozen):
            path.unlink(missing_ok=True)
    return backup


def read_requests(path: Path) -> list[str | None]:
    lines = [line.strip() for line in path.expanduser().read_text(encoding="utf-8").splitlines()]
    requests = [
        None if line == NO_REQUEST else line for line in lines if line and not line.startswith("#")
    ]
    if not requests:
        raise SystemExit(f"{path} lists no Requests.")
    if len(set(requests)) < len(requests):
        raise SystemExit(f"{path} lists a Request twice.")
    return requests


def freeze(live: Path, copy: Path) -> None:
    """Copy the live Store into `copy` through a read-only connection: consistent even
    while the server writes, and never writing or migrating the live Store."""
    with closing(sqlite3.connect(f"{live.as_uri()}?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(copy)) as target:
            source.backup(target)


def pick(
    request_id: str,
    gathered: Gathered,
    size: int,
    baseline_size: int,
    rng: random.Random,
    show_text: bool = False,
) -> SetRequest:
    """The Request's set: the baseline's top, then the ranking's picks, then a random
    sample of the other Candidates, in the order gathering listed them. A failure names
    the Request's text and the notices only if `show_text`."""
    request, candidates = gathered.request, gathered.candidates
    text = None if request is None else request.text
    source = HOME_FEED if request is None else YOUTUBE_SEARCH
    notice = " ".join(n for n in dict.fromkeys(gathered.notices) if n) or None
    if show_text:
        about = f"{request_id} ({text or 'no Request'}): {notice}"
    else:
        about = f"{request_id} (pass --show-text to see the Request and notices)"
    in_baseline = sorted(
        (c for c in candidates if source in c.places), key=lambda c: c.places[source]
    )
    if not in_baseline:
        raise SystemExit(f"{source} listed no Candidates for {about}")
    if any(c.vector is None for c in candidates) or (request and request.vector is None):
        raise SystemExit(f"Embedding failed for {about}")
    chosen = dict.fromkeys(c.video.id for c in in_baseline[:baseline_size])
    for r in rank(candidates, gathered.taste, SETTINGS, request, gathered.feedback):
        if len(chosen) >= size:
            break
        chosen.setdefault(r.candidate.video.id)
    rest = [c.video.id for c in candidates if c.video.id not in chosen]
    for video_id in rng.sample(rest, max(0, min(len(rest), size - len(chosen)))):
        chosen[video_id] = None
    return SetRequest(
        id=request_id,
        text=text,
        vector=None if request is None else request.vector,
        candidates=[c for c in candidates if c.video.id in chosen],
        baseline=[c.video.id for c in in_baseline if c.video.id in chosen],
        notice=notice,
    )


if __name__ == "__main__":
    main()
