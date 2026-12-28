"""Collect the rating set: about 20 Candidates for each of a few Requests, gathered as
suggest_videos gathers them, and a frozen copy of the Store (ADR 0005, layout in
`scripts/rating_set.py`).

Usage: uv run python -m scripts.collect_rating_set [--requests FILE] [--store DB]
    [--out FOLDER] [--per-request 20] [--baseline 5] [--overwrite] [--show-text]

Uses the real YouTube session (Firefox), the Data API (YOUTUBE_API_KEY; one search per
search given, else one for a Request's words, 100 quota units each; the total is printed
first) and the local embedding model. The Requests file (default
~/.youtube_mcp/rating_requests.txt) holds one Request per line: its words (`-` for no
Request), then optionally `|` and suggest_videos' other inputs separated by `;`:
`search=<query>` (once per search, at most 3), `familiarity=usual|adjacent|new`,
`max_age_days=<n>`, `popular`, `max_minutes=<n>`. Blank lines and lines starting with
`#` are ignored. A bad file is refused, naming the line but none of its text, before any
quota is spent.

The live Store (default ~/.youtube_mcp/youtube_mcp.db) is only read, through a read-only
connection, and copied into the set folder; everything else works on that copy, so the
server may keep running. Logs no Suggestion.

Each Request's Candidates are the baseline's top `--baseline` (YouTube's order for the
Request's searches, taken in turns, or for its words; the home feed without either), then
the current ranking's picks, then a random sample of the rest, up to `--per-request`.
Gathering applies the maximum age and length to every source, so to both.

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
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast, get_args

from fastmcp.exceptions import ToolError

from scripts.rating_set import (
    RATINGS_FILE,
    SET_FILE,
    RatingSet,
    SetRequest,
    baseline_order,
    outside_repo,
    write_set,
)
from youtube_mcp.data_api import DataApi
from youtube_mcp.embedder import Embedder
from youtube_mcp.server import (
    MAX_AGE_DAYS,
    REQUEST_MAX_LENGTH,
    SEARCH_MAX_LENGTH,
    Clock,
    Gathered,
    offline_gatherer,
    suggest_request,
)
from youtube_mcp.session import YouTubeSession
from youtube_mcp.store import Store, default_path
from youtube_mcp.suggest import (
    MAX_SEARCHES,
    USUAL,
    Familiarity,
    Request,
    SuggestSettings,
    rank,
)

NO_REQUEST = "-"
INPUTS = ("search", "familiarity", "max_age_days", "popular", "max_minutes")
"""The inputs a Requests file line can give after `|`."""
SEARCH_QUOTA = 100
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


class _Swallow(logging.NullHandler):
    pass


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
        if not show_text and not any(isinstance(h, _Swallow) for h in logging.root.handlers):
            # A source given up on may still fail, naming a watched video, as the script
            # exits: keep the last-resort handler from printing it.
            logging.root.addHandler(_Swallow())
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
    searches = sum(a.searches_run for a in requests)
    print(
        f"This collection runs {searches} YouTube search{'' if searches == 1 else 'es'}: "
        f"{searches * SEARCH_QUOTA} Data API quota units, plus 1 for each 50 Candidates "
        "whose details aren't cached.",
        file=sys.stderr,
    )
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
            for n, asked in enumerate(requests, start=1):
                text = asked.text
                shown = f": {text or '(none)'}" if args.show_text else ""
                print(f"Request r{n}{shown}", file=sys.stderr)
                try:
                    gathered = gather(asked.request, asked.max_minutes)
                except ToolError as e:  # e.g. no source answered, or no details
                    if args.show_text:
                        raise SystemExit(f"r{n} ({text or 'no Request'}): {e}") from None
                    raise SystemExit(
                        f"Gathering Candidates failed for r{n} (pass --show-text to see why)."
                    ) from None
                # Feedback saved without a vector, embedded to rank: saved in the frozen
                # copy (never the live Store), so the replay applies it as collection did.
                for seq, vector, model in gathered.embedded_feedback:
                    store.set_feedback_vector(seq, vector, model)
                collected.append(
                    pick(
                        f"r{n}",
                        gathered,
                        args.per_request,
                        args.baseline,
                        rng,
                        args.show_text,
                        asked.max_minutes,
                    )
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


@dataclass(frozen=True)
class Asked:
    """A line of the Requests file: suggest_videos' inputs, validated as the tool does."""

    text: str | None
    searches: tuple[str, ...] = ()
    familiarity: Familiarity = USUAL
    max_age_days: int | None = None
    popular: bool = False
    max_minutes: int | None = None

    @property
    def request(self) -> Request | None:
        """The Request as suggest_videos gives it to gathering."""
        return suggest_request(
            self.text, self.searches, self.familiarity, self.max_age_days, self.popular
        )

    @property
    def searches_run(self) -> int:
        """YouTube searches gathering runs for it: 100 quota units each."""
        request = self.request
        return 0 if request is None else len(request.targets)


def read_requests(path: Path) -> list[Asked]:
    """The Requests file's lines. Exits on a bad one, naming its line number but none of
    its text (the user's words, or searches made from them)."""
    lines = path.expanduser().read_text(encoding="utf-8").splitlines()
    requests: dict[Asked, int] = {}
    lines_of: dict[tuple[Request | None, int | None], int] = {}
    for n, line in enumerate((line.strip() for line in lines), start=1):
        if not line or line.startswith("#"):
            continue
        try:
            asked = parse_request(line)
        except ValueError as e:
            raise SystemExit(f"{path} line {n}: {e}.") from None
        same = (asked.request, asked.max_minutes)  # as gathering gets it
        if same in lines_of:
            raise SystemExit(f"{path} line {n}: the same as line {lines_of[same]}.")
        lines_of[same] = n
        requests[asked] = n
    if not requests:
        raise SystemExit(f"{path} lists no Requests.")
    return list(requests)


def parse_request(line: str) -> Asked:
    """A Requests file line; raises ValueError saying what is wrong, never quoting it."""
    words, bar, given = line.partition("|")
    words = words.strip()
    if not words:
        raise ValueError(f"no Request words ({NO_REQUEST} for none)")
    text = None if words == NO_REQUEST else words
    if text is not None and len(text) > REQUEST_MAX_LENGTH:
        raise ValueError(f"the Request is over {REQUEST_MAX_LENGTH} characters")
    if not bar:
        return Asked(text)
    searches: list[str] = []
    values: dict[str, str | None] = {}
    for item in (i.strip() for i in given.split(";")):
        if not item:
            continue
        name, equals, value = (part.strip() for part in item.partition("="))
        if name not in INPUTS:
            raise ValueError(f"unknown input (known: {', '.join(INPUTS)})")
        if name == "search":
            if not value:
                raise ValueError("empty search")
            if len(value) > SEARCH_MAX_LENGTH:
                raise ValueError(f"a search is over {SEARCH_MAX_LENGTH} characters")
            searches.append(value)
        elif name in values:
            raise ValueError(f"{name} given twice")
        else:
            values[name] = value if equals else None
    if len(searches) > MAX_SEARCHES:
        raise ValueError(f"at most {MAX_SEARCHES} searches")
    familiarity = values.get("familiarity", USUAL)
    if familiarity not in get_args(Familiarity):
        raise ValueError(f"familiarity must be one of {', '.join(get_args(Familiarity))}")
    if values.get("popular", None) is not None:
        raise ValueError("popular takes no value")
    return Asked(
        text,
        tuple(searches),
        cast(Familiarity, familiarity),
        _whole(values, "max_age_days", MAX_AGE_DAYS),
        "popular" in values,
        _whole(values, "max_minutes"),
    )


def _whole(values: dict[str, str | None], name: str, most: int | None = None) -> int | None:
    if name not in values:
        return None
    value = values[name] or ""
    whole = int(value) if value.isascii() and value.isdigit() else 0
    if most is not None and not 1 <= whole <= most:
        raise ValueError(f"{name} must be a whole number from 1 to {most}")
    if whole < 1:
        raise ValueError(f"{name} must be a whole number of at least 1")
    return whole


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
    max_minutes: int | None = None,
) -> SetRequest:
    """The Request's set: the baseline's top, then the ranking's picks, then a random
    sample of the other Candidates, in the order gathering listed them. A failure names
    the Request's text and the notices only if `show_text`."""
    request, candidates = gathered.request, gathered.candidates
    text = None if request is None else request.text
    asked = SetRequest(
        id=request_id,
        text=text,
        vector=None if request is None else request.vector,
        candidates=[],
        baseline=[],
        notice=" ".join(n for n in dict.fromkeys(gathered.notices) if n) or None,
        searches=() if request is None else request.searches,
        familiarity=USUAL if request is None else request.familiarity,
        max_age_days=None if request is None else request.max_age_days,
        popular=request is not None and request.popular,
        max_minutes=max_minutes,
    )
    if show_text:
        about = f"{request_id} ({text or 'no Request'}): {asked.notice}"
    else:
        about = f"{request_id} (pass --show-text to see the Request and notices)"
    in_baseline = baseline_order(candidates, asked.baseline_sources)
    if not in_baseline:
        raise SystemExit(f"{asked.baseline_source} listed no Candidates for {about}")
    targets = [] if request is None else request.targets
    if any(c.vector is None for c in candidates) or any(v is None for _, _, v in targets):
        raise SystemExit(f"Embedding failed for {about}")
    chosen = dict.fromkeys(c.video.id for c in in_baseline[:baseline_size])
    for r in rank(candidates, gathered.taste, SETTINGS, request, gathered.feedback):
        if len(chosen) >= size:
            break
        chosen.setdefault(r.candidate.video.id)
    rest = [c.video.id for c in candidates if c.video.id not in chosen]
    for video_id in rng.sample(rest, max(0, min(len(rest), size - len(chosen)))):
        chosen[video_id] = None
    return replace(
        asked,
        candidates=[c for c in candidates if c.video.id in chosen],
        baseline=[c.video.id for c in in_baseline if c.video.id in chosen],
    )


if __name__ == "__main__":
    main()
