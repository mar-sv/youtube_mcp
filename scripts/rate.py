"""The rating page: rate a collected rating set blind, in a browser (ADR 0005).

Usage: uv run python -m scripts.rate [--set FOLDER] [--port 0]

Serves on 127.0.0.1 only (port 0: any free port; the URL is printed). From another
device, use an SSH tunnel (see README). Shows each Candidate with its Request, in a
shuffled order, without where it came from, and asks whether the rater would watch it
for the Request and whether they already knew it. Every answer is saved at once to
`ratings.json` in the set folder; reopening continues where the rater stopped, in the
same order, and any answer can be changed by going back to it.
"""

import argparse
import secrets
import sys
import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from scripts.rating_set import (
    RATINGS_FILE,
    OtherSet,
    Rating,
    Ratings,
    load_ratings,
    load_set,
    outside_repo,
    rating_order,
    save_ratings,
)
from youtube_mcp.data_api import VideoDetails
from youtube_mcp.descriptions import short_description
from youtube_mcp.store import default_path

ANSWERS = {
    "watch-new": (True, False, "Would watch · new to me"),
    "watch-knew": (True, True, "Would watch · knew it"),
    "skip-new": (False, False, "Wouldn't watch · new to me"),
    "skip-knew": (False, True, "Wouldn't watch · knew it"),
}
"""Answer: (would watch, knew it, button label). Keys 1-4 in this order."""
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


class RatingSession:
    """The set in rating order, and its Ratings, saved after every answer."""

    def __init__(self, folder: Path):
        self.folder = folder
        rating_set = load_set(folder)
        try:
            ratings = load_ratings(folder)
        except (ValueError, KeyError, TypeError) as e:
            raise SystemExit(f"Can't use {folder / RATINGS_FILE} ({e}); left it as it is.") from e
        if ratings is None:
            ratings = Ratings(
                seed=secrets.randbelow(2**32), by_item={}, set_name=rating_set.store_file
            )
            save_ratings(folder, ratings)
        self.ratings = ratings
        self.order = rating_order(rating_set, ratings.seed)
        requests = {r.id: r for r in rating_set.requests}
        self.texts = {r.id: r.text for r in rating_set.requests}
        self.videos: dict[tuple[str, str], VideoDetails] = {
            (r.id, c.video.id): c.video for r in requests.values() for c in r.candidates
        }
        self.lock = threading.Lock()

    def rated(self) -> int:
        return sum(item in self.ratings.by_item for item in self.order)

    def next_unrated(self, after: int = 0) -> int | None:
        """The first unrated item (1-based) after `after`, else the first before it."""
        n = len(self.order)
        for k in range(n):
            i = (after + k) % n
            if self.order[i] not in self.ratings.by_item:
                return i + 1
        return None

    def answer(self, n: int, would_watch: bool, knew: bool) -> None:
        """Raises `OtherSet`, saving nothing, when the set was replaced since starting."""
        with self.lock:
            item = self.order[n - 1]
            before = self.ratings.by_item.get(item)
            self.ratings.by_item[item] = Rating(would_watch, knew, datetime.now(UTC))
            try:
                save_ratings(self.folder, self.ratings)
            except OtherSet:
                if before is None:
                    del self.ratings.by_item[item]
                else:
                    self.ratings.by_item[item] = before
                raise


def make_handler(session: RatingSession) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not self._local():
                return
            path = urlsplit(self.path).path
            if path == "/":
                n = session.next_unrated()
                self._redirect("/done" if n is None else f"/item/{n}")
            elif path == "/done":
                self._page("Done", _done(session))
            elif (n := self._item(path)) is not None:
                self._page(f"Rate {n} of {len(session.order)}", _item(session, n))

        def do_POST(self) -> None:
            if not self._local():
                return
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            n = self._item(urlsplit(self.path).path)
            if n is None:
                return
            try:
                length = max(0, int(self.headers.get("Content-Length") or 0))
            except ValueError:
                length = 0
            form = parse_qs(self.rfile.read(min(length, 10_000)).decode("utf-8", "replace"))
            answer = ANSWERS.get((form.get("answer") or [""])[0])
            if answer is None:
                self.send_error(HTTPStatus.BAD_REQUEST, "Unknown answer")
                return
            try:
                session.answer(n, answer[0], answer[1])
            except OtherSet:
                self.send_error(
                    HTTPStatus.CONFLICT,
                    "The rating set was replaced",
                    "The rating set was replaced since this page started, so this answer "
                    "was not saved. Stop and restart scripts.rate to rate the new set.",
                )
                return
            following = session.next_unrated(after=n)
            self._redirect("/done" if following is None else f"/item/{following}")

        def _local(self) -> bool:
            """Refuse other Host names: a web page can't reach the page by DNS tricks."""
            host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
            if host not in LOCAL_HOSTS:
                self.send_error(HTTPStatus.FORBIDDEN)
                return False
            return True

        def _item(self, path: str) -> int | None:
            parts = path.split("/")
            if len(parts) == 3 and parts[1] == "item" and parts[2].isdigit():
                n = int(parts[2])
                if 1 <= n <= len(session.order):
                    return n
            self.send_error(HTTPStatus.NOT_FOUND)
            return None

        def _redirect(self, location: str) -> None:
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _page(self, title: str, body: str) -> None:
            data = _html(title, body).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass  # quiet: the terminal shows the URL only

    return Handler


def main(
    argv: Sequence[str] | None = None,
    *,
    on_ready: Callable[[HTTPServer], None] | None = None,
) -> None:
    """Serve until interrupted. Tests pass `on_ready` to get the running server."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--set", type=Path, default=default_path().parent / "rating_set")
    parser.add_argument("--port", type=int, default=0, help="0: any free port")
    args = parser.parse_args(argv)
    folder = outside_repo(args.set)
    session = RatingSession(folder)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(session))
    print(
        f"Rating page: http://127.0.0.1:{server.server_address[1]}/ "
        f"({session.rated()} of {len(session.order)} rated). Ctrl+C stops it.",
        file=sys.stderr,
    )
    if on_ready:
        on_ready(server)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _item(session: RatingSession, n: int) -> str:
    total = len(session.order)
    request_id, video_id = session.order[n - 1]
    v = session.videos[(request_id, video_id)]
    text = session.texts[request_id]
    rating = session.ratings.by_item.get((request_id, video_id))
    question = "Would you watch this for this Request?" if text else "Would you watch this?"
    request = (
        f"Request: <strong>{escape(text)}</strong>"
        if text
        else "No Request: <strong>just something good to watch</strong>"
    )
    buttons = []
    for key, (value, (watch, knew, label)) in enumerate(ANSWERS.items(), start=1):
        pressed = rating is not None and (rating.would_watch, rating.knew) == (watch, knew)
        buttons.append(
            f'<button name="answer" value="{value}" data-key="{key}" '
            f'aria-pressed="{"true" if pressed else "false"}">'
            f"<kbd>{key}</kbd> {label}</button>"
        )
    prev = f'<a href="/item/{n - 1}" rel="prev">← Previous</a>' if n > 1 else "<span></span>"
    next_ = f'<a href="/item/{n + 1}" rel="next">Next →</a>' if n < total else "<span></span>"
    description = short_description(v.description)
    return f"""
<p class="progress">Item {n} of {total} · {session.rated()} rated</p>
<p class="request">{request}</p>
<img src="https://i.ytimg.com/vi/{escape(video_id)}/mqdefault.jpg" alt="" width="320" height="180">
<h1>{escape(v.title)}</h1>
<p class="meta">{escape(v.channel)} · {_length(v.duration_seconds)}</p>
<p class="description">{escape(description) or "<em>No description.</em>"}</p>
<form method="post" action="/item/{n}">
<fieldset><legend>{question} Already knew it?</legend>
<div class="answers">{"".join(buttons)}</div>
</fieldset>
</form>
<nav>{prev}<a href="/">First unrated</a>{next_}</nav>
<p class="keys">Keys: 1–4 answer · ← → previous / next. Answers save at once; to change
one, go back to it and answer again.</p>"""


def _done(session: RatingSession) -> str:
    total = len(session.order)
    rated = session.rated()
    if rated < total:
        return f'<h1>{rated} of {total} rated</h1><p><a href="/">Continue</a></p>'
    return (
        f"<h1>All {total} rated</h1><p>Thank you. Your Ratings are saved; you can close "
        'this page and stop the script. To change an answer, <a href="/item/1">go back '
        "to item 1</a>.</p>"
    )


def _length(seconds: int | None) -> str:
    if seconds is None:
        return "length unknown"
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


STYLE = """
body { font: 17px/1.45 system-ui, sans-serif; margin: 0; background: #fafafa; color: #222; }
main { max-width: 40rem; margin: 0 auto; padding: 1rem; }
img { width: 100%; height: auto; aspect-ratio: 16 / 9; background: #ddd; border-radius: 6px; }
h1 { font-size: 1.25rem; margin: .6rem 0 .2rem; }
.progress, .meta, .keys { color: #555; font-size: .9rem; }
.request { background: #fff3c4; padding: .5rem .7rem; border-radius: 6px; }
fieldset { border: 0; padding: 0; margin: 1rem 0; }
legend { font-weight: 600; margin-bottom: .5rem; }
.answers { display: grid; grid-template-columns: 1fr 1fr; gap: .5rem; }
button { font: inherit; padding: .9rem .5rem; border: 2px solid #888; border-radius: 8px;
  background: #fff; cursor: pointer; min-height: 3.2rem; }
button[aria-pressed="true"] { background: #1a73e8; border-color: #1a73e8; color: #fff; }
button:focus-visible, a:focus-visible { outline: 3px solid #f4b400; outline-offset: 2px; }
kbd { font: .8rem ui-monospace, monospace; opacity: .7; }
nav { display: flex; justify-content: space-between; gap: 1rem; margin: 1rem 0; }
@media (max-width: 30rem) {
  body { font-size: 16px; }
  .answers { grid-template-columns: 1fr; }
  kbd { display: none; }
}
"""

SCRIPT = """
document.addEventListener('keydown', e => {
  // A held key repeats: it must not answer the next item too.
  if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const button = document.querySelector(`button[data-key="${e.key}"]`);
  if (button) { button.click(); return; }
  const rel = {ArrowLeft: 'prev', ArrowRight: 'next'}[e.key];
  const link = rel && document.querySelector(`a[rel="${rel}"]`);
  if (link) link.click();
});
"""


def _html(title: str, body: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title><style>{STYLE}</style></head>
<body><main>{body}</main><script>{SCRIPT}</script></body></html>
"""


if __name__ == "__main__":
    main()
