"""The rating page, run through its entry point over HTTP on an ephemeral port, on a
made-up rating set in a temporary folder (spec #26, ticket #34)."""

import http.client
import re
import threading
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from email.message import Message
from http.server import HTTPServer
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlencode

import numpy as np
import pytest

from scripts.rate import main as rate
from scripts.rating_set import (
    Ratings,
    RatingSet,
    SetRequest,
    load_ratings,
    load_set,
    rating_order,
    write_set,
)
from tests.fakes import video
from youtube_mcp.suggest import (
    ADJACENT,
    HOME_FEED,
    YOUTUBE_SEARCH,
    Candidate,
    Search,
    search_source,
    up_next_source,
)

SEED_TITLE = "Seed video zebra"
SOURCE_WORDS = [
    "home feed",
    "Up next",
    "YouTube search",
    "zebra",
    "places",
    "baseline",
    "adjacent",
    "familiarity",
    "max_",
]
"""Nothing about where a Candidate came from, nor the inputs given beside a Request's
words (r1's search is about zebras), may reach the rater."""


def make_set(folder: Path) -> RatingSet:
    def cand(n: int, places: dict[str, int]) -> Candidate:
        v = video(f"vid{n:08d}", f"Pancake recipe {n}", f"Cook {n}", duration=61 * n + 5)
        v = v.model_copy(update={"description": f"How to flip pancake number {n}."})
        return Candidate(v, places, np.full(4, n, np.float32))

    requests = [
        SetRequest(
            "r1",
            "fluffy pancakes",
            np.ones(4, np.float32),
            [
                cand(n, {search_source("zebra stack"): n, up_next_source(SEED_TITLE): 1})
                for n in range(1, 6)
            ],
            baseline=[f"vid{n:08d}" for n in range(1, 6)],
            searches=(Search("zebra stack", np.ones(4, np.float32)),),
            familiarity=ADJACENT,
            max_age_days=7,
            popular=True,
            max_minutes=20,
        ),
        SetRequest(
            "r2",
            None,
            None,
            [cand(n, {HOME_FEED: n - 6}) for n in range(6, 11)],
            baseline=[f"vid{n:08d}" for n in range(6, 11)],
            familiarity=ADJACENT,
        ),
    ]
    found = RatingSet(datetime(2026, 1, 1, tzinfo=UTC), "fake-embedder", requests)
    folder.mkdir()
    write_set(folder, found)
    return found


class Response(NamedTuple):
    status: int
    headers: Message
    text: str


class Page:
    """The rate script serving `folder` on an ephemeral port."""

    def __init__(self, folder: Path):
        self.folder = folder
        ready = threading.Event()
        servers: list[HTTPServer] = []

        def on_ready(server: HTTPServer) -> None:
            servers.append(server)
            ready.set()

        self.thread = threading.Thread(
            target=rate,
            args=(["--set", str(folder), "--port", "0"],),
            kwargs={"on_ready": on_ready},
        )
        self.thread.start()
        assert ready.wait(10)
        self.server = servers[0]
        self.host, self.port = self.server.server_address[:2]
        self.seen: list[str] = []
        """Every response: status line, headers and body."""

    def request(
        self, method: str, path: str, body: str | None = None, headers: dict[str, str] | None = None
    ) -> Response:
        c = http.client.HTTPConnection(str(self.host), int(self.port), timeout=10)
        all_headers = {"Content-Type": "application/x-www-form-urlencoded", **(headers or {})}
        c.request(method, path, body, all_headers)
        response = c.getresponse()
        text = response.read().decode()
        self.seen.append(f"{response.status} {path}\n{response.headers}\n{text}")
        c.close()
        return Response(response.status, response.headers, text)

    def get(self, path: str) -> str:
        response = self.request("GET", path)
        assert response.status == 200, response.status
        return response.text

    def answer(self, n: int, answer: str) -> str:
        """Answer item `n`; returns where the page goes next."""
        response = self.request("POST", f"/item/{n}", urlencode({"answer": answer}))
        assert response.status == 303
        return response.headers["Location"]

    def close(self) -> None:
        self.server.shutdown()
        self.thread.join(10)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    make_set(tmp_path / "set")
    return tmp_path / "set"


@pytest.fixture
def page(folder: Path) -> Iterator[Page]:
    p = Page(folder)
    yield p
    p.close()


def saved(folder: Path) -> Ratings:
    ratings = load_ratings(folder)
    assert ratings is not None
    return ratings


def item_title(html: str) -> str:
    found = re.search(r"<h1>(.*?)</h1>", html)
    assert found
    return found[1]


def test_it_listens_on_loopback_only(page: Page):
    assert page.host == "127.0.0.1" and page.port != 0


def test_an_item_shows_the_request_and_the_video_but_never_its_source(page: Page):
    ratings = load_ratings(page.folder)
    assert ratings is not None
    order = rating_order(load_set(page.folder), ratings.seed)

    start = page.request("GET", "/")
    assert start.status == 303 and start.headers["Location"] == "/item/1"
    shown = []
    for n in range(1, len(order) + 1):
        html = page.get(f"/item/{n}")
        shown.append(item_title(html))
        request_id, video_id = order[n - 1]
        number = int(video_id[3:])
        assert f"Cook {number}" in html
        assert f"How to flip pancake number {number}." in html
        assert f"https://i.ytimg.com/vi/{video_id}/" in html
        assert f"{number}:{number + 5:02d}" in html  # 61n+5 seconds as m:ss
        if request_id == "r1":
            assert "fluffy pancakes" in html
        else:
            assert "No Request" in html
        page.answer(n, "watch-new")
    page.get("/done")

    # Shuffled: not the order the set stores them in.
    assert shown != [f"Pancake recipe {n}" for n in range(1, 11)]
    everything = "\n".join(page.seen)
    for word in SOURCE_WORDS:
        assert word.casefold() not in everything.casefold(), word


def test_every_answer_is_saved_at_once_and_can_be_corrected(page: Page):
    order = rating_order(load_set(page.folder), saved(page.folder).seed)

    assert page.answer(1, "skip-knew") == "/item/2"
    first = saved(page.folder).by_item[order[0]]
    assert (first.would_watch, first.knew) == (False, True)

    html = page.get("/item/1")
    assert re.search(r'value="skip-knew"[^>]*aria-pressed="true"', html)
    page.answer(1, "watch-new")

    corrected = saved(page.folder).by_item[order[0]]
    assert (corrected.would_watch, corrected.knew) == (True, False)
    assert len(saved(page.folder).by_item) == 1


def test_reopening_continues_where_the_rater_stopped_in_the_same_order(folder: Path):
    first = Page(folder)
    titles = [item_title(first.get(f"/item/{n}")) for n in range(1, 11)]
    for n in (1, 2, 3):
        first.answer(n, "skip-new")
    first.close()

    again = Page(folder)
    try:
        start = again.request("GET", "/")
        assert start.headers["Location"] == "/item/4"
        assert [item_title(again.get(f"/item/{n}")) for n in range(1, 11)] == titles
        # After the last unrated one, it goes back to those skipped past.
        assert again.answer(10, "watch-knew") == "/item/4"
    finally:
        again.close()


def test_when_all_are_rated_it_says_so(page: Page):
    locations = [page.answer(n, "watch-knew") for n in range(1, 11)]
    assert locations[-1] == "/done"
    assert "All 10 rated" in page.get("/done")
    assert page.request("GET", "/").headers["Location"] == "/done"


def test_it_is_usable_by_keyboard_and_on_a_phone(page: Page):
    html = page.get("/item/1")

    assert 'name="viewport" content="width=device-width' in html
    assert "@media" in html  # a narrow layout
    for key in "1234":
        assert f'data-key="{key}"' in html  # number keys answer
    assert "keydown" in html and "ArrowLeft" in html and "ArrowRight" in html
    assert "e.repeat" in html  # a held key doesn't answer the next item too
    assert "autofocus" not in html  # nor does a stray Enter or Space


def test_the_page_cannot_be_framed(page: Page):
    response = page.request("GET", "/item/1")

    assert response.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]


def test_markup_in_youtube_text_and_the_request_is_shown_as_text(tmp_path: Path):
    markup = '<script>alert(1)</script><img src=x onerror="alert(2)">'
    v = video("vid00000001", f"Title {markup}", f"Channel {markup}").model_copy(
        update={"description": f"Description {markup}"}
    )
    found = RatingSet(
        datetime(2026, 1, 1, tzinfo=UTC),
        "fake-embedder",
        [
            SetRequest(
                "r1",
                f"Request {markup}",
                np.ones(4, np.float32),
                [Candidate(v, {YOUTUBE_SEARCH: 0}, np.ones(4, np.float32))],
                baseline=["vid00000001"],
            )
        ],
    )
    folder = tmp_path / "set"
    folder.mkdir()
    write_set(folder, found)
    page = Page(folder)
    try:
        html = page.get("/item/1")
    finally:
        page.close()

    assert "<script>alert" not in html and "<img src=x" not in html
    escaped = "&lt;script&gt;alert(1)&lt;/script&gt;&lt;img src=x onerror=&quot;alert(2)&quot;&gt;"
    for label in ("Title", "Channel", "Description", "Request"):
        assert f"{label} {escaped}" in html, label


def test_bad_requests_are_refused(page: Page):
    assert page.request("GET", "/item/0").status == 404
    assert page.request("GET", "/item/11").status == 404
    assert page.request("POST", "/item/1", urlencode({"answer": "maybe"})).status == 400
    assert page.request("GET", "/", headers={"Host": "evil.example"}).status == 403
    cross_site = {"Origin": "https://evil.example"}
    body = urlencode({"answer": "watch-new"})
    assert page.request("POST", "/item/1", body, cross_site).status == 403
    assert page.request("POST", "/item/1", None, {"Content-Length": "-1"}).status == 400
    assert saved(page.folder).by_item == {}


def test_ratings_that_cannot_be_read_are_never_overwritten(folder: Path):
    (folder / "ratings.json").write_text("not json", encoding="utf-8")

    with pytest.raises(SystemExit, match="ratings.json"):
        rate(["--set", str(folder), "--port", "0"])
    assert (folder / "ratings.json").read_text(encoding="utf-8") == "not json"


def replace_set(folder: Path) -> None:
    """What `collect --overwrite` does to a set folder: the Ratings move to a backup, and
    a new set, with its own frozen Store and the same Request ids, takes the old one's place."""
    (folder / "ratings.json").unlink(missing_ok=True)
    write_set(folder, replace(load_set(folder), store_file="store-0new0set.db"))


def test_a_page_left_running_across_a_new_set_saves_nothing_beside_it(page: Page):
    page.answer(1, "watch-new")
    replace_set(page.folder)

    response = page.request("POST", "/item/2", urlencode({"answer": "watch-new"}))

    assert response.status == 409
    assert "restart" in response.text
    assert not (page.folder / "ratings.json").exists()


def test_ratings_of_another_set_are_refused_and_left_as_they_are(folder: Path):
    page = Page(folder)
    page.answer(1, "watch-new")
    page.close()
    before = (folder / "ratings.json").read_bytes()
    write_set(folder, replace(load_set(folder), store_file="store-0new0set.db"))

    with pytest.raises(ValueError, match="another set"):
        load_ratings(folder)
    with pytest.raises(SystemExit, match="another set"):
        rate(["--set", str(folder), "--port", "0"])
    assert (folder / "ratings.json").read_bytes() == before


def test_ratings_that_name_no_set_are_refused(folder: Path):
    unnamed = '{"format": 1, "seed": 7, "ratings": []}'
    (folder / "ratings.json").write_text(unnamed, encoding="utf-8")

    with pytest.raises(SystemExit, match="name no set"):
        rate(["--set", str(folder), "--port", "0"])
    assert (folder / "ratings.json").read_text(encoding="utf-8") == unnamed
