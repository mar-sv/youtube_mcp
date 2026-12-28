"""Short descriptions: the gist of a video's description, for video lists.

YouTube descriptions mostly carry links, sponsor reads and channel promotion after a line
or two about the video; only those lines are worth a list item's space.
"""

import re

SHORT_DESCRIPTION = 200
"""A short description has at most this many characters."""

_LINK = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_PROMO = re.compile(
    r"sponsor|promo|discount|coupon|affiliate|use (?:my )?code|\d+\s?% off|patreon|merch"
    r"|subscribe|follow (?:me|us)|instagram|twitter|tiktok|facebook|discord"
    r"|links? (?:below|in)",
    re.IGNORECASE,
)
_LINK_LABEL = re.compile(r"^[^.!?]{0,40}:$")
"""What is left of a line like "Website: https://...", once the link is gone."""
_SPACE = re.compile(r"\s+")


def short_description(description: str) -> str:
    """`description` without links, sponsor or promotion lines, on one line, cut to
    SHORT_DESCRIPTION characters at a word boundary. Empty when nothing is left."""
    kept = []
    for line in description.splitlines():
        if _PROMO.search(line):
            continue
        line = _SPACE.sub(" ", _LINK.sub("", line)).strip()
        if line and not _LINK_LABEL.match(line):
            kept.append(line)
    text = " ".join(kept)
    if len(text) <= SHORT_DESCRIPTION:
        return text
    cut = text[: SHORT_DESCRIPTION - 1].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "…"
