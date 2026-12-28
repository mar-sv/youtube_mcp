"""Short descriptions: the gist of a video's description, for video lists.

YouTube descriptions mix a line or two about the video with links, sponsor reads and
channel promotion; only the former is worth a list item's space.
"""

import re

SHORT_DESCRIPTION = 200
"""A short description has at most this many characters."""

_LINK = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_PROMO = re.compile(
    r"\b(?:sponsor(?:ed|s|ship)?|promo codes?|discount codes?|coupons?|affiliate"
    r"|use (?:my |our |the )?code|patreon|merch|subscribe|follow (?:me|us)"
    r"|links? (?:below|in (?:the )?description)"
    r"|on (?:instagram|twitter|tiktok|facebook|discord|twitch)(?!['’]))\b"
    r"|\b\d+ ?% off\b",
    re.IGNORECASE,
)
"""Promotion: a sentence with any of these is cut. Platform names alone are kept ("How
Facebook built..."), only "on <platform>" counts; "follow me/us" counts anywhere."""
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_LINK_LABEL = re.compile(r"^[^.!?]{0,40}:$")
"""What is left of a line like "Website: https://...", once the link is gone."""
_SPACE = re.compile(r"\s+")


def short_description(description: str) -> str:
    """`description` without links or promotion sentences, on one line, cut to
    SHORT_DESCRIPTION characters at a word boundary. Empty when nothing is left."""
    kept = []
    for line in description.splitlines():
        line = _SPACE.sub(" ", _LINK.sub("", line)).strip()
        for sentence in _SENTENCE_END.split(line):
            if sentence and not _PROMO.search(sentence) and not _LINK_LABEL.match(sentence):
                kept.append(sentence)
    text = " ".join(kept)
    if len(text) <= SHORT_DESCRIPTION:
        return text
    cut = text[: SHORT_DESCRIPTION - 1].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "…"
