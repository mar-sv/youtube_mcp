"""Taste profile: top channels and topics computed from the Taste signals."""

import re
from collections.abc import Sequence
from datetime import date

from pydantic import BaseModel, Field

from youtube_mcp.session import is_music_play
from youtube_mcp.shorts import is_short
from youtube_mcp.store import Liked, Watched

TOP_CHANNELS = 10
TOP_TOPICS = 15
TOPIC_MIN_VIDEOS = 2
"""A title word is a topic only if it recurs in at least this many videos."""
WATCH_HALF_LIFE = 250
"""A Watch history entry this many entries below the newest counts half as much.

Recency is by position, not by Watch day: entries may have no Watch day, and position is
the only recency the store knows for them.
"""
LIKE_WEIGHT = 3.0
"""A Liked video counts this many times a plain watch at the same recency."""
LIKED_HALF_LIFE = 50
"""A Liked video this many likes below the most recent one counts half as much."""

_WORD = re.compile(r"[^\W\d_]{3,}")
"""A topic candidate: a run of three or more letters."""
_FILLER = frozenset(
    """
    the and for with you your are was were this that these those from have has had not but
    all any can how why what when where who which will just more most than then into out
    about over after before our its his her their them they she him one two new
    get got make made best top full part video videos official episode live ever
    explained feat
    """.split()
)
"""Common English words and YouTube title filler, never topics."""


class ChannelTaste(BaseModel):
    channel: str
    watched: int = Field(description="Videos from this channel in the Watch history.")
    liked: int = Field(description="Liked videos from this channel.")
    last_seen: date | None = Field(
        description="The latest Watch day of this channel's Watch history entries; "
        "null if none is known (or the channel only appears in Liked videos)."
    )


class TopicTaste(BaseModel):
    topic: str = Field(description="A word recurring in video titles, lowercased.")
    videos: int = Field(description="Watched or Liked videos with this word in the title.")


class TasteProfile(BaseModel):
    channels: list[ChannelTaste] = Field(description="Top channels, best first.")
    topics: list[TopicTaste] = Field(description="Top topics, best first.")
    notice: str | None = Field(
        None,
        description=(
            "Set when the Taste signals (Watch history and Liked videos) could not be refreshed; "
            "data may be stale."
        ),
    )


def taste_profile(watched: Sequence[Watched], liked: Sequence[Liked]) -> TasteProfile:
    """Rank channels and topics from the Watch history (newest first) and Liked videos
    (most recently liked first)."""
    signals: list[tuple[Watched | Liked, float]] = []
    signals += ((w, _decay(rank, WATCH_HALF_LIFE)) for rank, w in enumerate(watched))
    signals += ((v, LIKE_WEIGHT * _decay(rank, LIKED_HALF_LIFE)) for rank, v in enumerate(liked))
    signals = [(video, weight) for video, weight in signals if _counts(video)]

    channels: dict[str, ChannelTaste] = {}
    channel_scores: dict[str, float] = {}
    topic_videos: dict[str, set[str]] = {}
    topic_scores: dict[str, float] = {}
    for video, weight in signals:
        ch = channels.setdefault(
            video.channel, ChannelTaste(channel=video.channel, watched=0, liked=0, last_seen=None)
        )
        channel_scores[video.channel] = channel_scores.get(video.channel, 0.0) + weight
        if isinstance(video, Watched):
            ch.watched += 1
            day = video.watched_on
            if day is not None and (ch.last_seen is None or day > ch.last_seen):
                ch.last_seen = day
        else:
            ch.liked += 1
        for word in _words(video.title) - _words(video.channel) - _FILLER:
            topic_videos.setdefault(word, set()).add(video.id)
            topic_scores[word] = topic_scores.get(word, 0.0) + weight

    top_channels = sorted(channels, key=lambda c: (-channel_scores[c], c))[:TOP_CHANNELS]
    recurring = [t for t, ids in topic_videos.items() if len(ids) >= TOPIC_MIN_VIDEOS]
    top_topics = sorted(recurring, key=lambda t: (-topic_scores[t], t))[:TOP_TOPICS]
    return TasteProfile(
        channels=[channels[c] for c in top_channels],
        topics=[TopicTaste(topic=t, videos=len(topic_videos[t])) for t in top_topics],
        notice=None,
    )


def _words(text: str) -> set[str]:
    return {w.casefold() for w in _WORD.findall(text)}


def _decay(rank: int, half_life: int) -> float:
    return 0.5 ** (rank / half_life)


def _counts(video: Watched | Liked) -> bool:
    """Whether a stored video is a Taste signal for the profile: not a Short or Music play.

    Watch history entries carry the session's Short flag (it knows Shorts layouts that
    have no /shorts/ link); Liked videos are stored without one, so the Short rule decides.
    """
    short = (
        video.short if isinstance(video, Watched) else is_short(video.url, video.duration_seconds)
    )
    return not short and not is_music_play(video.channel, video.url)
