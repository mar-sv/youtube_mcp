"""Taste profile: top channels and Themes computed from the Taste signals."""

from collections.abc import Mapping, Sequence
from datetime import date

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from youtube_mcp.session import is_music_play
from youtube_mcp.shorts import is_short
from youtube_mcp.store import Liked, Watched, barely_watched
from youtube_mcp.themes import Signal, Theme, themes

TOP_CHANNELS = 10
WATCH_HALF_LIFE = 250
"""A Watch history entry this many entries below the newest counts half as much.

Recency is by position, not by Watch day: entries may have no Watch day, and position is
the only recency the store knows for them.
"""
LIKE_WEIGHT = 3.0
"""A Liked video counts this many times a plain watch at the same recency."""
LIKED_HALF_LIFE = 50
"""A Liked video this many likes below the most recent one counts half as much."""


class ChannelTaste(BaseModel):
    channel: str
    watched: int = Field(description="Videos from this channel in the Watch history.")
    liked: int = Field(description="Liked videos from this channel.")
    last_seen: date | None = Field(
        description="The latest Watch day of this channel's Watch history entries; "
        "null if none is known (or the channel only appears in Liked videos)."
    )


class TasteProfile(BaseModel):
    channels: list[ChannelTaste] = Field(description="Top channels, best first.")
    themes: list[Theme] = Field(
        description="Up to 12 Themes (groups of videos about the same subject, across "
        "channels), best first. Unnamed: name each from its samples and keywords."
    )
    notice: str | None = Field(
        None,
        description=(
            "Set when the Taste signals (Watch history and Liked videos) could not be refreshed "
            "(data may be stale), or when Themes are still being built or unavailable."
        ),
    )


def taste_profile(
    watched: Sequence[Watched],
    liked: Sequence[Liked],
    vectors: Mapping[str, NDArray[np.float32]] | None,
) -> TasteProfile:
    """Rank channels and Themes from the Watch history (newest first) and Liked videos
    (most recently liked first). `vectors` holds each signal's vector, or is None while
    they are incomplete: Themes are then left empty."""
    signals = taste_signals(watched, liked)

    channels: dict[str, ChannelTaste] = {}
    channel_scores: dict[str, float] = {}
    for signal in signals:
        video = signal.video
        ch = channels.setdefault(
            video.channel, ChannelTaste(channel=video.channel, watched=0, liked=0, last_seen=None)
        )
        channel_scores[video.channel] = channel_scores.get(video.channel, 0.0) + signal.weight
        if isinstance(video, Watched):
            ch.watched += 1
            day = video.watched_on
            if day is not None and (ch.last_seen is None or day > ch.last_seen):
                ch.last_seen = day
        else:
            ch.liked += 1

    top_channels = sorted(channels, key=lambda c: (-channel_scores[c], c))[:TOP_CHANNELS]
    return TasteProfile(
        channels=[channels[c] for c in top_channels],
        themes=themes(signals, vectors) if vectors is not None else [],
        notice=None,
    )


def taste_signals(watched: Sequence[Watched], liked: Sequence[Liked]) -> list[Signal]:
    """The weighted Taste signals of a Watch history (newest first) and Liked videos (most
    recently liked first); Shorts, Music plays and Barely watched entries are not signals."""
    signals: list[Signal] = []
    for rank, w in enumerate(watched):
        recency = _decay(rank, WATCH_HALF_LIFE)
        signals.append(Signal(w, recency, recency))
    for rank, v in enumerate(liked):
        recency = _decay(rank, LIKED_HALF_LIFE)
        signals.append(Signal(v, LIKE_WEIGHT * recency, recency))
    return [s for s in signals if _counts(s.video)]


def _decay(rank: int, half_life: int) -> float:
    return 0.5 ** (rank / half_life)


def _counts(video: Watched | Liked) -> bool:
    """Whether a stored video is a Taste signal for the profile: not a Short, Music play or
    Barely watched entry (a Liked video counts even if its watch was barely started).

    Watch history entries carry the session's Short flag (it knows Shorts layouts that
    have no /shorts/ link); Liked videos are stored without one, so the Short rule decides.
    """
    short = (
        video.short if isinstance(video, Watched) else is_short(video.url, video.duration_seconds)
    )
    return not short and not is_music_play(video.channel, video.url) and not barely_watched(video)
