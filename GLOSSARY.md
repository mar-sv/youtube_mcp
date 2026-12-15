# youtube_mcp

Personal YouTube taste data, exposed to an LLM so it can suggest what to watch next.

## Language

**Watch history**:
The regular YouTube videos the user has watched. Excludes Music plays.
_Avoid_: History, activity

**Watch day**:
The calendar day YouTube files a Watch history entry under. A video rewatched on a later day moves to that day.
_Avoid_: Watch time, timestamp

**Music play**:
A play on YouTube Music. Not part of the Watch history.

**Liked video**:
A video the user gave a thumbs-up.
_Avoid_: Favorite, rating

**Taste signal**:
Evidence of what the user likes: the Watch history and the Liked videos. Search history is not a Taste signal.
_Avoid_: Preferences, profile

**History source**:
Where the Watch history and Liked videos come from: the user's logged-in YouTube session in a dedicated Firefox profile.

**Short**:
A YouTube Short. Excluded from Taste signals and suggestions by default.

**Up next**:
YouTube's own personalised list of videos to watch after a given video.
_Avoid_: Related videos, recommendations

**Seen video**:
A video in the Watch history. Excluded from suggestions by default.
_Avoid_: Watched, viewed
