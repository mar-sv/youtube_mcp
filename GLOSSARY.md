# youtube_mcp

Personal YouTube taste data, exposed to an LLM so it can suggest what to watch next.

## Language

**Watch history**:
The regular YouTube videos the user has watched. Excludes Music plays.
_Avoid_: History, activity

**Watch day**:
The calendar day YouTube files a Watch history entry under. A video rewatched on a later day moves to that day.
_Avoid_: Watch time, timestamp

**Watch progress**:
How far into a video the latest watch stopped, as YouTube's red progress bar shows it (0-100%). A resume point, not time spent watching; YouTube shows at least 10% for a started video. Shorts have none.
_Avoid_: Watch time, completion

**Barely watched**:
A Watch history entry whose Watch progress is 10% or less. Hidden from recent Watch history unless asked for; still Seen, still searchable.

**Music play**:
A play on YouTube Music. Not part of the Watch history.

**Liked video**:
A video the user gave a thumbs-up.
_Avoid_: Favorite, rating

**Taste signal**:
Evidence of what the user likes: the Watch history and the Liked videos. Search history is not a Taste signal.
_Avoid_: Preferences, profile

**Theme**:
A group of Taste signals about the same subject, regardless of channel (e.g. ultra running watched across dozens of channels). Excludes Shorts, Music plays and Barely watched entries.
_Avoid_: Topic, category, cluster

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

**Candidate**:
A video being considered for suggestion, before ranking.
_Avoid_: Result, option

**Suggestion**:
A Candidate the server actually offered the user.
_Avoid_: Recommendation, pick

**Resting video**:
A video offered as a Suggestion on 3 different days without being watched or getting Feedback: hidden for 30 days from the last offer, then counted afresh. Several offers on one local day count as one. Not a dislike: its channel and similar videos are unaffected.
_Avoid_: Ignored, blocked

**Find**:
A Suggestion the user would watch and didn't already know about. What suggestions aim for; a familiar channel or subject can still give one.
_Avoid_: Hit, discovery

**Rating**:
The user's own verdict on a Candidate for a given Request, made without knowing how the Candidate was found: whether they would watch it, and whether they already knew about it. Used to measure suggestions.
_Avoid_: Label, score

**Judge verdict**:
An LLM's estimate of the user's Rating. Never counts as a Rating.
_Avoid_: LLM rating

**Request**:
What the user asks suggestions for, in their own words (e.g. "nice running videos"). Suggestions can also be asked for without one.
_Avoid_: Query, prompt

**Search**:
A short YouTube query Claude makes from a Request (at most 3 per call). Searches replace the Request's words for searching YouTube and for judging which Candidates fit; the Request itself stays the user's words.
_Avoid_: Query (for the Request itself)

**Familiarity**:
How close the user wants Suggestions to be to what they watched: usual (closest first), adjacent (related, but neither near-duplicates nor unrelated) or new (unlike what they watched first). Measured by similarity to the videos they watched most of or liked.
_Avoid_: Novelty, diversity

**Feedback**:
What the user says they think of a Suggestion, a channel or a subject in everyday use, good or bad. Not watching a Suggestion is not Feedback, and Feedback is not a Rating.
_Avoid_: Dislike, reaction
