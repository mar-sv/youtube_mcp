# Rank suggestions in the server, and measure them against YouTube's own order

Until now the server supplied Taste signals and unranked videos, and the client LLM picked. That puts the choice where it can't be measured or repeated, and an LLM reading a taste profile knows less than the vectors of thousands of watched videos (ADR 0003, 0004). So the server ranks Candidates itself, with similarity to videos the user watched most of, and the client LLM only narrows the last 10 down and handles nuances. The goal is a Find, not a click. `suggest_videos` stays off behind a setting until it gives at least 5 more Finds than YouTube's own order over 30 picks each, on Candidates the user rated without knowing where they came from.

## Considered Options

- **Let the client LLM keep picking**: no code, but it can't be tuned, and its picks vary between clients.
- **Train a model on the Watch history**: about 40% of watches stop early for unknown reasons and there are almost no likes, so there is no trustworthy negative signal to train on.
- **Use watches after launch as the score**: not watching a Suggestion says nothing about its quality, so it only gives a report, never a verdict.
- **An LLM as the only judge**: used only to compare later versions, and only while it agrees with the user's Ratings clearly better than always guessing the most common answer.

## Consequences

- One rating session of about 120 videos is weak evidence: enough to stop a bad ranking, not to prove a good one.
- Ratings, requests and the rated videos hold personal data, so they stay in `~/.youtube_mcp/`, outside the repo.
- Feedback changes suggestions only. The taste profile and the Watch history remain a record of what was watched.

## Addendum (#41): Claude translates the Request into inputs the ranking can act on

Requests such as "something unlike what I usually watch" or "recent popular videos about X" failed: ranking always preferred closeness to earlier viewing, ignored age and popularity, and searched YouTube for the whole sentence. Claude now passes, beside the Request in the user's words (still what is logged), up to 3 Searches, a Familiarity (usual, adjacent, new), a maximum age and a popular flag; the tool description says how to translate. Searches replace the sentence for searching and for fit, and each is represented among the first 5 Suggestions. Fit still comes first in every mode; with adjacent and new, the place in the search results also counts, so the oddest Candidate doesn't win. These inputs travel as one object, the `suggest.Request`, so scripts can store and replay a call. Every new number is in `SuggestSettings`.

- **Considered: parse the sentence in the server**: no reliable parser for free text, while Claude already understands it.
- **Considered: one search for the whole sentence (as before)**: matches the words "unlike what I usually watch", not a subject.
- **Considered: relax the maximum age to fill 10**: the user asked for recent videos; fewer is the honest answer.

Resting also changed: several offers of a video on one local day count as one, so asking again the same evening doesn't rest a video the user hasn't had time to watch.
