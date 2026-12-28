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
