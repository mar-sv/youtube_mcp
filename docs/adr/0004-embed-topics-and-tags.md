# Embed each video's topics and tags with its title, and merge fragmented groups

Themes from title and channel alone (ADR 0003) found 9 of 20 hand-labelled subjects (mean F1 0.36 on 650 labelled videos, `scripts/eval_themes.py`): terse titles ("KING OF MOAB") give the model nothing to place them by. So the background job now fetches each Taste signal's details from the Data API once (`snippet,contentDetails,topicDetails`, 1 unit per 50 videos) and embeds `title — channel. topics. first 10 tags`. With HDBSCAN `min_samples=2` and groups merged when their centroids reach cosine 0.75, the same labels score mean F1 0.69 (precision 0.83, recall 0.66) and 19 of 20 subjects are found (#24).

These figures predate a fix to the eval script (#28): it matched each subject to its best group on its own, so one group about two subjects was credited to both. It now matches subjects and groups one to one, which can only lower them. They have not been measured again.

## Considered Options

- **Same text, different clustering** (PCA to 5-50 dimensions, `leaf` selection, `min_samples`, attach threshold): tops out at F1 ~0.50.
- **Descriptions** as well, first 200 characters: worse than topics and tags alone (sponsor text, links, boilerplate).
- **Topics as Themes directly**: rejected in ADR 0003 as too coarse ("Sport"); as extra text beside the title they sharpen the vectors instead.
- **Title, topics and tags without the channel**: worse in every configuration tried.
- **UMAP, or a different model**: not tried; next if this plateaus.

## Consequences

- Themes still need no key: without one, or once the quota runs out, videos are embedded from title and channel and redone when their details arrive. Each vector stores the text it was embedded from, so any change of text re-embeds only that video. Vectors from before this change have no recorded text (a video may have been retitled since), so each is embedded once more; the old vector serves until then. Details a tool fetches for a Taste signal (e.g. `get_video`) start the background job too, so the job needn't wait for the next refresh; a tool call that fetches nothing new starts none.
- First start with a key fetches details for the whole Watch history (~120 units for 6,000 videos, a few minutes with embedding). Videos the Data API doesn't return (deleted, private) are remembered and not asked again.
- `min_samples=2` alone splits a subject into several groups (93 instead of ~40); merging brings it to ~76, of which the top 12 are served. At 0.7 and below unrelated subjects merged.
- The longer text lowers a short query's similarity in `search_history`, so its cutoff moved from 0.5 to 0.47, which matches about as many "ultra running" videos as before with fewer matches for a subject never watched.
- `get_video` now also returns `topics`.
- The labels used for tuning (`~/.youtube_mcp/theme_labels.tsv`) hold the Watch history and stay out of the repo; they were drafted by Claude from titles alone, and the scores move with their granularity.
