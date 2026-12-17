# Find Themes by clustering local text embeddings, not title words or a cloud API

Title-word topics missed interests spread over many channels: 115 running videos across 96 channels never surfaced, while words like "world" and "life" did. So each Taste signal's title and channel are embedded by a small multilingual model running locally (ONNX, no torch), the vectors are stored per video and model, and Themes are found by density clustering (HDBSCAN). The server returns each Theme's counts, keywords and sample titles and leaves naming it to the client LLM. The same vectors make `search_history` hybrid: keyword matches plus semantic matches.

## Considered Options

- **Title-word topics** (what we had): cheap, but splits a subject over many words and drowns it in filler.
- **Cloud embedding API** (OpenAI, Voyage): better vectors, but sends the whole Watch history out and needs another key and billing.
- **Data API `topicDetails`**: free with the existing key, but Wikipedia categories are too coarse ("Sport").
- **Hand recent titles to the client LLM**: no new dependency, but caps at a few hundred videos and spends the client's context.

## Consequences

- First start downloads the model (~100 MB) and embeds the whole Watch history in a background thread; until done, Themes are missing (with a notice) and `search_history` is keyword-only.
- Changing the model re-embeds everything; vectors are keyed by model name.
