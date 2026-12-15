# Read the Watch history from YouTube's internal browse API, not yt-dlp's feed parser

yt-dlp's `:ythis` parser stopped returning channels (YouTube moved history to lockup view models) and silently drops Shorts, and it never exposes the day headers. So the Watch history is read by calling YouTube's internal `browse` endpoint (`FEhistory`) through yt-dlp's cookie-signed `_call_api`, as Up next already does, and parsing the response ourselves. This gives channels, Shorts and a Watch day for every entry, free and without a Data API key. We own the parser and accept that it breaks when YouTube changes the layout. When that happens the tools serve stored data with a notice instead of falling back to yt-dlp.

## Considered Options

- **Fill channels from the Data API** (`videos.list`, 1 unit per 50 IDs): robust and cheap, but gives no Watch days and doesn't restore the dropped Shorts.
- **Wait for a yt-dlp fix**: no control over when, and still no Watch days.

## Consequences

- Liked videos, the home feed and Up next stay on yt-dlp.
- The headers are requested in English (`hl=en`) so the Watch day can be parsed.
- YouTube files the history by the IANA client `timeZone` and ignores `utcOffsetMinutes`, so the local offset is sent as `Etc/GMT∓H`. Half-hour offsets have no such name and fall back to UTC days.
