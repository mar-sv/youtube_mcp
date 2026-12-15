# Read personal YouTube data via cookies from a dedicated Firefox profile

The YouTube Data API has not exposed watch history since 2016, so the History source (Watch history, Liked videos, home feed, Up next) is the user's logged-in youtube.com session, read through yt-dlp and YouTube's internal endpoints using cookies from a Firefox profile. A YouTube Data API key is used only for public search and video details. We accept that this is unofficial, can break when YouTube changes, and sits in a grey area of YouTube's terms, because it is the only option that needs no manual export, no Google Cloud billing, and no recurring sign-in.

## Considered Options

- **Google Takeout**: official, but needs a manual export (scheduled at most every 2 months), so the data is stale.
- **Google Data Portability API**: official and automatable for EU users, but needs Cloud billing and, without app verification, a re-consent roughly every 7 days.
- **yt-dlp with Chrome cookies**: Chrome's App-Bound Encryption on Windows blocks cookie extraction unless cookies are exported by hand.
- **Chrome extension bridge**: works in the user's normal Chrome, but means building and maintaining an extension. Worth revisiting if Firefox cookies stop working.
- **TV/device OAuth**: yt-dlp removed it as broken, and it doesn't reach youtube.com history.

## Consequences

- When the Firefox session expires, the fix is for the user to open Firefox and visit YouTube.
- Firefox must keep cookies across restarts.
