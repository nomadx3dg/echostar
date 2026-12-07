# Security

## Reporting a vulnerability

Please do not open a public issue with exploit details. Use GitHub's private vulnerability reporting for this repository
(Security tab, "Report a vulnerability") if it is available. If it is not, open an issue that says you have a security
report, without technical details, and the maintainer can arrange a private channel.

## Scope and known properties

- `python echo.py ui` serves a local page on `127.0.0.1` only and rejects POST requests from other origins. Reports of ways
  around either are in scope.
- Echo runs the Stockfish binary you point it at. It does not download or execute anything else.
- `fetch` calls the public Lichess and Chess.com APIs without credentials.
- `sealed.py` and `data/echo-extra.bin` are obfuscation for an easter egg, not access control (see [docs/UI.md](docs/UI.md#safety-notes)).
  Guessing the short code offline is a known limitation, not a vulnerability.
- Never commit API tokens (for example a Lichess bot token) or trained profiles of other people.
