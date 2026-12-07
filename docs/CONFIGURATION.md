# Configuration

EchoStar has no configuration file and reads no environment variables at run time (the only two, `ECHOSTAR_LC0` and
`ECHOSTAR_MAIA_WEIGHTS`, switch on optional tests; see [TESTING.md](TESTING.md)). Everything is a command-line option. Run
`python echo.py <command> --help` for the authoritative list.

## Dials

`--dial` picks a preset for how much strength Echo trades for style. `--band` and `--temp` override it.

| Dial | Safety band (`band`) | Style temperature (`temp`) | Behavior |
|---|---|---|---|
| `faithful` | 120 cp | 0.6 | plays most like you, accepts small inaccuracies |
| `balanced` (default) | 50 cp | 0.3 | your style with fewer slips |
| `sharp` | 20 cp | 0.0 | near-perfect play, style as the tiebreaker |

Temperature 0 always takes the most "you" safe move; higher values sample among safe moves. How the band is applied is in
[ARCHITECTURE.md](ARCHITECTURE.md#choosing-a-move) and [ADR 0001](decisions/0001-style-ranks-engine-bounds.md). The presets live in `DIALS` in `echo.py`.

## Python commands

| Command | Option | Default | Meaning |
|---|---|---|---|
| `learn PGN` | `--player NAME` (required) | | your name as in the PGN headers (case-insensitive) |
| | `--out` | `style.npz` | output profile |
| | `--epochs`, `--lr` | 12, 0.02 | training length and step size |
| | `--patience N` | 3 | stop after N epochs without a better held-out score; 0 runs all epochs |
| | `--book-plies N` | 16 | opening-book depth in half-moves |
| | `--speed LIST` | all | `bullet,blitz,rapid,classical` |
| | `--min-opp-rating N` | none | only games against opponents rated at least N |
| | `--resume FILE` | none | continue training an existing profile |
| | `--pretrain-opponents EPOCHS` | 0 (off) | warm up on opponents' moves first; only sensible when opponents played well |
| | `--maia-mix W`, `--maia-weights`, `--lc0`, `--maia-cache` | off | optional Maia teacher; see [MAIA.md](MAIA.md) |
| `fetch USER` | `--site` | `lichess` | `lichess` or `chesscom` |
| | `--max` | 500 | newest games first |
| | `--speed`, `--rated` | none | filters (`--rated` is Lichess only) |
| | `--out` | `games.pgn` | output file |
| `profile STYLE` | `--export FILE` | none | also write a markdown summary |
| `export STYLE` | `--out` | `style.echo` | convert a profile for the Rust engine |
| `play` | `--style`, `--dial`, `--color` | none, `balanced`, `white` | `--color` is your color |
| | `--depth` / `--movetime SECONDS` | 14 / none | search effort; `--movetime` wins |
| | `--band CP`, `--temp X`, `--seed N` | dial, dial, random | custom dial; reproducible games |
| | `--stockfish PATH`, `--threads`, `--hash MB` | `PATH` lookup | engine location and resources |
| | `--show`, `--chat`, `--plain` | off | coach view; commentary; ASCII board |
| | `--save-dir`, `--no-save` | `games` | where finished games go |
| `ui` | `--style`, `--dial`, `--depth` | none, `balanced`, 12 | without `--style` you play a plain engine |
| | `--port`, `--no-browser` | 8765, opens a page | the server listens on `127.0.0.1` only |
| | `--fischer-style FILE` | `profiles/fischer.npz` | model for the hidden extra opponent ([UI.md](UI.md#hidden-extra)) |
| | `--movetime`, `--seed`, `--stockfish`, `--threads`, `--hash`, `--save-dir`, `--no-save` | as `play` | |
| `maia-compare` | see `--help` | | optional; needs `lc0` and Maia weights ([MAIA.md](MAIA.md)) |

## Rust engine (`echo-rs`)

`echo-rs play` takes `--style`, `--dial`, `--color`, `--depth` or `--movetime`, `--band`, `--seed`, `--stockfish`, `--threads`,
`--hash`, `--show`, `--plain`, `--save-dir` and `--no-save`. `echo-rs profile FILE` prints a profile. Unknown options are errors.
Run `echo-rs help` for the exact list.

`echo-rs uci` speaks UCI and exposes these options:

| UCI option | Type | Default | Meaning |
|---|---|---|---|
| `StylePath` | string | empty | path to the `.echo` profile |
| `StockfishPath` | string | empty | Stockfish binary; empty means search `PATH` |
| `Dial` | combo | `balanced` | `faithful`, `balanced` or `sharp` |
| `Band` | spin, -1 to 500 | -1 | custom band in centipawns; -1 uses the dial |
| `Depth` | spin, 1 to 40 | 14 | fixed search depth, used when `go` gives no clock; `go depth N` overrides it |
| `Threads` | spin | 1 | Stockfish threads |
| `Hash` | spin | 16 | Stockfish hash in MB |

## Files and where they go

| File | Created by | Notes |
|---|---|---|
| `style.npz` | `learn` | Python profile; git-ignored |
| `style.echo` | `export` | Rust profile, format in [FORMAT.md](FORMAT.md); `/style.echo` at the repo root is git-ignored |
| `games.pgn` | `fetch` | `/games.pgn` at the repo root is git-ignored |
| `games/*.pgn` | `play`, `ui`, `echo-rs play` | games you played; feed back with `learn --resume`; git-ignored |
| `profiles/fischer.npz` | you | optional model for the hidden opponent; git-ignored via `*.npz` |
| `data/openings.tsv` | repository | opening names, CC0 ([`data/README.md`](../data/README.md)) |
| `ruff.toml` | repository | Python lint settings |
| `rust/Cargo.toml` | repository | the release profile uses `opt-level = 3` and LTO |

## Safe setup

- Everything works offline except `fetch`, which uses the public Lichess and Chess.com APIs and needs no token. If you later
  run a Lichess bot ([ROADMAP.md](../ROADMAP.md) M5), keep its API token out of the repository and out of shell history.
- Profiles contain your move statistics, so treat `style.npz` and `style.echo` as personal data before sharing them.
- Do not use Echo to choose moves in your own live games on Lichess or Chess.com.
