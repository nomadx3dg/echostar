# AGENTS.md

Instructions for AI coding agents working in this repository. The behavior rules and the definition of done are in
[AGENT_CONTRIBUTION_GUIDE.md](AGENT_CONTRIBUTION_GUIDE.md); read it too. Humans: see [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md).

## What this is

EchoStar ("Echo") learns how one player moves from their PGN games, then plays in that style while Stockfish keeps it
inside a centipawn safety band. Training is Python; a Rust port only *runs* a trained model. A local web UI and a terminal
mode let you play it. Status: working prototype, proven on synthetic data only (see [ROADMAP.md](ROADMAP.md)).

## Layout

| Path | Role |
|---|---|
| `echo.py` | CLI and the core: features, `StyleNet`, `StyleBrain`, `Echo` chooser, `learn`, `fetch`, `play`, `export` |
| `personality.py` | Seven behavior dimensions measured against a random legal move |
| `commentary.py`, `review.py`, `openings.py` | Chat-style commentary, practice-mode move signs, opening names. All pure logic, no engine |
| `ui_server.py`, `ui/` | Local web UI: stdlib HTTP server plus a static page (no build step) |
| `sealed.py` | Stdlib-only obfuscation used for the hidden extra opponent (an easter egg, not access control) |
| `maia_teacher.py` | OPTIONAL training-time Maia helper; never needed to play |
| `rust/` | Rust port: model, features, Stockfish client, chooser, terminal play, UCI mode |
| `tests/` | Python tests; the chooser tests use a fake engine, so Stockfish is not required |
| `tools/` | Benchmarks, synthetic players, golden-vector generator, sealing script |
| `data/` | `openings.tsv` (CC0 opening names) and the sealed extra-opponent model |
| `docs/` | Design and usage docs; start at [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |

## Stack

Python 3.11 (CI) with `python-chess` and `numpy` only; Rust 2021 edition with `shakmaty`, `serde`, `serde_json`. No JS
tooling: `ui/` is plain HTML, CSS and JavaScript. License is GPL-3.0-only.

## Commands

```bash
pip install -r requirements.txt -r requirements-dev.txt
make test          # Python and Rust tests
make lint          # ruff on Python, clippy (-D warnings) on Rust
make golden        # regenerate Rust/Python parity vectors (see below)
make rust          # release build of echo-rs
```

Focused runs: `python -m pytest tests/test_review.py -q`, `cargo test --manifest-path rust/Cargo.toml --test parity`.
Details: [docs/TESTING.md](docs/TESTING.md), [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Boundaries to respect

- **Style never overrides safety.** The style model may only reorder moves the engine already allows (safety band, then
  blunder gate). Do not add a path that lets style pick a move outside the band. See [ADR 0001](docs/decisions/0001-style-ranks-engine-bounds.md).
- **Python and Rust must agree.** Changing a feature, the move encoding or the `.echo` layout in one language requires the
  matching change in the other, `make golden`, and a passing `rust/tests/parity.rs`. Changing scores needs a versioned
  format ([ADR 0003](docs/decisions/0003-versioned-profile-format.md), [docs/FORMAT.md](docs/FORMAT.md)).
- **`commentary.py`, `review.py`, `openings.py` stay pure** (no engine, no I/O in the logic) so they are tested without Stockfish.
- **The UI server binds to `127.0.0.1` and rejects cross-origin POSTs.** Keep both.
- **`echo.py` is large (about 1,300 lines).** Do not split it as a side effect of another change; see the limitation in
  [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#known-limitations).

## Style

- Match the neighboring file. Python is ruff-clean at line length 140 (`ruff.toml`); Rust passes `clippy -D warnings`.
- Prefer clear names over comments. Keep comments rare and short; never leave commented-out code or debug prints.
- Add a dependency only if the standard library and existing dependencies cannot do the job.

## Adding or changing things

- **A CLI option:** edit the `argparse` setup in `echo.py`, add a test, and update the table in
  [docs/CONFIGURATION.md](docs/CONFIGURATION.md) and the README if users see it.
- **A commentary line or move sign:** `commentary.py` / `review.py`, with a test in `tests/`. Behavior is described in [docs/UI.md](docs/UI.md).
- **A style feature:** see "Python and Rust must agree" above, and update [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- **Docs:** update the doc that owns the topic instead of copying text into a second place.

## Careful areas

- `data/echo-extra.bin`, `sealed.py`, `tools/seal.py`: the hidden opponent. Do not print, log or document the unlock code or
  its derivation beyond what [docs/UI.md](docs/UI.md) already says.
- `rust/tests/data/*`: generated or frozen test vectors. Regenerate with `make golden`; never hand-edit.
- `LICENSE`, `data/README.md` attributions, [docs/MAIA.md](docs/MAIA.md) licensing notes: do not alter or remove.
- Never commit `games/`, `*.npz`, `style.echo`, `profiles/`, or a Lichess token. `.gitignore` already covers them.
