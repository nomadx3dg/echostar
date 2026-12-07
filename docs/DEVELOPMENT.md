# Development

## Prerequisites

| Tool | Needed for | Version |
|---|---|---|
| Python | everything except the Rust engine | 3.11 (what CI uses); 3.12 also ran the full test suite |
| Stockfish | playing (`play`, `ui`, `echo-rs`), `tools/synth_games.py` and the engine benchmarks | any recent UCI build; Stockfish 16 was used to verify these docs |
| Rust | the `rust/` crate only | 1.97.0 gates CI; 1.100 also builds and passes the tests; 1.75 does not compile (`Option::is_none_or`) |

Training, profiling, the test suite and ruff need no Stockfish. Install Stockfish with `apt install stockfish`,
`brew install stockfish` or `pkg install stockfish` (Termux), or pass `--stockfish /path/to/stockfish`. On Debian and Ubuntu
the binary lands in `/usr/games`, which may not be on `PATH` (see [TROUBLESHOOTING.md](TROUBLESHOOTING.md)).

Install Rust with [rustup](https://rustup.rs/) and pin the toolchain CI gates on: `rustup toolchain install 1.97.0`.

## Set up

```bash
git clone https://github.com/nomadx3dg/echostar.git
cd echostar
python -m venv .venv && source .venv/bin/activate     # optional; .venv/ is git-ignored
pip install -r requirements.txt -r requirements-dev.txt
```

`requirements.txt` is `python-chess` and `numpy`; `requirements-dev.txt` adds `pytest` and `ruff`. Nothing needs a build step,
including the web UI.

## Run it locally

```bash
python echo.py learn games.pgn --player YourName --out style.npz
python echo.py play --style style.npz --dial balanced --show
python echo.py ui --style style.npz --port 8765        # http://127.0.0.1:8765/
```

No real games yet? `python tools/synth_games.py --out synth --games 40 --seed 1` writes synthetic players with planted habits
(needs Stockfish and a couple of minutes). They are a machine's idea of a quirky player, good for checking that the
pipeline runs and not evidence about real players.

The Rust engine:

```bash
python echo.py export style.npz --out style.echo
cargo build --release --manifest-path rust/Cargo.toml
./rust/target/release/echo-rs play --style style.echo --dial balanced --movetime 1
```

## Everyday workflows

| Task | How |
|---|---|
| Run all tests | `make test` |
| Lint everything | `make lint` (ruff, then clippy with `-D warnings`) |
| Build the release engine | `make rust` |
| Change a feature, move encoding or the model layout | change Python and Rust, then `make golden`, then `make test` ([ADR 0002](decisions/0002-train-in-python-run-in-rust.md)) |
| Edit the web UI | edit `ui/` and reload the page; there is no bundler |
| Add commentary lines or move signs | `commentary.py` / `review.py` plus a test; see [UI.md](UI.md) |
| Clean build output | `make clean` removes `rust/target`, caches and `games/` (it deletes saved games) |

## Formatting and linting

- Python: `ruff check .` using [`ruff.toml`](../ruff.toml) (pyflakes, pycodestyle, bugbear and import order; line length 140). There is no
  auto-formatter configured; match the surrounding code.
- Rust: `cargo clippy --locked --all-targets --manifest-path rust/Cargo.toml -- -D warnings`. No `rustfmt.toml` is present.
- CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)) runs ruff and pytest, and clippy and `cargo test` on Rust 1.97.0 (gating) and
  the latest stable (advisory, because new releases add lints).

## Where things live

[ARCHITECTURE.md](ARCHITECTURE.md) explains the modules and data flow, [CONFIGURATION.md](CONFIGURATION.md) lists every option,
and [TESTING.md](TESTING.md) covers the test suites.
