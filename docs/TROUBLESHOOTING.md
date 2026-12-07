# Troubleshooting

Each entry was reproduced; messages are quoted from the program.

| Symptom | Cause and fix |
|---|---|
| `No usable games found for player 'X'` | The name must match the PGN `[White]`/`[Black]` headers (case does not matter), and your `--speed` / `--min-opp-rating` filters must leave games. Check with `grep -m1 '^\[White' games.pgn`. |
| `Stockfish not found. Install it or pass --stockfish /path/to/stockfish` | Install Stockfish or pass its path. On Debian and Ubuntu `apt install stockfish` puts the binary in `/usr/games`, which may not be on `PATH`: use `--stockfish /usr/games/stockfish` or add that directory to `PATH`. |
| `Cannot listen on 127.0.0.1:8765: Address already in use. Try another --port.` | Another program uses the port. Pick another with `--port`. |
| `cat style.npz` prints garbage | It is a compressed binary file. Use `python echo.py profile style.npz` (add `--export profile.md` for a readable summary). |
| The terminal board looks garbled | Use `--plain` for an ASCII board. |
| Echo plays too passively or too sharply | Change `--dial`, or set `--band` (centipawns Echo may give up per move). See [CONFIGURATION.md](CONFIGURATION.md#dials). |
| `cargo` fails with `no method named is_none_or` | Rust is too old. Distro packages (Ubuntu 24.04 ships 1.75) do not compile this crate; install a current toolchain with rustup ([DEVELOPMENT.md](DEVELOPMENT.md#prerequisites)). |
| `cargo clippy -- -D warnings` fails on a newer Rust (seen on 1.100.1: `chunks_exact_to_as_chunks`) | Newer releases add lints. CI gates on 1.97.0 and only warns on latest stable. |
| `make clean` removed my saved games | It deletes `games/`. Copy games elsewhere first. |
| 4 tests skipped in `tests/test_maia_teacher.py` | Expected. They need `lc0` and Maia weights ([TESTING.md](TESTING.md#optional-and-environment-dependent-tests)). |

For learning problems such as low held-out accuracy with few games, see [Honest limits](../README.md#honest-limits).
