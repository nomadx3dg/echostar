# Agent Contribution Guide

How AI coding agents should behave in this repository. Project facts, layout and commands are in [AGENTS.md](AGENTS.md).
This file is about conduct and what "done" means.

## Before you change anything

1. Read [AGENTS.md](AGENTS.md) and the doc that owns your topic ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
   [docs/FORMAT.md](docs/FORMAT.md), [docs/UI.md](docs/UI.md), [docs/PERSONALITY.md](docs/PERSONALITY.md)).
2. Read the code you are about to touch, its callers and its tests. Do not infer a file's purpose from its name.
3. Check `git status` and `git diff`. Other people's uncommitted work stays untouched.
4. Search for an existing helper before writing one. `echo.py` already holds most shared logic.

## While you work

- Keep the change focused on the request. No drive-by reformatting, renames or refactors.
- Follow existing patterns. Introduce a new abstraction only if it removes real duplication or coupling.
- Do not add dependencies lightly: the Python side runs on `python-chess` and `numpy`, and the UI server is standard library only.
- Preserve public behavior: CLI options, the `.echo` and `.npz` formats, the web API listed in [docs/UI.md](docs/UI.md), and
  saved PGN output. If you must change one, say so and update every doc that mentions it.
- Python and Rust are a pair. A scoring change in one language is not finished until the other matches and
  `make golden` plus the parity test pass.
- Do not weaken the safety band, the blunder gate, the loopback-only binding or the cross-origin check to make a test or a
  feature easier.
- Do not fabricate. No invented benchmark numbers, accuracy figures, versions, compatibility claims or screenshots. This
  project is validated only on synthetic data; keep any new claim consistent with [Honest limits](README.md#honest-limits).
- Never write secrets, tokens or personal data to files, logs or docs. Do not publish the hidden opponent's unlock code.
- Do not commit, push, tag, publish or open pull requests unless the person asked you to.

## Definition of done

Run what applies and report the result exactly. A check you did not run is "not run", never "passed".

| Change touches | Run |
|---|---|
| Any Python | `ruff check .` and `python -m pytest -q` |
| Anything in `rust/` | `cargo clippy --locked --all-targets --manifest-path rust/Cargo.toml -- -D warnings` and `cargo test --locked --manifest-path rust/Cargo.toml` |
| Features, move encoding, scoring, `.echo` layout | both of the above, after `make golden` |
| `ui/` or `ui_server.py` | `python -m pytest tests/test_ui_server.py -q`, and load the page in a browser if one is available |
| Docs | open every link and image path you added or changed; confirm each command you document by running it |

Also:

- Add or update a test for any behavior change. Chooser, commentary and review logic are testable without Stockfish; keep it that way.
- Update the README, [docs/CONFIGURATION.md](docs/CONFIGURATION.md) or the owning doc when behavior changes.
- Read your own diff before reporting. Remove debug output, unused imports and commented-out code.

## Reporting

State what changed, which checks ran and their real results, what you could not verify and why, and anything left
unfinished. If the pinned Rust toolchain (see [.github/workflows/ci.yml](.github/workflows/ci.yml)) is not available to you,
say which toolchain you used; newer toolchains can raise clippy lints that CI's pinned job does not.
