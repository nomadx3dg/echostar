# 0002. Train in Python, run in Rust, prove they agree

Status: accepted (Rust port added after the Python prototype; see [ROADMAP.md](../../ROADMAP.md) M1).

## Context
Python with numpy is convenient for training and experiments. The roadmap goal ([ROADMAP.md](../../ROADMAP.md)) is a
phone-sized footprint and an engine that chess GUIs and bots can run over UCI.

## Decision
Training, fetching, profiling and the web UI stay in Python. The Rust crate in `rust/` only loads a trained model
(exported to the `.echo` format, see [FORMAT.md](../FORMAT.md)) and plays. To keep two implementations from drifting,
`tools/make_golden.py` writes a small random model plus expected features, move indices, logits and SAN from Python, and
`rust/tests/parity.rs` checks Rust reproduces them.

## Alternatives considered
- **Python only.** Simpler, but heavy to ship as an engine.
- **Port training to Rust too.** Doubles the surface that must stay in sync and slows experimentation, with no current need.

## Consequences
- Any change to features, move encoding or scoring must be made in both languages and the vectors regenerated (`make golden`).
- The Rust side has no training code, so improving the model always starts in Python.
- The parity test covers scoring only. The Rust chooser and UCI parsing have their own unit tests.
