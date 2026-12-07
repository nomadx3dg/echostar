# 0003. Versioned profile format with explicit migration

Status: accepted (version 2 introduced with promotion-aware move units).

## Context
Version 1 mapped a move to `from * 64 + to`, so knight, bishop, rook and queen promotions shared one output unit and could
not be told apart by the model. Fixing that changes the model's shape, and users already had trained profiles.

## Decision
Profiles carry a format version. Version 2 adds separate units for knight, bishop and rook promotions. Python and Rust
loaders migrate a version 1 profile in memory and say so; each new unit starts as a copy of the unit it was split from, so
a migrated profile scores every move exactly as before. Details are in [FORMAT.md](../FORMAT.md#versions-and-migration).

## Alternatives considered
- **Silently change the format.** Would break existing profiles or change their scores without notice.
- **Require retraining.** Throws away users' training time for no scoring benefit.

## Consequences
- Both loaders must keep reading every supported version; `rust/tests/data/golden_v1.echo` guards the v1 path.
- Any future change that alters scores needs a new version and a migration, not an in-place edit.
