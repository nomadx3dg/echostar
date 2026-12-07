# Architecture

## Design goal
Strength and style are separate dials. A strong engine keeps play correct; a style model steers *which* of the
near-equal moves gets played. Nothing in the style model can make Echo play a move the engine considers a blunder.

## Components

| Piece | Python (`echo.py`) | Rust (`rust/src/`) |
|---|---|---|
| Style features (21) | `features()` | `features.rs` |
| Board encoding, move index, book key | `encode()`, `move_index()`, `book_key()` | `features.rs` |
| Style net + scoring | `StyleNet`, `StyleBrain` | `model.rs` |
| Truth engine client | python-chess `SimpleEngine` | `engine.rs` (hand-written UCI client) |
| Chooser | `Echo.choose()` | `chooser.rs` |
| Terminal board | `render()` | `render.rs` |
| Game saving | `save_game()` | `pgn.rs` |
| UCI engine mode | n/a | `uci.rs` |
| Training | `learn()` | n/a (training stays in Python) |
| Behavior dimensions | `personality.py` | `model.rs` (reads them from the profile) |
| Optional Maia teacher | `maia_teacher.py` | n/a (training-time only; the `.echo` file is unchanged) |
| Web UI server and page | `ui_server.py`, `ui/` | n/a |
| Commentary, move signs, opening names | `commentary.py`, `review.py`, `openings.py` | n/a |

## The style model
- **Input:** 768 units (12 piece types x 64 squares), always from the mover's point of view (black positions are mirrored).
- **Hidden layer:** ReLU, 128 units by default.
- **Output:** one logit per move unit (4168: from-to squares, plus separate units for knight, bishop and rook
  promotions, see [FORMAT.md](FORMAT.md)), plus a linear term over the 21 hand-made features.
- **Training:** softmax over the legal moves, cross-entropy on the move the player actually chose, plain SGD, the best epoch
  by held-out loss is kept.
- **Opening book:** counts of the moves the player chose in the first 16 plies; added to the score as `1.5 * ln(1 + count)`.

## Optional Maia teacher
Off by default. With `learn --maia-mix W` the training target becomes `(1 - W) * the move played + W * Maia's
distribution`; `play` never uses it unless a blend brain is built explicitly in code. It can only reorder moves the
safety band and blunder gate already allow, so it cannot weaken the guarantees above. Measurements, and the finding that
it did not help on synthetic players, are in [MAIA.md](MAIA.md).

## Choosing a move
1. Stockfish analyses with MultiPV 8 (fixed depth, or a time budget) and returns the top moves with scores.
2. Safety band: keep moves within `band` centipawns of the best. The band shrinks to 30 cp when the position is clearly
   decided (more than 500 cp) and to 0 when there is a forced mate.
3. Rank the safe moves by style score. With temperature 0 the top one wins; otherwise sample without replacement,
   weighted by softmax(score / temperature).
4. Blunder gate: re-search the position after the pick, deeper (or with a time slice). If it scores worse than
   `best - band - 40` cp, try the next move. After 3 failed checks, play the engine's best move.

## Web UI and commentary
`python echo.py ui` builds the bots and a `GameApp`, then `ui_server.serve` runs a standard-library HTTP server on
`127.0.0.1`. The page in `ui/` is static and talks to a small JSON API ([UI.md](UI.md#api-for-tests-and-tinkering)).

```mermaid
flowchart LR
    E[echo.py<br/>CLI, Echo, brains] --> U[ui_server.py<br/>GameApp + HTTP]
    E --> C[commentary.py]
    E --> O[openings.py]
    E --> S[sealed.py]
    U --> C
    U --> R[review.py]
    C --> R
    U --- P[ui/ page]
```

`review.py`, `commentary.py` and `openings.py` are pure logic, so they are tested without an engine. The server takes one
shallow engine search per move to label it; those labels are only as good as that search (see [UI.md](UI.md#practice-mode)).

## Python and Rust must agree
The Rust engine only runs the model, so both implementations must produce identical features and scores.
`tools/make_golden.py` writes a small random model plus the expected values for 968 moves; `rust/tests/parity.rs`
checks them. Change a feature in one place and the parity test fails until the other matches and the vectors are regenerated
(`make golden`).

## Decisions
[0001](decisions/0001-style-ranks-engine-bounds.md) style ranks and the engine bounds,
[0002](decisions/0002-train-in-python-run-in-rust.md) train in Python and run in Rust,
[0003](decisions/0003-versioned-profile-format.md) versioned profile format.

## Known limitations
- Everything is validated on synthetic players only; no real player's games have been measured beyond the Fischer
  experiment ([FISCHER.md](FISCHER.md)) and roadmap milestone M2 is open.
- Features describe the move, not the position (no game phase, material or king safety), so personality cannot depend on
  the situation. Two features are approximations ([AUDIT.md](AUDIT.md), findings 3 to 5).
- `echo.py` holds the features, net, chooser, trainer, fetcher and CLI in one file of about 1,300 lines. Splitting it is a
  staged job (move pure pieces such as features and the net first, keep the parity tests green); it has not been started.
- The Rust UCI mode searches synchronously and does not honor `stop` yet ([ROADMAP.md](../ROADMAP.md) M3).
- Stockfish is required at play time.

## Files
- `style.npz`: Python training output (numpy arrays plus JSON metadata).
- `style.echo`: portable format for Rust, see [FORMAT.md](FORMAT.md).
- `games/*.pgn`: games played against Echo, readable by `learn --resume`.
