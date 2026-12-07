# 0001. The style model ranks; the engine bounds

Status: accepted (the current design; described in [ARCHITECTURE.md](../ARCHITECTURE.md)).

## Context
A bot that imitates a player's habits can also imitate their mistakes. Echo should feel like the player but must never
play a move that a strong engine considers a blunder.

## Decision
Style and strength are separate dials. Stockfish proposes the top moves with evaluations. Only moves inside a centipawn
safety band of the best move are candidates, and the style model chooses among them. A blunder gate then re-searches the
pick deeper and falls back to the next candidate, and finally to the engine's best move, if it does not hold up. The band
tightens in decided positions, and a forced mate is always taken.

## Alternatives considered
- **Style model picks any legal move.** Maximum imitation, but inherits every blunder the player made.
- **Blend style and engine scores into one number.** Harder to reason about; a high style score could outweigh a large
  evaluation loss. The band makes the worst case a stated number of centipawns per move.

## Consequences
- Nothing the style model learns can weaken the safety guarantee. Optional components such as the Maia teacher inherit this.
- Imitation is limited to near-equal moves, so style shows less in sharp positions. The `faithful`, `balanced` and `sharp`
  dials trade this off ([CONFIGURATION.md](../CONFIGURATION.md#dials)).
- Stockfish is required at play time.
