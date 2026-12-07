# Contributing to EchoStar

Thanks for helping. This is a small project; keep changes focused. AI agents should also read
[AGENTS.md](../AGENTS.md) and [AGENT_CONTRIBUTION_GUIDE.md](../AGENT_CONTRIBUTION_GUIDE.md).

## Setup

```bash
git clone https://github.com/nomadx3dg/echostar.git && cd echostar
pip install -r requirements.txt -r requirements-dev.txt
make test      # Python and Rust (needs a Rust toolchain)
make lint      # ruff and clippy
```

Prerequisites, workflows and the Python/Rust parity rule are in [docs/DEVELOPMENT.md](../docs/DEVELOPMENT.md).

## Making a change

- Start from an issue or open one for anything large, so the approach can be agreed first.
- Follow the surrounding code. Python must pass `ruff check .`; Rust must pass `cargo clippy ... -D warnings`.
- Add or update tests for behavior changes ([docs/TESTING.md](../docs/TESTING.md)). Tests must not require Stockfish.
- If you change a feature, the move encoding or scoring, change Python and Rust together and run `make golden`.
- Update the docs that describe what you changed. Do not claim results you did not measure; all current evidence is synthetic.
- Keep secrets, `games/`, profiles and build output out of commits.

## Pull requests

Describe what and why, link the issue, and tick the checklist in the template. Say which checks you ran and which you could not.

## Reporting bugs and security issues

Use the issue forms for bugs and feature requests. For security problems see [SECURITY.md](../SECURITY.md).
