# rag agent guide

## Sources of truth

### Design documents

Project design documents reside in `docs/design/`:
Read L1-PROJECT.md and L2-DESIGN.md for project intent and architecture. Consult L3-COMPONENTS.md and L4-IMPLEMENTATION.md when relevant to the work.

## Commands

- Install: `uv sync --locked`
- Check: `./check.sh`
- Test: `uv run --locked pytest`

Run `./check.sh` as the authoritative quality gate. It includes Ruff linting, formatting, mypy and pytest.

Consult actual project tooling before running commands.

## Local samples

When adding or changing a spec, update the ignored `samples/` collection if the
change affects its files or the workflows they illustrate. Keep at least one
small file per supported format and preserve local additions.

## Delivery authority

- Tracker: Beads. See `docs/agents/issue-tracker.md`.
- Do not commit, push, open pull requests, or synchronize an external tracker unless the user explicitly authorizes those actions. Authorization already given for the current task remains valid.

### Domain context and documentation

Use the terminology and domain invariants in `GLOSSARY.md` when they apply if they're required.

## Project invariants

- _Record only non-obvious constraints that should apply to most changes._

## Code Review Rules

- Flag regressions in existing behaviour and data contracts.
- Flag unnecessary duplication and architectural complexity.
- Leave deterministic formatting and linting checks to CI.
