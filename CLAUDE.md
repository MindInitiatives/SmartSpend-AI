# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Standing rules (all future work)

- **British spelling** in all code comments, docs and output text.
- **Never invent, estimate or round up metrics.** Every number in docs must come from a file or a command run in this session, and cite it.
- **If something fails, report it plainly** with the exact error. Do not silently work around it.
- **Never commit** `data/`, `checkpoints/`, `model-export/` binaries, `runs/`, `.env`, or any real personal financial data. Sample statements must be synthetic.
- **The agent being built is read-only:** it never moves money and never connects to a live bank or bank API.
- **Small steps.** Run tests before each commit. One commit per working step, with a clear message.
- **New agent code lives in a new `smartspend/` package;** do not restructure `src/` unless asked.
- **End every task with a REPORT section** (what changed, commands run with real output, test results, anything that failed).

## Git workflow

- Never run `git commit` or `git push` on your own — always wait for the user's explicit go-ahead. The user reviews the diff before anything is committed.
- Do not add `Co-Authored-By: Claude` (or any Claude/Anthropic attribution) to commit messages.
- Do not make the commit message too long, just a single line commit.
