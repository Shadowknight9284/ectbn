# AI usage log

Record of what an AI assistant (Claude Code, model Claude Opus 5.5, by Anthropic) wrote or
changed in this project, and how each piece was verified. Kept for a JOSS AI-use disclosure.
The research design, the model, and the decisions are the author's (Pranav Tikkawar).

| Date | Phase | What the AI did | How it was verified |
|---|---|---|---|
| 2026-11-29 | 1 — Audit | Read-only audit of the repository and its git history; wrote `ECTBN_AUDIT.md` (private). No source code changed. | Every finding comes from a command run on the repo: file listings and sizes (`git ls-tree`), pattern scans of the tree and all 110 commits (`git grep`), coverage (`pytest --cov`, 101 tests passing), import checks, PyPI name lookups, and a scratch install of `pyagrum` 3.4.0. |
| 2026-11-29 | 1 — Audit | Asked the author 11 scoping questions (repo history, base branch, model wording, figure, credits, scope, bugs, email) and recorded the answers in `ECTBN_AUDIT.md` §7. | Decisions are the author's own answers, recorded verbatim in substance. |
| 2026-11-29 | 2 — Public-ready minimum | Created this repository with fresh history, copying only library code (`src/`, `tests/`, `examples/`, `pyproject.toml`, CI workflows, `sweeps/demo.yaml`) from the private research repo's `paper/simulation-study` branch. Wrote `LICENSE` (canonical BSD-3 text from choosealicense.com, name and year filled in), `CITATION.cff`, `.gitignore`, `README.md`, and `scripts/reproduce_figure.py` (re-implements the capstone's existing ablation study, same model, seed and settings, with a black-and-white plot). Changed `pyproject.toml` licence, author email and URLs only. | All 101 tests pass in a fresh `uv` environment. Figure numbers (2.516195, 0.273117, 1.833899) match the capstone's stored ablation report to all printed digits. Figure checked in grayscale. Package builds; wheel metadata shows `BSD-3-Clause` and the noreply email. Scan of the new repo found no absolute paths, personal emails, hostnames or credentials. README wording of the model and credits follows the author's answers in the Phase 1 review. |
