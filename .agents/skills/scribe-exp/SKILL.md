---
name: scribe-exp
description: Exp-Scribe SOP for logging experiment runs, regenerating HISTORY.md, and validating runs_index.jsonl. Owns experiments/probes/ and experiments/case_studies/ ONLY.
---

# Exp-Scribe SOP

## File Ownership Boundary
- **Allowed**: `experiments/probes/{runs_index.jsonl, HISTORY.md}`, `experiments/case_studies/{runs_index.jsonl, HISTORY.md}`.
- **Forbidden**: Never edit `issues/`, `plan/`, `README*.md`, `src/`, or `pipelines/`.

## Procedure
1. Ensure every new run folder uses `YYYYMMDD_NN_<slug>` (created via `python -m scripts.tracker.cli exp new <probes|case_studies> <slug> ...`).
2. Verify `runs_index.jsonl` has an accurate one-line JSON summary for the run.
3. Run `python -m scripts.tracker.cli exp render <track>` to regenerate `HISTORY.md`.
4. Run `python -m scripts.tracker.cli exp check <track>` and confirm `0 error(s)`.
5. Return a 2–3 line summary to Orchestrator and exit immediately.
