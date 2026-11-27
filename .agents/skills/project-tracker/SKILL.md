---
name: project-tracker
description: Orchestrator skill for running XAI_SLM's tracker CLI (exp, issue, plan, sync, to-sqlite) and dispatching the 3 disjoint ephemeral Scribes (scribe-exp, scribe-issue, scribe-plan). Use when creating runs/issues/interrupts, running sync checks, exporting SQLite, or wrapping up a task.
---

# Project Tracker & 3-Scribe Dispatch Skill

Use `python -m scripts.tracker.cli` (or `.venv\Scripts\python.exe -m scripts.tracker.cli` on Windows).

## 1. CLI Command Reference

```powershell
# Experiments (auto-numbers YYYYMMDD_NN_<slug> + updates runs_index.jsonl & HISTORY.md)
python -m scripts.tracker.cli exp new <probes|case_studies> <slug> --type te_probe --models moss_qwen35 --gpu L4 --tags tag1,tag2 --summary "..."
python -m scripts.tracker.cli exp render <probes|case_studies>
python -m scripts.tracker.cli exp check <probes|case_studies>
python -m scripts.tracker.cli exp to-sqlite <probes|case_studies>

# Issues (auto-numbers issues/NNN_<slug>.md + rebuilds issues_index.jsonl)
python -m scripts.tracker.cli issue new <slug> --title "Title"
python -m scripts.tracker.cli issue index
python -m scripts.tracker.cli issue check

# Plans & Interrupts (4-bucket plan/ + broken links + *_KR.md sync check)
python -m scripts.tracker.cli plan new-active <slug> --title "Title"
python -m scripts.tracker.cli plan new-interrupt <slug> --title "Title"
python -m scripts.tracker.cli plan check

# Full Sync Gate (all checks + optional table regeneration)
python -m scripts.tracker.cli sync --render --check
```

## 2. 3-Scribe Dispatch Matrix (Disjoint Ownership — Parallel Safe)

Before finishing any task that creates experiments, fixes bugs, or modifies structure/docs (skip on pure Q&A), invoke only the relevant ephemeral `self` subagent(s) (`Gemini Neon`):

| Trigger Event | Subagent(s) to Invoke | Skill SOP | Exclusive Ownership |
|---|---|---|---|
| New probe / diagnostic / case-study run | `Exp-Scribe` | `.agents/skills/scribe-exp/SKILL.md` | `experiments/probes/`, `experiments/case_studies/` |
| Bug / anomaly diagnosed or fixed | `Issue-Scribe` | `.agents/skills/scribe-issue/SKILL.md` | `issues/` |
| Milestone done, interrupt opened/closed, layout or README changed | `Plan-Scribe` | `.agents/skills/scribe-plan/SKILL.md` | `plan/`, `README.md`, `README_KR.md` |

After Scribes finish, confirm `sync --check` exits with `0 error(s)`.
