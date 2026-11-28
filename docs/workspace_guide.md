# XAI_SLM Workspace & Role Guide

Reference guide linked from `AGENTS.md` showing **which document or folder to read/write** by situation and role.

---

## 1. Folder & Document Layout

```text
XAI_SLM/                               # Git repository root
├── AGENTS.md                          # Agent instructions · constraints · role & model assignment
├── .gitignore                         # local/* (!.env.example), experiments/case_studies/runs/, caches, etc.
├── .agents/skills/                    # project-tracker + 3-Scribe SOP skills
├── src/xai_slm/                       # [Core] Universal SLM/VLM XAI·MI library
│   ├── adapters/                      # Model adapters (DiT Frozen TE+Proj / VLM)
│   ├── modules/                       # 4 core diagnostic modules (trajectory, causal_patch, vision_grounding, steering_diff)
│   └── viz/                           # 3 heatmaps + report renderer
├── pipelines/                         # [Consumer] Practical caption/prompt verification workflows importing xai_slm
├── cases/                             # Experiment case specs (YAML/JSON)
├── tests/                             # Unit · integration · regression tests (git-tracked)
├── scripts/
│   └── tracker/                       # Zero-dependency project tracker & sync CLI
├── plan/                              # 4-bucket milestone tracking
│   ├── status.md                      # Current progress & next steps
│   ├── roadmap.md                     # Future direction (Phase 1–3)
│   ├── active/                        # In-progress plans (PLAN-NNN_<slug>.md)
│   ├── interrupts/                    # Unplanned event-driven detours (YYYYMMDD_<slug>.md)
│   └── archive/                       # Completed milestones (completed_milestones.md)
├── docs/
│   ├── direction.md                   # Problem statement · principles · roadmap
│   ├── architecture.md                # Core/Consumer split · 4 diagnostic modules · 3 heatmaps
│   ├── workspace_guide.md             # (This file) Situational & role routing guide
│   └── project_management.md          # 4-bucket plan/ · tracker CLI · 3-Scribe automation
├── experiments/
│   ├── probes/                        # Public/generalizable XAI·MI runs (runs/, runs_index.jsonl, HISTORY.md)
│   └── case_studies/                  # Local-only domain/dataset case studies (runs/ gitignored)
├── issues/                            # Event-driven unexpected problem investigations (NNN_<slug>.md)
│   ├── _template.md
│   └── issues_index.jsonl
├── showcase/                          # Visual summaries (HTML · portfolio)
└── local/                             # Local-only env configs · API keys & personal paths (gitignored)
    └── .env.example                   # Required env var names only (git-tracked)
```

---

## 2. Core Boundaries

### ① Core (`src/xai_slm/`) vs Consumer (`pipelines/`)
- **`src/xai_slm/`**: Universal SLM/VLM XAI·MI library. Never hardcode dataset-specific rules or character/domain tags here.
- **`pipelines/`**: Practical workflows that `import xai_slm` for prompt validation, VLM caption sample QA/audit, or fine-tuning evaluation.

### ② `docs/` vs `plan/`
- **`docs/`**: Direction (`direction.md`), architecture (`architecture.md`), workspace routing (`workspace_guide.md`), management spec (`project_management.md`).
- **`plan/`**: Execution tracking only (`status.md`, `roadmap.md`, `active/`, `interrupts/`, `archive/`).

### ③ Recurring (`tests/`, `experiments/`) vs Event-Driven (`issues/`)
- **`tests/`**: Automated unit/regression checks.
- **`experiments/probes/`**: Planned, generalizable SLM/VLM diagnostic runs (`runs/YYYYMMDD_NN_<slug>/`).
- **`experiments/case_studies/`**: Local-only private/domain case studies (`runs/` gitignored; only curated privacy-safe items promoted to `showcase/`).
- **`issues/`**: Unexpected bugs or anomalies (`Problem → Observation → Root Cause → Fix & Verification`).

---

## 3. Situational Routing

| Situation / Question | Open First | Then Check |
|---|---|---|
| Rules, constraints, role/model assignment | `AGENTS.md` | `docs/workspace_guide.md` |
| Current progress & next milestone | `plan/status.md` | `plan/active/`, `plan/interrupts/`, `plan/roadmap.md` |
| Project tracking & 3-Scribe automation | `docs/project_management.md` | `.agents/skills/project-tracker/SKILL.md`, `scripts/tracker/` |
| Project direction & problem statement | `docs/direction.md` | — |
| Core/Consumer architecture & 4 modules | `docs/architecture.md` | `src/xai_slm/`, `pipelines/` |
| General XAI·MI probe runs & history | `experiments/probes/HISTORY.md` | `experiments/probes/runs_index.jsonl` |
| Local domain/dataset case studies | `experiments/case_studies/README.md` | `experiments/case_studies/HISTORY.md` |
| Unexpected bugs or anomalies | `issues/_template.md` | `issues/issues_index.jsonl` |
| Local env vars / API keys | `local/.env.example` | `local/` (never expose real values) |
