# XAI_SLM Case Studies (Local-Only Policy)

This directory stores domain- or dataset-specific diagnostic runs (e.g., LoRA caption validation studies).

- `runs/`, `runs_index.jsonl`, and `HISTORY.md` are **gitignored** by default.
- Only curated, privacy-safe studies explicitly promoted to `showcase/` are tracked in Git.
- Always create new runs via:
  ```bash
  python -m scripts.tracker.cli exp new case_studies <slug> --type <type> --models <models> --summary "..."
  ```
