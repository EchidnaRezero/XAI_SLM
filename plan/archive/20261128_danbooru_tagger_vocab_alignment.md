# Interrupt (20261128): Danbooru Tagger vs VLM/TE Vocabulary & Embedding Alignment

Created: 2026-11-28  
Status: Archived (Resolved 2026-11-28)

---

## Goal
Compare 2D Danbooru tagger outputs (`pixai-labs/pixai-tagger-v1.0` / `Camais03/camie-tagger-v2`) and optional external domain BBox classifier labels against VLM natural-language captions inside the Frozen TE + DiT Projector (`MossQwen35Adapter`) embedding space.

## Key Metrics
1. **Tag-level subword split & projector pass-through gain**: Measure BPE fragmentation and layer-to-projector norm/gain retention for Danbooru tag tokens vs. natural-language phrases.
2. **Post-projector cosine similarity**: Compute cosine similarity after the DiT projector between Danbooru tag sets and VLM natural-language captions for the same image.
3. **Omission / hallucination cross-check**: Cross-check high-confidence tagger predictions missing from VLM captions (omission candidates) and VLM concepts unsupported by tagger/BBox labels (hallucination candidates).

## Placement Boundary
- **Generic comparison script (git-tracked)**: `pipelines/compare_tagger.py` (reusable comparison logic and CLI, no private dataset assumptions).
- **Domain-specific manifests & private Colab runners (gitignored)**: Isolated in `experiments/case_studies/runs/`.

## Action Items
- [x] Implement generic comparison utility (`pipelines/compare_tagger.py`) and local unit tests.
- [x] Run Colab L4 single-session smoke test alongside `PLAN-003` Stage 1.
- [x] Review findings and archive this interrupt.

## Resolution / Progress
- **Colab L4 Smoke Test (`2026-11-28`)**:
  - Post-projector cosine alignment between Danbooru tags and VLM natural-language captions is ~`0.845`.
  - VLM captions excel at scene/outfit prose, while tagger and optional external BBox classifiers catch character identity omissions and reflection hallucinations.
  - Retain these findings as a reference for `PLAN-003` Stage 3–4 hybrid captioning and normalization rules.
