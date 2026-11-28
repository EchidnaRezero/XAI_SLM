# Interrupt (20261128): Danbooru Tagger vs VLM/TE Vocabulary & Embedding Alignment

Created: 2026-11-28  
Status: Active Interrupt (archive or promote to `plan/active/` when resolved)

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
- [ ] Implement generic comparison utility (`pipelines/compare_tagger.py`) and local unit tests.
- [ ] Run Colab L4 single-session smoke test alongside `PLAN-003` Stage 1.
- [ ] Review findings and either archive this interrupt or promote to `plan/active/`.

## Resolution
- Pending.
