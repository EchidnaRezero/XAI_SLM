# XAI_SLM Roadmap

Detailed problem context and module specs live in [`docs/direction.md`](../docs/direction.md) and [`docs/architecture.md`](../docs/architecture.md).

## Phase 1 — Frozen TE · Projector Diagnostics (Core: Completed | Consumer: Active — [`PLAN-003`](active/PLAN-003_dataset_caption_pipeline.md))
- **Core** *(Completed)*: Model adapter interface + DiT Frozen TE adapter (`Qwen3.5-9B + text_embedder`) + Module 1 (`trajectory`) + Module 2 (`causal_patch`) + Layer×Token & Token×Token heatmaps.
- **Consumer** *(Active — `PLAN-003`)*: Prompt & caption pre-validation workflow (`--no-viz` sample/batch XAI audit + `--viz` outlier deep inspection).

## Phase 2 — VLM Vision-Text Grounding & Hallucination Audit (Core: Completed | Consumer: Active — [`PLAN-003`](active/PLAN-003_dataset_caption_pipeline.md))
- **Core** *(Completed)*: Caption VLM adapter + Module 3 (`vision_grounding`: Image Spatial Heatmap + Visual Knockout).
- **Consumer** *(Active — `PLAN-003`)*: Automated QA & hallucination filtering for VLM-generated training captions.

## Phase 3 — VLM Fine-Tuning Circuit Diagnostics (Core: Planned)
- **Core** *(Planned)*: Module 4 (`steering_diff`: Concept Steering + pre/post fine-tuning layer diff).
- **Consumer** *(Planned)*: Pre/post LoRA fine-tuning evaluation & hallucination delta tracking.
