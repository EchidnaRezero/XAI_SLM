# Project Status

Last updated: 2026-11-27

## Active Work
- **[`PLAN-003`](active/PLAN-003_dataset_caption_pipeline.md)**: 별도 Consumer 트랙 — `pipelines/` 코드 구현(`validate_captions.py`, `caption_vllm.py`) 및 로컬 테스트(`test_phase3_pipelines.py` 18 passed) 완료; Stage 1~4 실전 실행(Colab GPU + 데이터셋) 대기 중.

## Active Interrupts
- (None)

## Recent Completions
- `2026-11-27`: Completed `PLAN-002` — Phase 2 Core (`adapters/base.py` `MaskRegion`/`VisionAttnResult`, `adapters/vlm_qwen.py`, Module 3 `modules/vision_grounding.py`, `viz/heatmaps.py` spatial overlay, `viz/report.py` Grounded/Hallucinated report) & local 2-stage tests (`test_phase2_mock.py` 16 passed, `test_phase2_torch_hooks.py` 16 passed).
- `2026-11-27`: Completed `PLAN-001` — Phase 1 Core (`adapters/base.py`, `moss_qwen35.py`, `modules/trajectory.py`, `causal_patch.py`, `viz/heatmaps.py`, `viz/report.py`) & local 2-stage tests (`test_phase1_mock.py` 9 passed, `test_phase1_torch_hooks.py` 9 passed).
- `2026-11-27`: Initialized `XAI_SLM` docs (`direction.md`, `architecture.md`, `workspace_guide.md`, `project_management.md`), 4-bucket `plan/`, `scripts/tracker/`, and 3-Scribe skills.
