# Project Status

Last updated: 2026-11-28

## Active Work
- **[`PLAN-003`](active/PLAN-003_dataset_caption_pipeline.md)**: 별도 Consumer 트랙 — `pipelines/` 코드 구현 및 개선(`validate_captions.py` TE-only/VLM-only 분리 실행 · Pass 1 결과 Pass 2 재사용 · `--max-phrases` 기본값 4, `caption_vllm.py`) 및 로컬 단위 테스트(`test_phase1_mock.py`, `test_phase2_mock.py`, `test_phase3_pipelines.py` 11/11 passed, `test_phase3_pipelines.py` 4/4 포함) 완료; Stage 1~4 실전 실행(Colab GPU + 데이터셋) 대기 중.

## Active Interrupts
- (None)

## Recent Completions
- `2026-11-28`: Refined `pipelines/validate_captions.py` (TE-only/VLM-only 분리 실행 `--model-path`/`--vlm-path` 선택적 지정 및 `te_adapter=None` 허용, Pass 1 `TrajectoryResult`/`VisionGroundingResult`의 Pass 2 재사용으로 중복 추론 제거, `--max-phrases` 기본값 4 추가) & `src/xai_slm/modules/vision_grounding.py` (`run_vision_grounding` / `run_vision_grounding_batch`에 `max_phrases` 노출); 로컬 단위 테스트 11/11 passed (`test_phase1_mock.py`, `test_phase2_mock.py`, `test_phase3_pipelines.py` 4/4).
- `2026-11-27`: Completed `PLAN-002` — Phase 2 Core (`adapters/base.py` `MaskRegion`/`VisionAttnResult`, `adapters/vlm_qwen.py`, Module 3 `modules/vision_grounding.py`, `viz/heatmaps.py` spatial overlay, `viz/report.py` Grounded/Hallucinated report) & local 2-stage tests (`test_phase2_mock.py` 16 passed, `test_phase2_torch_hooks.py` 16 passed).
- `2026-11-27`: Completed `PLAN-001` — Phase 1 Core (`adapters/base.py`, `moss_qwen35.py`, `modules/trajectory.py`, `causal_patch.py`, `viz/heatmaps.py`, `viz/report.py`) & local 2-stage tests (`test_phase1_mock.py` 9 passed, `test_phase1_torch_hooks.py` 9 passed).
- `2026-11-27`: Initialized `XAI_SLM` docs (`direction.md`, `architecture.md`, `workspace_guide.md`, `project_management.md`), 4-bucket `plan/`, `scripts/tracker/`, and 3-Scribe skills.
