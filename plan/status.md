# Project Status

Last updated: 2026-11-28

## Active Work
- **[`PLAN-003`](active/PLAN-003_dataset_caption_pipeline.md)**: 별도 Consumer 트랙 — `pipelines/` 구현·개선 및 Colab L4 Stage 1 사전 검증 완료 (`MOSS-Image-Base` TE + `text_embedder.proj`, `ToriiGate-0.5`, `pixai-tagger-v1.0`, `Anima` LLMAdapter, Qwen-Scope SAE / Activation Patching / Surgical Layer Steering). 다음 오픈 항목: `QwenVLMAdapter` 비정방 `image_grid_thw` + `vision_grounding` mask-ratio 버그 수정, model-agnostic SAE 모듈 설계/구현, 이후 Stage 2~4 데이터셋 선별·캡션 생성·감사 실행.

## Active Interrupts
- None.

## Recent Completions
- `2026-11-28`: Archived interrupt [`20261128_danbooru_tagger_vocab_alignment`](archive/20261128_danbooru_tagger_vocab_alignment.md) (`pipelines/compare_tagger.py` + unit tests + Colab L4 smoke test, ~`0.845` post-projector cosine alignment; retained as reference for `PLAN-003` Stage 3–4).
- `2026-11-28`: Completed `PLAN-003` Stage 1 pre-validation on Colab L4 (`MOSS-Image-Base` TE + `text_embedder.proj`, `ToriiGate-0.5`, `pixai-tagger-v1.0`, `Anima` LLMAdapter, Qwen-Scope SAE / Activation Patching / Surgical Layer Steering) and Danbooru tagger vs. VLM alignment smoke test (~`0.845` post-projector cosine alignment); fixed `Qwen3_5Model` adapter (`2776ba1`).
- `2026-11-28`: Added image preprocessing options to both `pipelines/validate_captions.py` and `pipelines/caption_vllm.py` (`--max-image-size` optional longest-side proportional downscaling, e.g. `1280`, never upscales; `--alpha-bg {white,black,gray}`, default `white`, compositing transparent `RGBA`/`LA`/`P` images onto a solid background before `RGB` conversion); local unit tests 12/12 passed (`test_phase1_mock.py`, `test_phase2_mock.py`, `test_phase3_pipelines.py` 5/5).
- `2026-11-28`: Refined `pipelines/validate_captions.py` (TE-only/VLM-only 분리 실행 `--model-path`/`--vlm-path` 선택적 지정 및 `te_adapter=None` 허용, Pass 1 `TrajectoryResult`/`VisionGroundingResult`의 Pass 2 재사용으로 중복 추론 제거, `--max-phrases` 기본값 4 추가) & `src/xai_slm/modules/vision_grounding.py` (`run_vision_grounding` / `run_vision_grounding_batch`에 `max_phrases` 노출); 로컬 단위 테스트 11/11 passed (`test_phase1_mock.py`, `test_phase2_mock.py`, `test_phase3_pipelines.py` 4/4).
- `2026-11-27`: Completed `PLAN-002` — Phase 2 Core (`adapters/base.py` `MaskRegion`/`VisionAttnResult`, `adapters/vlm_qwen.py`, Module 3 `modules/vision_grounding.py`, `viz/heatmaps.py` spatial overlay, `viz/report.py` Grounded/Hallucinated report) & local 2-stage tests (`test_phase2_mock.py` 16 passed, `test_phase2_torch_hooks.py` 16 passed).
- `2026-11-27`: Completed `PLAN-001` — Phase 1 Core (`adapters/base.py`, `moss_qwen35.py`, `modules/trajectory.py`, `causal_patch.py`, `viz/heatmaps.py`, `viz/report.py`) & local 2-stage tests (`test_phase1_mock.py` 9 passed, `test_phase1_torch_hooks.py` 9 passed).
- `2026-11-27`: Initialized `XAI_SLM` docs (`direction.md`, `architecture.md`, `workspace_guide.md`, `project_management.md`), 4-bucket `plan/`, `scripts/tracker/`, and 3-Scribe skills.
