# PLAN-003: Dataset & Caption Production Pipeline (Consumer Workflow)

Created: 2026-11-27  
Status: Active (Separate Consumer Track — depends on PLAN-001 & PLAN-002)

---

## 1. Goal

`PLAN-001` · `PLAN-002`에서 완성한 `xai_slm` 코어 모듈을 **Consumer 레이어(`pipelines/`)**에서 불러다 써서, 실제 생성 모델(LoRA) 학습용 데이터셋의 **이미지 선별 → 대량 자연어 캡션 생성·규칙 정규화 → 소량 샘플·이상치 XAI 감사(TE/VLM 분리) 및 규칙 보정 → 최종 데이터셋 확정**까지 일관된 워크플로를 구축·실행한다.  
*(도메인별 실제 케이스 설정과 산출물은 `experiments/case_studies/` 및 `local/`에 격리한다.)*

---

## 2. Workflow Stages

### Stage 1. 사전 어휘·포맷 검증 (Colab GPU · Phase 1 Core 호출)
- `pipelines/validate_captions.py`로 후보 트리거·속성 어휘·캡션 포맷(태그 vs 자연어 vs 하이브리드)을 대상 DiT TE에 통과시켜 **합격 어휘 사전 / 금지어 리스트 / 확정 포맷**을 결정.
- 결과는 `experiments/case_studies/runs/YYYYMMDD_NN_<slug>/`에 기록.

### Stage 2. 이미지 데이터셋 선별 (로컬)
- 중복·저해상도·노이즈 컷(3D 혼입, 과도한 모션블러, 비대상 포맷 등) 필터링.
- 스타일/캐릭터/보조 데이터 간 비율 균형 및 작가·화풍 편향 상한(cap) 적용.

### Stage 3. 대량 자연어 캡션 생성 & 규칙 정규화 (Colab GPU + 로컬 후처리)
- 선별된 이미지에 VLM 캡셔너(`vLLM` 배치 스크립트 활용)로 자연어 캡션 고속 생성.
- Stage 1에서 확정한 규칙으로 후처리 정규화:
  - 고정 앵커(식별·핵심 외형) 강제 주입
  - 오역·감쇠·과장 유발 금지어 일괄 치환/제거

### Stage 4. 소량 샘플·이상치 XAI 감사 & 규칙 보정 (Colab GPU · Phase 1·2 Core 분리 호출)
- 대표 샘플 또는 의심 이상치(예: 수 건~수십 건 규모)를 대상으로 `pipelines/validate_captions.py --no-viz`를 TE-only / VLM-only로 분리 실행 (`--max-image-size 1280` · `--alpha-bg` · `--max-phrases 2~4` 활용, 토큰 분해 · 드리프트 · 프로젝터 게인 · Grounding 점수 산출).
- 점수 하위 최악 이상치만 `--viz` (3종 히트맵 + Patching/Visual Knockout)로 정밀 진단.
- 진단에서 발견된 드리프트·환각 패턴을 Stage 3 프롬프트 및 정규화 규칙에 환류해 전체 데이터셋을 일괄 보정하고, 최종 데이터셋을 LoRA 학습 파이프라인으로 전달.

---

## 3. Checklist
- [x] `pipelines/validate_captions.py` 구현 (`xai_slm` 코어 import, 샘플·배치 XAI 감사(`--no-viz`) + 이상치(`--viz`) 분기)
- [x] `pipelines/validate_captions.py` & `src/xai_slm/modules/vision_grounding.py` 개선 (`2026-11-28`):
  - TE-only / VLM-only 분리 실행 지원 (`--model-path`, `--vlm-path` 모두 선택 입력·최소 1개 필수, `te_adapter=None` 허용)
  - Pass 1 `TrajectoryResult` / `VisionGroundingResult`를 Pass 2에서 재사용해 모델 재추론 제거
  - `--max-phrases`(기본값 4) 추가 및 `run_vision_grounding` / `run_vision_grounding_batch`에 `max_phrases` 노출
  - 로컬 단위 테스트 검증 완료 (`tests/test_phase1_mock.py`, `tests/test_phase2_mock.py`, `tests/test_phase3_pipelines.py` — 11/11 passed, `test_phase3_pipelines.py` 4/4)
- [x] `pipelines/caption_vllm.py` 대량 VLM 캡션 생성 스크립트 + 규칙 정규화 후처리 스크립트 구현
- [x] `pipelines/validate_captions.py` & `pipelines/caption_vllm.py` 이미지 전처리 옵션 추가 (`2026-11-28`):
  - `--max-image-size`: 선택적 장변 기준 비례 축소 (예: `1280`, 업스케일 금지)
  - `--alpha-bg {white,black,gray}` (기본값 `white`): 투명 채널 포함 `RGBA`/`LA`/`P` 이미지를 단색 배경에 합성 후 `RGB` 변환
  - 로컬 단위 테스트 검증 완료 (`tests/test_phase1_mock.py`, `tests/test_phase2_mock.py`, `tests/test_phase3_pipelines.py` — 12/12 passed, `test_phase3_pipelines.py` 5/5)
- [x] Stage 1 사전 검증 실행 (Colab L4, `2026-11-28`):
  - `MOSS-Image-Base` TE + `text_embedder.proj`, `ToriiGate-0.5`, `pixai-tagger-v1.0`, `Anima` LLMAdapter 사전 어휘·포맷 및 임베딩 정렬 검증 완료
  - Qwen-Scope SAE / Activation Patching / Surgical Layer Steering 사전 동작 검증 완료
- [ ] 오픈 이슈 수정: `QwenVLMAdapter` 비정방(non-square) `image_grid_thw` 처리 + `vision_grounding` mask-ratio 버그 수정
- [ ] Stage 2~4 데이터셋 선별·대량 캡션 생성·XAI 감사 실행 및 최종 검수 완료 데이터셋 확정
- [ ] `python -m scripts.tracker.cli sync --check` (`0 error(s)`) 통과
