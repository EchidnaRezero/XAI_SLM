# XAI_SLM — System Architecture

## 1. 전체 구조 개요

`XAI_SLM`은 **보편적 진단 코어(`src/xai_slm/`)**와 **실전 캡션·데이터셋 워크플로(`pipelines/` 또는 외부 프로젝트)**를 명확히 분리한다.  
코어 라이브러리는 특정 데이터셋이나 캡션 규칙에 의존하지 않고 순수 XAI/MI 진단 결과(히트맵 · 인과 수치)만 반환하며, 실제 캡션 생성·필터링·학습 파이프라인은 코어를 모듈로 import해 호출하는 구조다.

```text
  [Consumer Layer — 실전 워크플로 (pipelines/ 또는 외부 데이터셋·학습 스크립트)]
    • 프롬프트 사전 검증 / VLM 캡션 샘플 QA·환각 감사 / 파인튜닝 전후 평가
                                    │  import xai_slm
                                    ▼
  ┌──────────────────────────────────────────────────────────────────────────┐
  │                 [Core Library — src/xai_slm/ (보편적 진단)]               │
  │                                                                          │
  │  Text / Image ──▶  Model Adapter Interface (DiT TE+Proj / VLM / SLM)     │
  │                                    │                                     │
  │       ┌───────────────┬────────────┴────────────┬───────────────┐        │
  │       ▼               ▼                         ▼               ▼        │
  │   Module 1        Module 2                  Module 3        Module 4     │
  │  Layer-wise      Token Flow &              VLM Vision-Text Steering &    │
  │  Concept         Causal Patching           Grounding /     Fine-tune     │
  │  Trajectory      (Attention+Patch)         Hallucination   Circuit Diff  │
  │       └───────────────┴────────────┬────────────┴───────────────┘        │
  │                                    ▼                                     │
  │             Unified Report & Visual Exporter (3종 히트맵 + JSON/MD)       │
  └──────────────────────────────────────────────────────────────────────────┘
```

---

## 2. 모델 어댑터 레이어 (Model Adapter)

모델별 내부 구현 차이(프로젝터 유무, 비전 타워 유무 등)를 격리하기 위한 공통 인터페이스다.

- `tokenize_with_spans(text)` — 입력 텍스트와 토큰 인덱스 매핑 반환 (구문 단위 집계 및 서브워드 분해 진단).
- `forward_with_hooks(text, image=None, hook_cfg=...)` — 전 레이어(`L0..L_last`)의 hidden state, 어텐션 가중치, 출력 로짓 수집 및 활성화 패칭(Activation Patching) 주입.
- `project_to_dit(hidden_states)` — *(DiT TE 전용)* DiT 입구 텍스트 프로젝터 통과 후 표현 및 통과 게인 측정.
- `generate_with_vision_attn(image, prompt)` — *(VLM 전용)* 생성 토큰별 비전 패치 어텐션 추출.

---

## 3. 4대 핵심 XAI / MI 모듈

### Module 1. 레이어별 의미 진화 추적 (`trajectory`)
- **기법**: **Logit Lens** + **Layer-wise Concept Probing** + **Projector Pass-Through Gain**
- **동작**:
  - 레이어 `L0 → L_last` 각 층에서 타깃 구문의 hidden state를 추출해, 의도한 개념과 충돌하는 사전지식(Prior) 사이의 유사도 변화 및 층별 해석 단어를 추적한다.
  - DiT TE인 경우 텍스트 프로젝터 통과 시 구문별 게인(`‖P(x)‖ / ‖x‖`)과 유효 노름을 측정해 입구에서 감쇠되는 토큰과 증폭되어 통과하는 어휘를 구분한다.
- **출력**: 레이어별 개념 유사도 곡선, 층별 해석 단어 스트립, **Layer × Token 드리프트 히트맵**.

### Module 2. 토큰 간 원인 추적 & 인과 수술 (`causal_patch`)
- **기법**: **Token-to-Token Attention** + **Activation Patching (Causal Tracing)** + **Gradient × Input 귀속**
- **동작**:
  - Module 1에서 의미가 변질되는 분기 레이어를 찾은 뒤, 타깃 토큰이 앞단의 어떤 문맥 토큰을 참조했는지 어텐션 행렬로 추적한다.
  - `(레이어, 토큰)` 단위의 활성화를 대조 문장의 활성화로 **바꿔치기(Activation Patching)**하여 실제 출력이 복구되는지 인과 검증한다.
  - 필요 시 출력 변화량에서 입력 토큰으로 역전파하는 `Gradient × Input` 귀속을 병행해, 어텐션만 높고 기여가 없는 싱크(Sink) 토큰을 분리한다.
- **출력**: **Token × Token 어텐션 히트맵**, **Layer × Token 인과 패칭 히트맵**, Patching Before / After 비교.

### Module 3. VLM 시각-언어 그라운딩 & 환각 판별 (`vision_grounding`)
- **기법**: **Vision → Text Attention Overlay** + **Visual Knockout (영역 마스킹 인과 검증)**
- **동작**:
  - VLM이 캡션을 생성할 때 각 핵심 구문이 이미지의 어느 영역을 참조했는지 어텐션으로 추출한다.
  - 해당 이미지 영역을 마스킹한 뒤 재추론하는 **Visual Knockout**을 수행해, 마스킹 시 사라지는 묘사(Grounded)와 마스킹해도 그대로 출력되는 환각(Hallucinated)을 분리한다.
- **출력**: **이미지 공간 히트맵** (단어별 2D 시선 오버레이), 구문별 Grounded / Hallucinated 태깅.

### Module 4. 특징 방향 조향 & 파인튜닝 회로 비교 (`steering_diff`)
- **기법**: **Concept Vector Steering** + **파인튜닝 전/후 레이어 표현 비교**
- **동작**:
  - 대조 프롬프트 쌍에서 특정 속성 방향을 추출해 TE 중간층 또는 출력에 강도별로 개입(Steering)했을 때 해당 속성만 독립적으로 제어되는지 검증한다.
  - VLM 파인튜닝 이후에는 학습 전·후 체크포인트에 동일 입력을 통과시켜 레이어별 표현 이동과 Module 3의 그라운딩/환각 변화를 비교한다.
- **출력**: Steering 강도별 출력 변화 스트립, 파인튜닝 전/후 레이어별 표현 변화 및 환각률 비교.

---

## 4. 3종 핵심 히트맵과 인과 검증 매핑

| 히트맵 종류 | 담당 모듈 | 축 구성 | 함께 붙는 인과 검증 |
|---|---|---|---|
| **Layer × Token 히트맵** | Module 1 · 2 | 세로: 레이어(`L0..L_last`) × 가로: 문장 토큰 | Activation Patching 복구율 |
| **Token × Token 히트맵** | Module 2 | 행: 타깃 토큰 × 열: 참조 문맥 토큰 | 문맥 제거 / 교체 시 출력 변화 |
| **Image Spatial 히트맵** | Module 3 | 이미지 2D 픽셀/패치 공간 (구문별) | Visual Knockout (영역 마스킹 시 단어 소멸 여부) |

---

## 5. 디렉토리 구조

```text
XAI_SLM/
├── AGENTS.md                     # 에이전트 규칙 · 제약 · 역할/모델 배정
├── .agents/skills/               # project-tracker 및 3-Scribe 자동화 스킬
├── docs/
│   ├── direction.md              # 배경 · 문제 정의 · 로드맵
│   ├── architecture.md           # Core/Consumer 분리 및 4대 모듈 설계
│   ├── workspace_guide.md        # 상황/역할별 문서 라우팅 가이드
│   └── project_management.md     # 4-Bucket plan/ · tracker · 3-Scribe 관리 구조
├── src/xai_slm/                  # [Core] 보편적 SLM/VLM XAI·MI 라이브러리
│   ├── adapters/                 # 모델별 어댑터 (DiT TE+Proj / VLM)
│   ├── modules/
│   │   ├── trajectory.py         # Module 1: Logit Lens + Concept Trajectory + Proj Gain
│   │   ├── causal_patch.py       # Module 2: Token Attn + Activation Patching + Grad×Input
│   │   ├── vision_grounding.py   # Module 3: Vision→Text Heatmap + Visual Knockout
│   │   └── steering_diff.py      # Module 4: Concept Steering + Fine-tune Diff
│   └── viz/                      # 3종 히트맵 렌더링 및 리포트 생성
├── pipelines/                    # [Consumer] 코어를 호출하는 실전 캡션 검증·QA 워크플로
├── cases/                        # 실험 케이스 정의
├── tests/                        # 단위 · 회귀 테스트
├── scripts/tracker/              # 자동 번호 · 인덱스 · 링크 정합성 CLI
├── plan/                         # 4-Bucket 진행 관리 (status, roadmap, active, interrupts, archive)
├── experiments/
│   ├── probes/                   # 공용 XAI·MI 프로빙 실행 기록 (runs/, runs_index.jsonl, HISTORY.md)
│   └── case_studies/             # 로컬 전용 실전 케이스 (runs/ gitignored)
├── issues/                       # 예기치 않은 문제/버그 RAW 조사 기록 (NNN_<slug>.md)
├── showcase/                     # 시각화 요약 (HTML · 포트폴리오)
└── local/                        # 로컬 전용 환경변수/키 (.env.example만 Git 추적)
```
