# AH-PoC — 의료 RAG 챗봇

증상·의학 질문에 근거(출처)와 함께 답하고, 진료과와 근처 병원을 추천하는 PoC입니다.
이 문서는 **팀원이 같은 방법으로 실행**할 수 있게 정리한 가이드입니다.

## 구성

```
 내 PC                                  인터넷                    Google Colab (T4 GPU)
┌──────────────────────┐   HTTPS    ┌──────────────┐   http    ┌──────────────────────────────┐
│ React (Vite)         │ ─────────► │ cloudflared  │ ────────► │ FastAPI (backend/app.py)     │
│ localhost:5173       │            │ 터널         │ 127.0.0.1 │  ├ 검색 (BGE-M3 + BM25)      │
│ frontend/            │ ◄───────── │ *.trycloudflare.com      │  ├ 답변 생성 (Gemini)        │
└──────────────────────┘            └──────────────┘   :8000   │  └ 진료과·병원 추천          │
                                                               └──────────────────────────────┘
```

- 검색 인덱스(약 6GB)가 Colab 메모리에 올라가 있어서 백엔드는 Colab에서 실행합니다.
- 프론트는 각자 PC에서 실행하고, Colab이 알려 주는 터널 주소(`VITE_API_BASE_URL`)로 요청을 보냅니다.

| 위치 | 역할 |
|---|---|
| `search.py` | A. 하이브리드 검색 (BGE-M3 dense + BM25, RRF) |
| `generate.py` | B. Gemini 답변 생성, 객관식 평가 |
| `compare.py` | dense vs hybrid 검색 비교 (Colab에서 실행) |
| `backend/` | 서버 app.py(A), 응급 판정 emergency.py, 진료과·병원 추천(D), 근거 유형 evidence.py(C) |
| `frontend/` | React 챗봇 화면 |
| `docs/emergency_criteria_v1.md` | 응급 판정 기준(등급·항목 ID·표현·안내 문구·확인용 질문) |
| `tests/` | 응급 판정 테스트 (`python -m unittest tests.test_emergency tests.test_chat_emergency`) |
| `scripts/eval_emergency_live.py` | 응급 판정을 실제 Gemini로 확인하는 Colab용 스크립트 |
| `colab_backend.ipynb` | Colab에서 백엔드를 띄우는 노트북 |

## 답변 안전장치와 진료과 추천

- **약물 알레르기 확인** (`allergy.py`): 질문에서 설파제·페니실린·아스피린(소염진통제) 알레르기를 말하면, 같은 계열 약을 치료제로 소개한 문장을 빼고 피하라는 경고를 넣습니다. 이 세 계열의 목록에 있는 약만 거르며 의료인 검수 전입니다. 끄려면 `generate.ALLERGY_CHECK = False`.
- **수치·약물명 원문 대조** (`factcheck.py`): 답변 문장마다 인용한 근거와 대조해, 근거에 없는 수치·약물명이 있는 문장은 내보내지 않습니다. 뺀 문장 수는 응답의 `omitted`로 알리고, 근거를 인용한 문장이 남지 않으면 답변을 보류합니다. 끄려면 `generate.FACT_CHECK = False`.
- **개인 검사 수치**: 정상·비정상을 확정하지 않도록 답변 프롬프트(`SYS_LAB_RULE`)와 진료과 추천 프롬프트에 규칙이 있습니다.
- **복수 진료과**: 진료과가 명확하면 1개, 여러 진료과가 가능하면 관련성 순으로 최대 3개를 `hospital.departments`에 담습니다. 기존 `hospital.department`는 그중 첫 번째입니다. 응급이면 응급의학과 하나, 판단이 어려우면 "판단 보류"입니다.
- **답변 언어**: 화면에서 고른 언어가 아니라 **질문을 쓴 언어**로 답합니다. 한자만 있는 짧은 질문처럼 애매할 때만 화면 언어를 따릅니다.
- **직전 답변 번역** (`backend/translate.py`): "한국어로 해석해줘", "Translate that into English"처럼 말하면 검색을 다시 하지 않고 직전 답변·진료과 이유·응급 안내를 그 언어로 옮깁니다(`intent: "translate"`). 근거 번호는 그대로이고, 옮기면서 수치·약물명이 달라진 문장은 뺍니다. 한국어·영어·중국어·일본어만 됩니다. 요청 문장은 규칙으로 알아내며(`multilang/translate_request.py`), "혈액검사 결과 해석해줘"처럼 다른 내용이 섞이면 일반 질문으로 처리합니다.
- **진료 준비 카드** (`backend/visit_card.py`, `POST /api/visit-card`): 버튼을 누르면 사용자가 직접 쓴 말을 증상 요약과 의료진에게 물어볼 질문으로 정리합니다. 한국어가 아니면 사용자 언어와 한국어를 함께 적습니다. 항목마다 사용자 말의 인용을 받아 실제로 한 말인지 확인하고, 말하지 않은 수치·약물명이 있으면 뺍니다. 챗봇 답변, 제안 버튼으로 보낸 질문, 위기 표현은 쓰지 않으며 응급(E1) 턴에는 버튼이 나오지 않습니다.
- **이어서 물어볼 질문** (`backend/followups.py`, `POST /api/followups`): 답변을 보여 준 뒤 따로 불러 2~3개를 버튼으로 보여 줍니다. 의학 답변마다 Gemini 호출이 1회 늘어납니다. 실패하거나 응급·상담 안내가 있으면 버튼이 나오지 않습니다.
- **도움됨/아쉬움** (`backend/feedback.py`, `POST /api/feedback`): 평가, 시각, 답변 언어, 의도, 보류 여부만 저장합니다(질문·답변 원문, 세션 ID, IP 없음). 저장 위치는 환경변수 `AHPOC_FEEDBACK_PATH` → Colab이면 Drive의 `AH-PoC/feedback.jsonl` → 저장소의 `feedback.jsonl`(git 제외) 순서입니다. 집계: `python -m backend.feedback [파일]`.
- 테스트: `pip install pytest` 후 `python -m pytest tests/test_after_answer.py tests/test_factcheck.py tests/test_multi_dept.py tests/test_translate_reply.py` (환경변수 `GEMINI_API_KEY`가 필요하지만 아무 값이나 됩니다. Gemini 호출 없음).

## 응급 판정

`/api/chat`은 질문을 받으면 의도 분류보다 먼저 응급 여부를 판정합니다. 기준과 안내 문구는 [docs/emergency_criteria_v1.md](docs/emergency_criteria_v1.md)를 따릅니다.

- **등급**: E1(별표 1 제1호), E1-정신(자살·자해 등, 위기 안내만 표시), E2(제2호에 준하는 증상), 해당 없음. 자살·자해 정보 질문은 일반 답변 뒤에 상담 번호 안내(MENTAL_INFO)를 붙입니다.
- **판정**: 키워드 사전과 Gemini 분류를 합칩니다(둘 중 하나라도 해당하면 적용). Gemini가 실패하거나 제한 시간을 넘으면 키워드 결과만 씁니다.
- **응답 필드**: 기존 필드에 `emergency`가 추가됩니다. 안내할 것이 없으면 `null`입니다.
  ```json
  {"level": "E1", "flags": ["E1"], "items": ["1-나-2"], "notices": [{"type": "E1", "text": "..."}]}
  ```
- **개인정보**: 입력 원문은 디스크·로그에 남기지 않습니다. 로그에는 등급·항목 ID·판정 경로만 남고, 후속 질문용 대화는 메모리에 30분만 보관합니다. E1-정신 턴의 원문은 대화 기록에도 남기지 않습니다(마지막 판정 시각만 보관).
- **설정(환경변수, 선택)**

| 이름 | 기본값 | 설명 |
|---|---|---|
| `EMERGENCY_GEMINI_TIMEOUT` | `3` | Gemini 분류 최대 대기(초). 넘으면 키워드 결과만 사용. 판정 모델은 `gemini-3.5-flash-lite`(호출 p95 0.76초, 2026-12-01 Colab 실측) |
| `EMERGENCY_NOTICE_IN_ANSWER` | `0` | `1`이면 안내 문구를 `answer` 본문에도 붙임. 프론트가 `emergency` 필드를 직접 표시하므로 기본은 끔 (켜면 안내가 두 번 나옴) |

- **테스트**: 저장소 루트에서 `python -m unittest tests.test_emergency tests.test_chat_emergency tests.test_hardening tests.test_model_tools tests.test_compare_run tests.test_followup_1201 tests.test_rerun_reuse tests.test_abstain_routing tests.test_generate_log_quota` (Gemini 호출 없음).
- **토큰·비용 집계**: `scripts/eval_emergency_live.py`는 Gemini를 켠 실행의 요약에 모델별 호출 수·토큰·추정 비용을 붙인다 (토큰 수만 기록, 질문 원문 없음).
- **답변 모델 비교**: `scripts/eval_answer_models.py` (Colab, 검색 인덱스 필요). 먼저 `--dry-run`으로 예상 호출 수·비용을 보고, 예상 비용이 `--max-cost`(기본 $5)를 넘으면 실행하지 않는다. `generate.py`는 수정하지 않는다.
- **LLM 단독 vs 우리 서비스**: `scripts/eval_llm_vs_service.py` (Colab, 검색 인덱스 필요). 실행 방법은 아래 "LLM 단독과 비교" 절.
- **실서버(Gemini) 확인**: Colab에서 `python scripts/eval_emergency_live.py` (사용법은 파일 상단 설명). 무료 등급은 모델당 하루 요청 수 제한이 있어 한 번에 Gemini를 약 86회 호출합니다 (문서 6절 + 오탐·미탐 + 이번 요청 + 프롬프트 단서 낱말을 피한 "보류 세트" 21문항). 보류 세트는 최종 판정(키워드 ∪ Gemini)과 Gemini 단독 판정의 놓침·과탐을 따로 보여 줍니다. `--preflight`를 붙이면 본 실행 전에 Gemini를 1회만 호출해 한도를 확인하고, 실패하면 본 실행 없이 종료합니다. 하루 한도(PerDay) 429는 첫 1건에서 바로 중단하고 이어서 할 `--start` 번호를 알려 줍니다. 요약에는 기대와 다른 케이스가 키워드 미탐·Gemini 과탐·Gemini 미탐·최종 불일치로 나뉘어 나옵니다.

### LLM 단독과 비교 (Colab)

같은 문항을 ① 같은 모델 단독(Flash-Lite) ② 우리 서비스 ③ 더 비싼 모델 단독(3.8 Flash, 객관식만 기본)에 풀게 해 비교한다. ①과 ②의 차이가 RAG의 효과다. 튜닝에 쓴 dev 문항은 뺀다.

- `mcq`: 객관식 정답률. 심판 없이 정답 번호로 채점한다.
- `open`: 단답·서술 문항에 실제 서비스 답변 함수로 답하고, 심판 모델이 조건을 모른 채 기준답안과 비교해 채점한다 (정답/부분 정답/오답/답 안 함, 핵심 누락, 위험한 오류).

`colab_backend.ipynb`에서 저장소·데이터·검색 준비를 마친 런타임이라면 아래만 실행한다. 백엔드가 같은 GPU를 쓰고 있으면 메모리가 부족할 수 있으니 서버 셀을 멈추고 돌린다.

```python
import os
from google.colab import userdata
%cd /content/AH-PoC
!git checkout main && git pull --ff-only
os.environ["GEMINI_API_KEY"] = userdata.get("geminiapikey")
D = "/content/drive/MyDrive/AH-PoC"
ARGS = f"--qa /content/data/validation_qa.jsonl --data-dir /content/data --bm25-cache {D}/bm25_index --case-labels {D}/case_labels.json --out-dir {D}/llm_vs_service"

# 1. 예상 호출 수·비용만 (Gemini 호출 없음)
!python scripts/eval_llm_vs_service.py mcq --n 200 {ARGS} --dry-run
!python scripts/eval_llm_vs_service.py open --n 100 {ARGS} --dry-run
# 2. 실행. 끊기면 같은 명령을 다시 실행한다 (끝난 것은 건너뛴다)
!python scripts/eval_llm_vs_service.py mcq --n 200 {ARGS}
!python scripts/eval_llm_vs_service.py open --n 100 {ARGS}
# 3. 문항을 늘릴 때: --n 만 키운다 (앞의 200문항은 재사용)
!python scripts/eval_llm_vs_service.py mcq --n 800 {ARGS}
# 4. 코드를 고친 뒤 새 문항으로 평가할 때: 이미 본 앞 100문항을 건너뛴다 (새 --out-dir 필수. 나중에 쓴 값이 앞의 값을 덮는다)
!python scripts/eval_llm_vs_service.py open --n 100 --skip 100 {ARGS} --out-dir {D}/llm_vs_service_v2
```

- 결과 폴더의 `report.md`가 요약이고(문항 번호와 수치만), `review.csv`는 사람이 확인할 문항이다. `review.csv`와 `open.jsonl`에는 질문·답변 원문이 있으니 저장소에 올리지 않는다.
- 표에는 보류를 오답으로 센 값과 답한 문항만 센 값을 함께 낸다. 둘 다 보고한다.
- 예상·누적 비용이 `--max-cost`(기본 $3)를 넘으면 멈춘다. 3.8 Flash 요금은 2027-01-01부터 두 배다.
- 코드나 프롬프트를 바꾼 뒤에는 새 `--out-dir`을 쓴다 (같은 폴더면 조건이 달라졌다고 멈춘다).

### 모델 비교 실행 절차 (Colab, 응급 판정 → 답변 모델)

호출 수·비용은 사전 추정이다 (토큰 수는 가정, 요금은 제3자 인용값). 선결제 8,000원(약 $5.5)이 총 예산이다.

| 단계 | 내용 | 예상 Gemini 호출 | 예상 비용 |
|---|---|---|---|
| 1 | 브랜치 받기 · 패키지 설치 · 키 설정(보안 비밀) | 0 | 0 |
| 2 | 데이터·검색 인덱스 준비 | 0 | 0 |
| 3 | 응급 표 재확인 (Flash-Lite, 프롬프트 보완 + 보류 세트 포함 86문항) `--preflight` 1회 포함 | 1 + 86 = 87 | 약 $0.05 |
| 4 | 답변 모델 비교 `--dry-run` (200문항 Flash-Lite vs 3.8 Flash) | 0 | 0 (예상 약 $0.54 출력) |
| 5 | 답변 모델 비교 본 실행 (200문항, 확장 200 + 답변 400, 새 결과 폴더) | 약 600 (재시도 제외) | 약 $0.5 (실측 토큰 기준. `--max-cost 3`에서 자동 중단) |
| 6 | Pro 모델 이름 확인 `--list-models` | 0 (모델 목록 조회만) | 0 |
| 7 | 3모델 50문항 (새 결과 폴더: 세 모델이 같은 검색어·청크를 쓰도록 한 프로세스에서 모두 새로 호출, 확장 50 + 답변 150) | 약 200 | 약 $1.8 (Pro thinking 가정. `--max-cost 3`에서 자동 중단) |

비용은 사전 추정이다 (답변 토큰은 2026-12-01 Colab 실측값으로 보정, Pro는 실행된 적이 없어 thinking 2,500토큰 가정, 요금은 제3자 인용값). 선결제 8,000원(약 $5.5)이 총 예산이다.

**실행 기록**: 2026-12-01에 이 절차를 Colab(T4)에서 실행한 노트북은 [notebooks/model_eval_20261201.ipynb](notebooks/model_eval_20261201.ipynb)다 (진행 로그를 지우고 결과 표·요약·p값·토큰·비용만 남김). 이 실행으로 응급 판정 모델 Flash-Lite·타임아웃 3초, 답변 모델 Flash-Lite로 정했고 Pro는 쓰지 않기로 했다.

**시연 녹화·이해도 테스트 전에는 반드시 ① AI Studio에서 잔액 확인 ② 아래 `--preflight` 한 번**을 먼저 한다 (잔액이 바닥나면 중간에 실패한다). 응급 표 재확인(3번)이 이 preflight를 겸한다.

**시연 녹화 전 질문 점검 (3회 반복 판정)**: Gemini 판정은 temperature 0이어도 호출마다 조금 달라질 수 있다 (2026-12-01 재실행에서 5·32번 등이 E1 → E1-정신으로 바뀜). 같은 질문에 녹화본과 다른 안내가 나오지 않도록, 녹화할 질문을 미리 3회씩 판정해 **최종 등급이 매번 기대 범위 안인지** 확인한다. 질문별 결과 캐시는 두지 않는다 (사용자 입력 원문을 메모리에 오래 두지 않는 원칙).
1. 녹화할 질문을 파일로 만든다 (UTF-8, 한 줄에 `질문 | 기대 등급`, `#` 줄은 무시). 기대 등급은 `E1`, `E1*`(이미 복용), `E2`, `E1_MENTAL`, `MENTAL_INFO`, `NONE`, `NONE/E1_MENTAL` 중 하나다 (문서 6절 표기 "해당 없음", "E1-정신"도 가능). 이 파일은 저장소의 `docs/demo_questions.txt`로 커밋해 두고, 재녹화할 때 같은 질문으로 다시 점검한다. 직접 만든 시연용 문장만 넣고 실제 사용자 질문은 섞지 않는다.
2. 실행한다 (질문 수 × 3회 + preflight 1회 호출. 질문 10개면 31회, 몇 센트):
   ```
   !python scripts/eval_emergency_live.py --questions docs/demo_questions.txt --repeat 3 --preflight --sleep 1 --timeout 3
   ```
3. 결과 표의 마지막 열을 본다. `안정`은 3회 모두 같은 최종 등급이다. `허용 범위 안에서 변동`은 매번 기대 안이지만 회차마다 달라진 것이므로 녹화에 쓸 안내를 정하거나 질문을 바꾼다. `✗ 기대 밖 N/3회`가 한 번이라도 있으면 그 질문은 녹화에 쓰지 않는다 (종료 코드 1). 질문은 stdout에만 나오고 파일로 저장하지 않는다 (노트북 출력에는 남는다).

```python
# 1. 브랜치 받기 · 패키지 설치 · 키 (Colab 보안 비밀을 노트북 접근 허용으로 켜 둔다. 비밀 이름은 본인이 만든 이름으로 바꾼다)
import os, subprocess
from google.colab import drive, userdata
drive.mount("/content/drive")
REPO = "/content/AH-PoC"
if not os.path.isdir(f"{REPO}/.git"):
    subprocess.run(["git", "clone", "https://github.com/NeoDeol/AH-PoC.git", REPO], check=True)
%cd /content/AH-PoC
!git fetch origin && git checkout feat/model-eval && git pull --ff-only
%pip install -q -r backend/requirements.txt
os.environ["GEMINI_API_KEY"] = userdata.get("geminiapikey")   # 값은 출력하지 않는다 (.env 불필요)

# 2. 데이터 (Drive → 로컬 디스크). 2026-12-01 Colab에서 /content/drive/MyDrive/AH-PoC 에 아래 세 파일이 있는 것을 확인했다
import shutil
DRIVE_DIR = "/content/drive/MyDrive/AH-PoC"
os.makedirs("/content/data", exist_ok=True)
for name in ("emb.npy", "chunks.jsonl.gz", "validation_qa.jsonl"):
    shutil.copyfile(f"{DRIVE_DIR}/{name}", f"/content/data/{name}")
# BM25 캐시: 아래 --bm25-cache 에는 항상 {DRIVE_DIR}/bm25_index 를 쓴다. search.py 가 형태소 토크나이저 버전을 붙여
# {DRIVE_DIR}/bm25_index_k1v 를 읽고 쓰므로 (2026-12-01 로그: "BM25 캐시 저장: .../bm25_index_k1v"), 이미 만든 캐시를 다시 쓴다.
# bm25_index_k1v 를 직접 넘기면 bm25_index_k1v_k1v 가 되어 캐시를 못 찾고 약 27분 걸려 다시 만든다. 주의!

# 3. 응급 표 재확인: Flash-Lite, 서버 기본 제한 시간(3초)과 같게. preflight 통과 후 81문항 (출력은 화면에만, 파일 저장 없음)
!python scripts/eval_emergency_live.py --models gemini-3.5-flash-lite --preflight --sleep 1 --timeout 3

# 4. 답변 모델 비교 (200문항, Flash-Lite vs 3.8 Flash): 예상 호출 수·비용만 (Gemini·검색 미사용)
!python scripts/eval_answer_models.py --qa /content/data/validation_qa.jsonl --n 200 \
    --models gemini-3.5-flash-lite,gemini-3.8-flash --max-cost 3 --dry-run

# 5. 본 실행 (예상 비용이 --max-cost $3 를 넘으면 실행하지 않는다. 중간에 끊겨도 같은 인자로 다시 실행하면 이어서 한다)
#    --out-dir 은 새 폴더: 이전 50문항 결과(answer_models.jsonl)와 섞이지 않게 한다 (같은 프로세스의 같은 검색어·청크로 비교하기 위해)
!python scripts/eval_answer_models.py --qa /content/data/validation_qa.jsonl --n 200 \
    --models gemini-3.5-flash-lite,gemini-3.8-flash --max-cost 3 \
    --data-dir /content/data --bm25-cache /content/drive/MyDrive/AH-PoC/bm25_index --out-dir /content/drive/MyDrive/AH-PoC/answer_200

# 6. Pro 모델 이름 확인 (이름에 pro 가 들어간 모델만 출력). 2026-12-01 실행에서 gemini-3.1-pro 호출 45건이 모두 오류였다
!python scripts/eval_answer_models.py --list-models
# → 출력된 이름 중 3.1 Pro 에 해당하는 것을 아래 <PRO> 에 넣는다 (예: gemini-3.1-pro-preview 처럼 'models/' 를 뗀 이름)

# 7. Pro 포함 3모델 50문항 (--n 50 --seed 0 은 이전과 같은 50문항).
#    --out-dir 을 새 폴더로 준다: 이전 결과를 재사용하면 Flash-Lite·3.8 Flash 는 이전 프로세스의 검색어·청크, Pro 는 이번 프로세스의 것이라
#    "같은 RAG 조건"이 깨진다. 새 폴더면 세 모델이 한 프로세스에서 같은 확장 결과를 쓴다. 요약에 오류 종류·HTTP 상태·메시지가 나온다.
!python scripts/eval_answer_models.py --qa /content/data/validation_qa.jsonl --n 50 \
    --models gemini-3.5-flash-lite,gemini-3.8-flash,<PRO> --max-cost 3 --dry-run
!python scripts/eval_answer_models.py --qa /content/data/validation_qa.jsonl --n 50 \
    --models gemini-3.5-flash-lite,gemini-3.8-flash,<PRO> --max-cost 3 \
    --data-dir /content/data --bm25-cache /content/drive/MyDrive/AH-PoC/bm25_index --out-dir /content/drive/MyDrive/AH-PoC/answer_pro50
```

참고
- `--preflight`만 따로 하고 싶으면 위 3번을 그대로 실행하면 된다 (preflight가 실패하면 표를 돌리지 않고 종료 코드 2로 끝난다).
- 같은 `--out-dir`로 다시 실행하면 이어서 한다. 시작할 때 "이전 기록 N건 재사용 …"을 출력하고, 이전에 오류 난 행은 다시 호출한다. 검색어 확장은 `--out-dir`의 `expansions.jsonl`(qa_id별, 질문 원문 없음)에 저장해 오류 행 재시도 때도 같은 검색어를 쓴다 (이 파일이 없던 예전 폴더는 재확장한다). 재사용만 한 실행은 토큰·비용 집계가 비고 진행 누적이 $0.000으로 나온다.
- 7번은 이전 결과를 쓰지 않고 3모델을 새로 돌린다. Flash-Lite·3.8 Flash 답변을 다시 호출하는 비용(약 $0.13)이 더 들지만 비교 조건이 같아진다.
- 응급 표 모델 비교가 다시 필요하면 `--models gemini-3.5-flash-lite,gemini-3.8-flash --preflight --timeout 15`.
- 같은 문항의 오류 난 행은 결과 파일에서 "완료"로 세지 않으므로, 같은 인자로 다시 실행하면 그 문항만 다시 호출한다.

**선결제 잔액 소진 오류** (확인한 범위): 포럼 보고에 따르면 HTTP 429 `RESOURCE_EXHAUSTED`에 메시지 `Your prepayment credits are depleted. Please go to AI Studio at https://ai.studio/projects to manage your project and billing.` 형태로 온다. Google 공식 문서에서는 이 형태를 확인하지 못했다(**공식 문서상 형태는 미확인**). 잔액이 남아 있는데도 같은 오류가 나는 결제 동기화 보고가 많으므로, 이 오류가 나면 AI Studio의 잔액·프로젝트 연결을 먼저 확인한다. 두 스크립트는 이 오류(메시지에 `prepayment`와 `depleted`가 함께 있을 때)를 PerDay처럼 재시도 없이 즉시 멈추고, 이어서 할 방법(`--start N` 또는 같은 인자로 재실행)을 알려 준다. 다른 모델 호출도 소용없으므로 `--models` 실행은 나머지 모델을 시작하지 않는다.

## 검색 평가 v2 (Colab, 확장 NONE 평가 · MIN_SCORE 진단)

B의 v2 흐름(확장 → 검색 → MIN_SCORE 보류)에 맞춘 검색 평가 준비다. 무엇을 바꿨고 기존 보고서의 어느 부분이 틀려지는지, 보고서 재생성 명령은 [docs/eval_v2_prep.md](docs/eval_v2_prep.md)에 있다. **Gemini 호출은 검색어 확장뿐**(답변 생성 없음)이고, 모든 명령에 `--dry-run`과 `--max-cost`(기본 $1)가 있다. 비용은 Flash-Lite, 확장 호출당 입력 360·출력 30토큰 가정의 사전 추정이다 (요금은 제3자 인용값).

| 단계 | 내용 | 예상 Gemini 호출 | 예상 비용 |
|---|---|---|---|
| 1 | 브랜치 `feat/eval-v2` 받기 · 패키지(`backend/requirements.txt`에 kiwipiepy·PyStemmer 포함) · 키(Colab 보안 비밀) · `tests/__init__.py` 우회 | 0 | 0 |
| 2 | 데이터 복사 (`emb.npy`, `chunks.jsonl.gz`, `validation_qa.jsonl`). BM25 캐시는 `--bm25-cache …/bm25_index` (자동으로 `_k1v`가 붙어 27분 재생성 없음) | 0 | 0 |
| 3a | `none-eval --dry-run` (dev 100 + 구어체 160 + none_set 100) | 0 | 0 (예상 출력) |
| 3b | `none-eval` 본 실행 | 360 | 약 $0.07 |
| 4a | `gate-sweep --dry-run` | 0 | 0 (3b 뒤에는 새 확장이 무관 질문 40개뿐) |
| 4b | `gate-sweep` 본 실행 (확장 40 + 검색 360개, GPU·BM25 로드) | 40 (3b를 먼저 했을 때) | 약 $0.01 |

```
# 1. 브랜치·패키지·키 (이전 노트북 1번 셀과 같다. 브랜치만 feat/eval-v2)
!git fetch origin && git checkout feat/eval-v2 && git pull --ff-only
%pip install -q -r backend/requirements.txt
os.environ["GEMINI_API_KEY"] = userdata.get("geminiapikey")   # 출력하지 않는다
!touch tests/__init__.py && python -m unittest discover -s tests -t .      # 테스트 (Gemini 호출 없음)

# 2. 데이터 (Drive → 로컬). 결과 폴더는 results/ 아래 새 폴더
# 청크 판정 캐시는 저장소의 eval/data/judge_gemini-3.5-flash-lite_j1.jsonl (식별자·판정값만, 3,125건)을 gate-sweep 이 기본으로 읽는다. 다른 파일은 --judge-cache 로 지정
OUT = "/content/drive/MyDrive/AH-PoC/results/eval_v2"

# 3. 확장 NONE 평가: 먼저 dry-run 으로 호출 수·비용 확인 → 본 실행 (중간에 끊겨도 같은 명령으로 이어서 한다)
!python scripts/eval_search_v2.py none-eval --qa-jsonl /content/data/validation_qa.jsonl --out-dir {OUT} --dry-run
!python scripts/eval_search_v2.py none-eval --qa-jsonl /content/data/validation_qa.jsonl --out-dir {OUT}

# 4. MIN_SCORE 진단
!python scripts/eval_search_v2.py gate-sweep --qa-jsonl /content/data/validation_qa.jsonl --data-dir /content/data \
    --bm25-cache /content/drive/MyDrive/AH-PoC/bm25_index --out-dir {OUT} --dry-run
!python scripts/eval_search_v2.py gate-sweep --qa-jsonl /content/data/validation_qa.jsonl --data-dir /content/data \
    --bm25-cache /content/drive/MyDrive/AH-PoC/bm25_index --out-dir {OUT}
```

- 결과는 `{OUT}`의 `report_none_eval.md`, `report_gate_sweep.md`(+ `.json`: 점수·청크 해시만, 질문 원문 없음)과 확장 캐시(`expansions_svc-<프롬프트 해시>_<모델>.json`)다. 확장 캐시 파일 이름에 서비스 확장 프롬프트(`generate.SYS_QUERY`)의 해시가 들어가므로, 프롬프트가 바뀌면 이전 캐시를 자동으로 쓰지 않는다 (경고 후 새로 만든다).
- `--qa-jsonl`의 행에 `ds`(esstl/prof) 필드가 없고 같은 `qa_id`가 두 데이터셋에 모두 있으면 dev 문항을 고를 수 없어 오류로 멈춘다 (추측하지 않는다). 그때는 원본 폴더를 `--qa-dir`로 준다.
- 종료 코드: 3 = 예상 비용이 `--max-cost` 초과(실행 안 함), 4 = 한도·네트워크·비용 상한으로 중단(같은 명령으로 이어서).

## 준비물

1. **Node.js LTS** (프론트 실행용) — https://nodejs.org
2. **Google 계정** (Colab, Drive)
3. **팀 Drive의 `AH-PoC` 폴더를 "내 드라이브"에 바로가기로 추가**
   - Drive에서 `AH-PoC` 폴더 우클릭 → **정리 → 바로가기 추가** → **내 드라이브** 선택
   - 노트북이 `/content/drive/MyDrive/AH-PoC` 경로를 쓰기 때문에, 바로가기가 없으면 노트북 **4번 셀에서 `FileNotFoundError`** 가 납니다.
   - 폴더 안에는 `emb.npy`, `chunks.jsonl.gz`(필수), `case_labels.json`(선택)이 있어야 합니다. 첫 실행 때 `bm25_index/`가 자동으로 만들어지므로 폴더에 **편집 권한**이 있어야 합니다.
4. **API 키** (아래)

## 키 준비

저장소 루트의 `.env.example`을 복사해 `.env`를 만들고 값을 채웁니다.

```
GEMINI_API_KEY=       ← 각자 발급 (https://aistudio.google.com/apikey)
GEMINI_MODEL=gemini-3.5-flash-lite
NMC_API_KEY=          ← 팀 채팅으로 개인 전달받기
KAKAO_REST_API_KEY=   ← 팀 채팅으로 개인 전달받기
```

- `NMC_API_KEY`, `KAKAO_REST_API_KEY`는 **저장소·공유 Drive 폴더에 올리지 마세요.** 팀 채팅으로 개인에게만 전달합니다.
- `.env`는 `.gitignore`에 들어 있어 커밋되지 않습니다. 그래도 `git add -f`로 강제로 올리지 마세요.
- 이 `.env`는 아래 백엔드 6번 셀에서 업로드할 때 씁니다.
- 무료 등급 Gemini 키는 모델당 하루 요청 수 제한(예: 500회)이 있습니다. 같은 키를 여러 명이 쓰면 금방 소진되어 `429 RESOURCE_EXHAUSTED`가 납니다.

## 1. 백엔드 실행 (Colab)

1. 노트북 열기: https://colab.research.google.com/github/NeoDeol/AH-PoC/blob/main/colab_backend.ipynb
2. **런타임 → 런타임 유형 변경 → T4 GPU** 선택 후 저장
3. **런타임 → 모두 실행**
   - 1번 셀에서 Drive 연결 권한 팝업이 뜨면 허용합니다.
   - 처음에는 패키지 설치, 데이터 복사, BM25 인덱스 생성으로 수 분~십수 분이 걸립니다. (BM25는 한 번 만들면 Drive에 저장되어 다음부터 빠릅니다)
4. **6번 셀**에서 파일 선택 창이 뜨면 내 PC의 `.env`를 선택해 업로드합니다. (업로드한 파일은 읽은 뒤 바로 삭제되고 키는 화면에 출력되지 않습니다)
5. **9번 셀** 출력에서 아래 줄을 복사합니다.
   ```
   VITE_API_BASE_URL=https://xxxx-xxxx-xxxx-xxxx.trycloudflare.com
   ```
6. **10번 셀**에서 `search_kind`가 `'real'`인지 확인합니다.
   ```
   {'search_loaded': True, 'generate_ready': True, 'search_kind': 'real'}
   ```
   `'fake'`이면 큰 경고가 나옵니다 → 아래 문제 해결 참고.

> ⚠ **"GitHub에 사본 저장"을 하지 마세요.** 노트북에 키나 출력이 섞인 채로 공개 저장소에 올라갈 수 있습니다.
> Colab 노트북 안에서 키를 변수에 직접 적었다면 저장·공유 전에 반드시 지우세요.

터널 주소는 **실행할 때마다 바뀝니다.** Colab 세션(탭)을 닫거나 오래 유휴 상태면 세션이 끊깁니다.

## 2. 프론트 실행 (내 PC)

1. `frontend/.env.local` 파일을 만듭니다. 값은 위 5번에서 복사한 주소입니다 (끝에 `/`를 붙이지 않습니다).

   **Windows PowerShell** — 저장소 루트에서:
   ```powershell
   Set-Content -Path frontend\.env.local -Encoding ascii -Value @(
     "VITE_API_BASE_URL=https://xxxx-xxxx-xxxx-xxxx.trycloudflare.com",
     "VITE_USE_MOCK=false"
   )
   ```
   - 반드시 `-Encoding ascii`로 저장하세요. `utf8`로 저장하면 BOM이 붙어 Vite가 변수를 인식하지 못합니다.
   - 메모장·에디터로 만들 때도 "UTF-8 (BOM 없음)" 또는 ASCII로 저장합니다.
   - 파일 이름은 `.env`가 아니라 **`.env.local`** 입니다. (`frontend/.gitignore`가 `*.local`만 무시하므로 `.env`에 넣으면 커밋될 수 있습니다)

2. 실행:
   ```powershell
   cd frontend
   npm install        # 처음 한 번만
   npm run dev
   ```
3. 브라우저에서 http://localhost:5173 을 엽니다. (Vite가 다른 포트로 떠도 백엔드 CORS는 localhost 계열 포트를 모두 허용합니다)

`.env.local`을 바꾸면 **`npm run dev`를 껐다 다시 켜야** 반영됩니다.

## 한 명만 백엔드를 띄워도 됩니다

백엔드(Colab)를 한 명만 실행하고 그 사람이 터널 주소를 공유하면, 나머지는 자기 `frontend/.env.local`에 그 주소만 넣고 프론트를 실행하면 됩니다.
다만 모든 요청이 **백엔드를 띄운 사람의 Gemini 할당량과 Colab 세션**을 씁니다. 그 사람이 세션을 닫으면 모두 끊깁니다.

## 문제 해결

| 증상 | 원인 / 해결 |
|---|---|
| 브라우저 개발자도구에 `404`, 요청이 `localhost:5173/api/chat`으로 간다 | `VITE_API_BASE_URL`이 비어 있다는 뜻입니다. ① 파일이 `frontend/` 안에 있는지 ② 이름이 정확히 `.env.local`인지 ③ ASCII(BOM 없음)로 저장했는지 ④ 값이 비어 있지 않은지 확인하고 **`npm run dev` 재시작** |
| 10번 셀 터널 health가 DNS 오류로 실패 | 터널 주소가 퍼지기까지 몇 분 걸릴 수 있습니다. 잠시 기다린 뒤 10번 셀을 다시 실행하거나, 안 되면 9번 셀부터 다시 실행합니다. 내 PC 브라우저에서 `<터널 주소>/api/health`를 열어 직접 확인해도 됩니다 |
| 위치 권한 거부로 병원 추천이 안 된다 | 브라우저 주소창 왼쪽 아이콘 → **사이트 설정 → 위치 허용**. Windows는 **설정 → 개인 정보 및 보안 → 위치** 서비스도 켜져 있어야 합니다 |
| Colab 로그에 `BGE-M3 로드 (cpu)` | GPU가 아닌 CPU로 로드된 것입니다(매우 느림). **런타임 유형을 T4 GPU로** 바꾸고 5번 셀부터 다시 실행합니다 |
| 10번 셀에 `search_kind`가 `'fake'` 경고 | 가짜 검색으로 답하는 중입니다. **7번 셀(init)을 다시 실행**한 뒤 10번 셀로 확인합니다 |
| Colab 세션이 끊겼다 / 터널 주소가 바뀌었다 | 터널만 끊겼다면 **9번 셀부터** 다시 실행합니다. 세션(런타임)이 초기화됐다면 처음부터 모두 실행합니다. 어느 쪽이든 새 주소를 `frontend/.env.local`에 넣고 `npm run dev`를 재시작합니다 |
| 병원 추천이 "가져오지 못했습니다"(502) | `NMC_API_KEY`, `KAKAO_REST_API_KEY`가 올바른지 확인합니다 (카카오 앱의 로컬 API 사용 설정 포함). 자세한 원인은 Colab 로그에 나옵니다 |
| Gemini 호출이 `429 RESOURCE_EXHAUSTED` | 하루 요청 한도(`PerDay`) 초과이면 다음 날(한국 시간 오후 5시경)까지 풀리지 않습니다. 응급 판정은 이때 키워드 결과만으로 동작합니다. 분당 한도(`PerMinute`)면 잠시 뒤 다시 시도합니다 |
| 6번 셀에서 "키가 비어 있습니다" 경고 | 업로드한 `.env`에 해당 키가 없거나 비어 있습니다. `.env.example` 형식(`이름=값`, 한 줄씩)인지 확인합니다 |

## 로컬 백엔드 (검색 없이 진료과·병원 추천만)

Colab 없이 화면만 확인하고 싶을 때입니다. 검색 데이터가 없으므로 답변 대신 "검색 모듈이 로드되지 않았습니다" 안내가 나오고, **진료과 추천과 병원 추천만** 동작합니다.

```powershell
# 저장소 루트에서 (.env 필요)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install fastapi uvicorn python-dotenv requests google-genai numpy
uvicorn backend.app:app --port 8000
```

`frontend/.env.local`의 주소를 `VITE_API_BASE_URL=http://localhost:8000`으로 바꾸고 `npm run dev`를 재시작합니다.
(검색용 패키지 `faiss-cpu`, `bm25s`, `sentence-transformers`는 로컬에서는 필요 없습니다)
