# 평가 보완 보고서 — 다른 언어 답변 재생성·점수 관문 캐시·Pro 계열 2차 심판 (2026-12-12)

> 작업 브랜치 `feat/multilingual` (로컬). **커밋·푸시는 하지 않았습니다.**
> 최종본(작업 끝). 원화 비용은 적지 않습니다(토큰 수만, 장부 `data/derived/usage/*_20261212_patch.jsonl`).
> 지난 평가의 공통 조건(질의 확장 캐시 끔, BM25 Drive 빌드 `bm25_index_k1v`, 증례 라벨 사용, 실행 조건 기록, `_final` 파일 보존)을 그대로 따릅니다.

## 1. 결과 요약

| 작업 | 결과 | 확인 방식 |
|---|---|---|
| 1 다른 언어 답변 검사·재생성 | 허용되지 않은 한글이 있는 비한국어 답변 6/30 → **2/30**(2회 모두), 답변 언어 일치 28/30 → 28·29/30. 재생성 비율 17%·10%, 재생성 호출 +0.97초(중앙값, 최대 1.72초). 남은 문제는 모두 중국어(재생성 5건 중 1건만 해결) | 10문항×4언어×2회, `eval/results/multilingual_final_v2.md`, 테스트 21개 |
| 2 점수 관문 캐시 새로 만들기 | 현재 서비스 답변 프롬프트로 282회 새로 만들어 재계산. 바뀐 것은 '2단계' 행뿐: 양성 보류율 0.16 → 0.18, 구어체 보류율 0.53 → 0.55, 뒤집힘 0.40 → 0.42. 서비스 기준 행(maxcos ≥ 0.50) 그대로. quality '판정 신뢰도' 절은 "예전 결과, 이번 실행 아님" 표기 | 예전 캐시는 이름 바꿔 보존, `eval/results/search_report_gate_eval_final.md` |
| 3 Pro 계열 2차 심판 | **gemini-4-carbon**으로 231문장 재판정: 5값 일치 88%, κ **0.83**(2값 0.90). RAG κ 0.85, LLM 단독 κ 0.75(2값 0.64). Flash(보조) κ 0.79보다 1차와 더 일치 | models.list + 공식 문서로 모델 확인, `eval/results/judge_agreement_final.md` |

## 2. 작업 1: 다른 언어 답변의 한글 섞임·언어 불일치 재생성

### 2.1 구현

| 항목 | 내용 |
|---|---|
| 적용 범위 | 한국어가 아닌 질문의 RAG 답변만. `generate.answer()`에서 보류 판정 뒤 `if lang != multilang.DEFAULT and LANG_GUARD:` 블록으로만 들어간다. 한국어 경로는 이 블록을 지나지 않는다 |
| 바꾸지 않은 것 | 생성 프롬프트(SYS_RAG, SYS_CASE_RULE, SYS_LANG_RULE 등), 검색, MIN_SCORE, 언어 감지(`multilang/__init__.py`), 백엔드 |
| 검사 (`multilang/guard.py`) | ① 괄호 안 병기를 뺀 본문으로 `multilang.detect(본문, hint=요청 언어)` ≠ 요청 언어 ② 괄호 밖 한글이 있음 ③ 괄호 안 항목(`/ , 、 ;`로 나눔)에 한글이 있으면서 15자를 넘거나 한자·가나와 섞임 |
| 기준을 정한 근거 | multilingual_final.md의 실제 사례. 허용: `메트포르민`, `위식도역류질환 / 비심장성 흉통`, `고혈압`, `흉부 작열감 / 산 역류`. 불허: zh q05 괄호 밖 한국어 문장, `骨절`·`胸部作열감`·`グルココルチ코이드`, `包括皮下免疫疗법和舌下免疫疗법`, en q01 `이상`. 수정 전 40답변에 적용 → 그 보고서의 문제 답변 6개만 걸림(한국어 0, 나머지 통과) |
| 재생성 | 최대 1회, 같은 자료·같은 질문. 재생성 호출에만 시스템 프롬프트 끝에 아래 추가 지시를 붙임 (`generate.LANG_RETRY_NOTE`, SYS_ 이름이 아니라 프롬프트 해시에 들어가지 않음) |
| 재생성 뒤에도 실패 | 허용되지 않은 한글이 적은 쪽 사용(같으면 언어가 맞는 쪽 → 처음 답변). 재생성이 보류 문구면 처음 답변. 로그: `언어 검사: lang=zh 재생성 후에도 실패 (처음 … 한글 n자 / 재생성 … 한글 m자) → first 사용` (질문 원문 없음) |
| 측정용 기록 | `generate.last_lang_check()` (스레드별, 재생성 여부·사유·재생성 호출 시간) |
| 끄기 | `generate.LANG_GUARD = False`면 수정 전과 같다 |
| 테스트 | `tests/test_lang_guard.py` 21개 (Gemini mock): 통과, 재생성 후 통과(같은 자료·추가 지시는 재생성에만), 재생성 후에도 실패(적은 쪽 선택 ×2, 로그에 질문 없음), 재생성이 보류 문구, 한국어 답변은 검사 안 함(프롬프트 그대로), 허용되는 괄호 병기 5종 통과, 불허 사례 6종, 언어 불일치, 끄기, SYS_* 불변 |

재생성 추가 지시 문구 (`{lang_name}` 자리에 언어 이름):

> [다시 쓰기] 이전 답변에 {lang_name}가 아닌 문장이나 한글 낱말이 섞였습니다. 답변 전체를 {lang_name}로만 씁니다. 한글은 약물명·수치·병명의 괄호 병기 안에서만 씁니다.

### 2.2 재평가 (`eval/results/multilingual_final_v2.md`)

| 지표 (비한국어 30답변) | 수정 전 | 수정 후 1회 | 수정 후 2회 |
|---|---:|---:|---:|
| 답변 언어 일치 (예전 기준) | 28/30 | 28/30 | 29/30 |
| 허용되지 않은 한글이 있는 최종 답변 | 6 (en 1, zh 3, ja 2) | 2 (zh 2) | 2 (zh 2) |
| 괄호 밖 한글이 있는 최종 답변 (예전 지표) | 5 | 2 | 1 |
| 범위 밖 괄호 병기 (직접 분류) | 11/33 | 10/33 | 12/32 |
| 재생성 비율 | - | 5/30 (17%) | 3/30 (10%) |
| 재생성 후에도 실패 | - | 2 | 2 |
| 재생성 호출 시간 | - | 0.85~1.66초 | 0.93~1.72초 |
| 비한국어 지연 중앙값 | 4.4초 | 3.8초 | 4.0초 |

- 일본어는 재생성 3건 모두 해결, 중국어는 5건 중 1건만 해결(2건은 재생성이 오히려 한국어를 더 많이 냄 → 처음 답변 유지).
- 재생성이 일어난 답변은 전체 시간이 약 1.1초 늘었다(중앙값 4.94초 vs 3.82초). 수정 전보다 전체 지연이 짧은 것은 실행 시각 차이(한국어도 5.4 → 3.9·4.2초)다.
- 범위 밖 괄호 병기는 이번 수정의 대상이 아니라 비슷한 수준이다.

### 2.3 한국어 답변·충실도 평가에 영향 없음

- 한국어: 두 회 모두 재생성 0/10, 언어 일치 10/10. 테스트 `test_korean_answer_not_checked_and_prompt_unchanged`(한국어는 답변 호출 1회, 시스템 프롬프트 = `rag_system()`, 검사 기록 없음).
- 해시: 프롬프트 해시 **22b104c31b30 그대로**, `search.py` 2a05b917ec26 그대로. `generate.py` 64d773a02ed1 → fe6bcee3a20c, 차이는 **줄 추가 51줄뿐**(삭제·변경 0). 추가한 줄을 빼면 64d773a02ed1로 돌아간다. 비교에 쓴 수정 전 파일(해시 64d773a02ed1)은 `data\derived\eval_final\patch_backup\generate_64d773a02ed1.py`에 보존했다(git HEAD는 1단계 수정 전이라 git으로는 만들 수 없다).
- 충실도 평가(2-2)는 한국어 질문만 쓰므로 영향이 없어 다시 돌리지 않았다.

## 3. 작업 2: 점수 관문 평가 캐시 새로 만들기

- 예전 캐시 보존: `data\derived\eval_final\search_out\gate_llm_gemini-3.5-flash-lite.jsonl` → `gate_llm_gemini-3.5-flash-lite.old_20261130.jsonl`로 이름 변경(지우지 않음). 첫 판 보고서·실행 조건도 `report_gate_eval_rr512.before_patch_20261212.md`, `conditions_gate-eval.before_patch_20261212.json`으로 복사해 두었다. 저장소 밖 `eval/out`의 원래 캐시는 건드리지 않았다.
- 새 캐시: `eval_search.py gate-llm`으로 282회 전부(2단계 가운데 구간 99 + 안정성셋 변형 160 + 노이즈 40 − 겹침 17) 다시 호출. 현재 서비스 답변 프롬프트 `generate.rag_system()`(SYS_RAG + 증례 규칙)을 쓰고, 청크에 `ds`·`c_id`를 넘겨 서비스와 같은 근거 유형 표시(증례 라벨 사용)로 만들었다 — 예전 평가 코드는 청크 본문·출처만 넘겨 학술지가 모두 '학술지 원저'로 표시됐다(평가 스크립트 수정, 캐시 키는 같음).
- 다시 계산(`gate-eval --no-llm`, 첫 판과 같은 명령): **바뀐 것은 '2단계' 행뿐**이다.

| '2단계' 행 | 양성 보류율 | 비의학 통과율 | 의학 유사 통과율 | 구어체 보류율 | 뒤집힘 |
|---|---:|---:|---:|---:|---:|
| 첫 판 (11-30 캐시) | 0.16 | 0.00 | 0.20 | 0.53 | 0.40 [0.25, 0.55] |
| 보완 (새 캐시) | **0.18** | 0.00 | 0.20 | **0.55** | **0.42 [0.28, 0.57]** |

- 새·예전 캐시의 판정이 같은 호출 253/282. 가운데 구간 99개 중 Gemini 보류 23 → 24.
- quality 보고서의 '판정 신뢰도' 절: **예전 검수 CSV로 계산한 것이 맞다** → 다시 계산하지 않고 두 절 머리에 "예전 결과, 이번 실행 아님"을 적었다. 이유: 그 절은 예전 실행의 질문·청크 쌍에 대한 Gemini(j1)와 Claude 판정의 교차 일치도이고, 이번 실행의 쌍에는 두 번째 판정이 없다(새로 만들려면 별도 판정 작업이 필요). 이번 nDCG도 같은 판정 모델·프롬프트(j1)를 쓰므로 판정 모델 신뢰도의 참고값으로 둔다.
- 결과 파일 `search_report_gate_eval_final.md`는 이름을 유지하고 머리에 변경 이력과 바뀐 행(이전 → 새)을 적었다. quality 파일은 표기만 추가.

## 4. 작업 3: 2차 심판을 Pro 계열로 다시 판정

### 4.1 모델 선택

| 확인 | 결과 |
|---|---|
| `models.list` (이 API 키) | Pro 계열 텍스트 모델은 `gemini-2.5-pro`뿐(호출하면 404 "no longer available to new users"). `gemini-3.1-pro`·`gemini-3.1-pro-preview`는 목록에 없고 직접 호출해도 404. Gemini 4 계열 `gemini-4-hydrogen`·`-neon`·`-carbon`·`-argon` 있음(설명은 "Gemini 4 Carbon"처럼 이름뿐) |
| 공식 문서 | Google AI Studio 모델 문서: Carbon "Our strongest reasoning model"(속도 Deliberate), Neon "Frontier-level intelligence with fast end-to-end task completion", Hydrogen "fast, dependable"(속도 Fast), Argon은 12월 15일 폐기 예정·Carbon으로 연결. Google Cloud 문서: Carbon "Google's frontier model". DeepMind Neon 모델 카드: "frontier-level reasoning … faster and more cost efficiently". 문서에 'Pro'라는 이름은 없음 |
| 출처 | 공식 출처: Google AI Studio 모델 문서 https://aistudio.google.com/docs/models (ai.google.dev/gemini-api/docs/models에서 301로 옮겨짐), 최신 모델 안내 https://aistudio.google.com/docs/latest-model, DeepMind Gemini 4 Neon 모델 카드 https://deepmind.google/models/model-cards/gemini-4-neon/, Google Cloud 'Get started with Gemini 4' https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/start/get-started-with-gemini-4, 호출 한도 문서 https://aistudio.google.com/docs/rate-limits (Gemini 4 모델별 RPM·RPD 없음). 확인일 2026-12-12. |
| 선택 | **`gemini-4-carbon`**: 이 키로 쓸 수 있는 모델 중 공식 문서상 가장 강한 추론 모델(frontier)이라 Pro(3.1 Pro) 이상 등급으로 판단 |
| 한도 | 공개 문서에 Gemini 4 모델별 RPM·RPD가 없음(AI Studio에서 계정별로만 확인 가능) → 지시받은 Gemini 3.1 Pro 한도(분당 25회, 하루 250회)를 스크립트에서 강제(`RateLimiter`, 장부로 오늘 호출 수 확인). 실제 60회 + 확인용 2회, 429·한도 오류 없음 |

### 4.2 결과 (`eval/results/judge_agreement_final.md`)

같은 방법(같은 판정 기준 시스템 프롬프트, 같은 RAG 청크 5개, 1차 라벨 비공개, 231문장 전체).

| 범위 | κ 5값 Carbon / Flash | κ 2값 Carbon / Flash | 5값 일치 Carbon / Flash |
|---|---:|---:|---:|
| 전체 | **0.83** / 0.79 | **0.90** / 0.83 | 88% / 85% |
| LLM 단독 | **0.75** / 0.68 | **0.64** / 0.41 | 82% / 77% |
| RAG | **0.85** / 0.84 | **0.90** / 0.90 | 93% / 93% |

- 불일치 28개(Flash 34개): 일부→근거 없음 8, 일부→지지 8, 일부→주장 없음 6, 지지→일부 2, 그 밖 4. 반대 방향 불일치·모순 판정 0. 혼동행렬·사례 15개·유형 분석은 결과 파일에.
- 지지 비율: RAG 1차 89% / Carbon 91% / Flash 96%, LLM 단독 7% / 14% / 25%. Carbon은 Flash보다 엄격해 1차(Claude)에 더 가깝다. 두 2차 심판끼리 κ 0.86.
- Flash 결과는 지우지 않고 결과 파일 '보조' 절에 그대로 두었다(첫 판 원본은 `data\derived\eval_final\faith_n30_final\judge_agreement_final.before_patch_20261212.md`에도 보존). final_summary.md 4절은 Carbon을 주 결과, Flash를 보조로 고쳤다.
- 한계 문구 유지: 사람이 직접 판정하지 않음(사람 판정 미실시), 2차 심판이 생성 모델과 같은 Gemini 계열. 추가: Carbon이 'Pro 이상'이라는 판단은 문서 설명에 따른 것.

## 5. 점검

| 항목 | 결과 |
|---|---|
| 백엔드 테스트 (`pytest`, AHPOC_DATA_DIR 없이) | 500 passed (지난번 479 + 새 21) |
| 프론트엔드 테스트 (`npm test`) | 14/14 pass |
| 린트 (`npm run lint`, oxlint) | 경고·오류 없음 |
| 빌드 (`npm run build`) | 성공 |
| 저장소 안 데이터 | 없음 (새 결과는 요약 .md만, 원자료·캐시는 `data\derived\`) |
| 기존 결과·캐시 | 지우거나 덮어쓴 것 없음. 덮어쓰기 전에 보존: gate 캐시(이름 변경), gate 보고서·조건, judge_agreement 첫 판, final_summary·gate·quality 결과 파일 사본, 수정 전 generate.py(`data\derived\eval_final\patch_backup\`). quality 사본은 '예전 결과' 표기를 넣은 뒤에 떴고(표기만 추가), faith_n30_final.md는 한 줄 수정 뒤 사본만 있다(바뀐 것은 2차 심판 참조 문장 하나) |

## 6. 바꾼 파일

- 수정: `generate.py`(다른 언어 답변 검사·재생성 블록, 줄 추가만), `eval_search.py`(gate-llm 청크에 ds·c_id), `scripts/eval_final_faith.py`(2차 심판 모델별 한도·결과 파일 모델별, `agree --write`는 결과 파일이 이미 있으면 거부), `scripts/eval_final_multilingual.py`(`gen --run`, `compare`), `eval/results/judge_agreement_final.md`, `eval/results/search_report_gate_eval_final.md`, `eval/results/search_report_quality_dev_final.md`(표기), `eval/results/faith_n30_final.md`(2차 심판 참조 한 줄), `eval/results/final_summary.md`.
- 새로 만듦: `multilang/guard.py`, `tests/test_lang_guard.py`, `eval/results/multilingual_final_v2.md`, 이 보고서.
- 커밋하지 않았다.

## 7. 사용량 장부 (토큰 수)

장부: `data\derived\usage\gemini_usage_20261212_patch.jsonl` (Claude 호출 없음).

| 모델 | 용도 | 호출 | 입력 토큰 | 출력 토큰 |
|---|---|---:|---:|---:|
| gemini-3.5-flash-lite | 작업 1 다국어 재평가 1회 (재생성 5 포함) | 85 | 127,019 | 6,997 |
| gemini-3.5-flash-lite | 작업 1 다국어 재평가 2회 (재생성 3 포함) | 83 | 123,671 | 6,741 |
| gemini-3.5-flash-lite | 작업 2 점수 관문 캐시 | 282 | 613,832 | 34,138 |
| gemini-4-carbon | 작업 3 2차 심판 | 60 | 121,937 | 81,894 |
| gemini-4-carbon, gemini-4-neon | 모델 확인 호출 (수동 기록) | 2 | 82 | 98 |
| **합계** | | **512** | **986,541** | **129,868** |

- 출력 토큰에는 생각(thinking) 토큰을 포함했다. 호출 실패(404 확인 2회)는 토큰이 없어 기록하지 않았다. 모델 확인 호출 2회는 나중에 손으로 적은 행이라 시각(20:10)은 대략값이다(행의 note에 표시).

## 8. 정리

### 8.1 작업별 결과 한 줄

- 작업 1: 비한국어 답변 검사·재생성 추가 → 허용되지 않은 한글이 있는 답변 6/30 → 2/30(2회 모두, 남은 것은 중국어), 재생성 10~17%, 재생성 시 +약 1초. 한국어 경로·프롬프트 해시 그대로.
- 작업 2: 점수 관문 2단계 캐시를 현재 서비스 프롬프트로 새로 만들어 재계산 → 2단계 행만 소폭 변화(양성 보류율 0.16 → 0.18, 뒤집힘 0.40 → 0.42), 서비스 기준 결과 그대로. 판정 신뢰도 절은 "예전 결과" 표기.
- 작업 3: 2차 심판 Gemini 4 Carbon(공식 문서상 최상위 추론 모델) → κ 0.83(2값 0.90), Flash(0.79)보다 1차와 더 일치, 결론("RAG가 자료에 더 충실") 같음.

### 8.2 final_summary.md에서 바뀐 수치 (이전 → 새)

| 절 | 항목 | 이전 | 새 |
|---|---|---|---|
| 고정한 버전 | `generate.py` 해시 | 64d773a02ed1 | 평가 보완 뒤 fe6bcee3a20c (줄 추가만, `multilang/guard.py` 7abfb17ea455 추가). 프롬프트 해시 22b104c31b30 그대로 |
| 2 검색 | 점수 관문 '2단계' 행 | 예전 캐시라 조건 다름(수치 없음) | 양성 보류율 0.18, 구어체 보류율 0.55, 뒤집힘 0.42 (첫 판 0.16 / 0.53 / 0.40) |
| 4 심판 간 일치도 | 주 2차 심판 | gemini-3.8-flash | gemini-4-carbon (Flash는 보조) |
| 4 | 5값 일치 / κ (5값) | 85% / 0.79 | 88% / 0.83 |
| 4 | κ (2값) | 0.83 | 0.90 |
| 4 | RAG κ (5값 / 2값) | 0.84 / 0.90 | 0.85 / 0.90 |
| 4 | LLM 단독 κ (5값 / 2값) | 0.68 / 0.41 | 0.75 / 0.64 |
| 4 | 불일치 문장 수 | 34 | 28 |
| 4 | 2차 심판 지지 비율 RAG / LLM 단독 | 96% / 25% | 91% / 14% |
| 6 다국어 | 답변 언어 일치 zh | 8/10 | 8/10 · 9/10 (2회) |
| 6 | 한국어 섞임 (같은 지표: 괄호 밖 한글이 있는 답변) | 5 | 2 · 1 (2회) |
| 6 | 허용되지 않은 한글이 있는 답변 (새 검사 기준) | 6/30 (첫 판에 적용) | 2/30 · 2/30 |
| 6 | 범위 밖 괄호 병기 | 11/33 | 10/33 · 12/32 |
| 6 | 재생성 비율 / 재생성 시간 | (없음) | 17% · 10% / 중앙값 0.97초, 최대 1.72초 |

### 8.3 확인해야 할 것

1. **2차 심판 모델**: Gemini 3.1 Pro는 이 키로 쓸 수 없어 Gemini 4 Carbon을 'Pro 이상'으로 보고 골랐다. 공식 문서에 Pro라는 이름이 없으므로 이 판단을 받아들일지 확인. (지시 순서상 Gemini 4 등급을 확인하지 못하면 3.1 Pro를 써야 했지만, 3.1 Pro는 호출 자체가 404였다.)
2. **Gemini 4 Carbon 한도**: 공개 문서에 모델별 RPM·RPD가 없어 3.1 Pro 한도(25/250)를 적용했다. AI Studio의 계정 한도 화면에서 실제 값을 확인하면 좋다.
3. **중국어 한글 섞임**: 재생성으로 영어·일본어는 해결됐지만 중국어는 2회 모두 2건이 남았다(재생성이 오히려 한국어를 더 내기도 함). 프롬프트를 바꾸지 않는 범위의 한계이므로, 중국어에 다른 대책(예: 번역 전용 후처리, 다른 생성 모델)이 필요한지 결정.
4. **검사 기준 15자 (정의 확인)**: 괄호 안을 `/ , 、 ;`로 나눈 항목 하나의 **전체 길이(라틴 문자·공백 포함)**가 15자를 넘고 한글이 들어 있으면 불허로 정했다(한글 글자 수만 세는 방식이 아님). 수정 전·후 비한국어 답변 90개(재생성 전 답변 포함)에서 이 조건(`hangul_paren_long`)에 걸린 것은 0건이라 이 정의가 이번 결과를 바꾸지는 않았다. `BMI; 체중 kg/ 신장 m 2`처럼 짧은 한글 계산식은 통과한다. 정의를 이대로 둘지 확인.
5. **평가 스크립트 변경** (`eval_search.py gate-llm`이 청크에 ds·c_id를 넘김): 서비스와 같은 프롬프트를 만들기 위한 평가 쪽 수정이다. 검색 로직은 바꾸지 않았다.
6. **원어민 검수**: 괄호 병기 범위(증상명·기관명 병기)와 번역 정확성은 이번 검사가 다루지 않는다. `multilingual_final_v2.md`와 `multilingual_final.md`의 문제 답변을 원어민이 확인.
7. **지난 보고서의 할 일**(Drive 업로드, 폼 만들기, 모집 게시, 설문 후 분석)은 그대로 남아 있다(`docs/eval_report_20261212.md` 8.3절).
