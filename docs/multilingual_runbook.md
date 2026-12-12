# 다국어 기능 — 로컬 실행·확인 절차 (2026-12-12)

PowerShell 기준이고, 저장소 폴더(`AH-PoC`)에서 실행합니다. 데이터 폴더는 저장소 밖(`..\data`)에 있습니다. 절대경로는 코드에 넣지 않고 환경변수로 넘깁니다.

## 0. 한 번만

```powershell
python -m pip install pytest          # 테스트 러너 (이미 설치돼 있으면 생략)
cd frontend; npm install; cd ..       # 프론트 의존성 (이미 있으면 생략)
```

`.env` 파일(저장소 루트, git 무시)에 `GEMINI_API_KEY`, `GEMINI_MODEL`, `NMC_API_KEY`, `KAKAO_REST_API_KEY`가 있어야 합니다. 지금 들어 있습니다.

## 1. 테스트 (Gemini·데이터 없이, 1분)

```powershell
python -m pytest -q                   # 기대: 417 passed (기존 360 + 다국어 57)
cd frontend; npm test; cd ..          # 기대: 10 pass (node --test)
python scripts/eval_emergency_multilang.py   # 응급 키워드 4개 언어 일치 (비용 0)
```

## 2. 백엔드 로컬 실행 (CPU, 메모리 약 3.6GB, 준비 약 30초)

```powershell
$env:AHPOC_DATA_DIR = (Resolve-Path ..\data).Path
python scripts/run_local.py                  # http://127.0.0.1:8000 (Ctrl+C로 종료)
python scripts/run_local.py --smoke          # 2문항(en 응급, zh 일반)을 실제로 물어 보고 종료 (약 100원)
```

- BM25는 `data\bm25_index_k1v` (Drive판, Colab과 같은 빌드)를 씁니다. `search.load`에는 `data\bm25_index`를 넘겨야 합니다. 코드가 `_k1v`를 붙입니다. `scripts/local_env.py`가 이 처리를 합니다.
- 예전 로컬 결과(`../scps` 데이터)와 BM25 빌드가 달라 hybrid 상위 5개가 평균 89% 겹칩니다. dense는 완전히 같습니다. 자세한 내용은 보고서 2절에 있습니다.
- Colab 노트북(`colab_backend.ipynb`)은 바꾸지 않았습니다. Colab에서는 예전처럼 실행하면 됩니다.

## 3-1. 증례 라벨 (case_labels.json, 2026-12-12 마무리 작업)

학술지 5종(KJM·KJG·KSEM·PEMJ·CPHO) 근거를 "개별 증례(T3)"와 "확인된 근거(T2)"로 나누는 파일입니다. 저장소에는 두지 않습니다.

- **내용**: `{"esstl/<c_id>": {"case": true|false, "by": "rule"|"llm"|"llm_failed"}}`, c_id 6,777개(문서 6,708건). 원문은 없습니다.
- **로컬**: `$env:AHPOC_DATA_DIR\case_labels.json`. `backend.app.init()`이 이 경로를 자동으로 읽습니다(`run_local.py --case-labels`로 다른 경로 지정 가능).
  - 확인: `run_local.py` 시작 때 `증례 라벨: 문서 6708건, 증례 2375건`이 출력됩니다. 다른 경로에서는 `from backend import evidence; print(evidence.case_label_count())` → `(6708, 2375)`.
  - 파일이 없으면 `증례 라벨 파일이 없습니다 … 모두 T2` 경고(WARNING)가 나오고, 학술지 근거는 모두 T2로 표시됩니다(오류 아님). 위 출력은 `문서 0건`입니다.
- **다시 만들기** (비용 발생, 약 7,400원):
  `python scripts/make_case_labels.py --head 1200`. 규칙 판정(`scripts/case_rules.py`) 후 애매한 문서만 Gemini가 판정합니다. 원자료는 `data\derived\case_labels\`에 남고, 이미 판정한 문서는 건너뜁니다.
- **Colab (Drive에 직접 올려야 함, 에이전트는 올리지 않음)**:
  1. 로컬 `data\case_labels.json`(약 280KB)을 Drive의 **`AH-PoC` 폴더**에 올립니다. `emb.npy`·`chunks.jsonl.gz`와 **같은 폴더**이고, 경로는 `/content/drive/MyDrive/AH-PoC/case_labels.json`입니다.
  2. 노트북 4번 셀이 이 파일을 `/content/data/`로 복사합니다. 이후 `init(..., case_labels_path=CASE_LABELS)`가 읽습니다(노트북 수정 불필요).
  3. 확인: 노트북 서버 셀 실행 뒤 새 셀에서 다음을 실행합니다.
     ```python
     from backend import evidence; print(evidence.case_label_count())
     ```
     기대값: `(6708, 2375)`. `(0, 0)`이면 파일이 복사되지 않은 것입니다.

## 3. 프론트 연결

```powershell
cd frontend
"VITE_API_BASE_URL=http://127.0.0.1:8000" | Out-File -Encoding utf8 .env.local   # 이미 있으면 내용만 확인
npm run dev
```

- 언어는 설정(톱니바퀴) → **언어**에서 고릅니다. 기본값은 브라우저 언어이고, 지원하지 않는 언어면 한국어입니다. 고른 언어는 localStorage(`ahpoc_lang`)에 저장됩니다.
- 답변 언어는 서버가 **메시지 글자**로 정합니다. 화면이 영어여도 한국어로 물으면 한국어로 답합니다. 한자만 있는 짧은 질문처럼 판단이 애매할 때만 화면 언어를 따릅니다.
- 확인할 질문 예:
  - `I can't breathe` → 영어 E1 안내, 119
  - `二甲双胍有哪些副作用？` → 중국어 답변, 원어 병기
  - `頭痛` (화면 ja) → 일본어
  - `머리가 아파요` (화면 en) → 한국어

## 4. 측정 다시 하기 (비용 발생, 장부 자동 기록)

```powershell
$env:AHPOC_DATA_DIR = (Resolve-Path ..\data).Path
python scripts/eval_emergency_multilang.py --live --limit 1   # 사전 점검 1문항×4언어 (약 50원)
python scripts/eval_emergency_multilang.py --live             # 10문항×4언어 (약 470원)
python scripts/eval_multilingual.py                           # 검색 비교 (확장 캐시가 있으면 0원)
python scripts/eval_multilingual.py --answers 2               # + 답변 6건 (약 120원)
python scripts/usage_ledger.py                                # 누적 비용표
```

- 비용 장부는 `data\derived\usage\gemini_usage_20261212.jsonl`에 쌓입니다. 토큰 수만 기록합니다. 누적이 2,500원 이상이면 스크립트가 새 호출을 거부합니다. 다른 날짜로 새 장부를 쓰려면 `scripts/usage_ledger.py`의 `TAG`를 바꾸세요.
- 측정 원자료는 `data\derived\multilingual\`와 `data\derived\emergency_multilang\`에 있습니다(저장소 밖). 저장소 문서에는 ID·점수·앞 20자만 적습니다.

## 5. 되돌리기 (필요할 때)

| 바꿀 것 | 방법 |
|---|---|
| zh/ja 원 질문 BM25 생략 끄기 | `generate.DENSE_ONLY_NON_BM25 = False` |
| 확장 결과 캐시 끄기 | `backend/app.py` `init()`의 `generate.EXPAND_CACHE_TTL = HISTORY_TTL` 줄 삭제 (기본값 0 = 끔) |
| 응급 외국어 키워드 끄기 | `backend/emergency.py` `keyword_items()`의 `_i18n.keyword_items(...)` 줄 삭제 (Gemini 분류만 남음) |
| 전체 | 작업 브랜치 `feat/multilingual`, 커밋하지 않았습니다. `git stash` 또는 `git checkout -- <파일>`로 되돌리고, 새 파일은 보고서 7절 목록을 보고 지우면 됩니다 |
