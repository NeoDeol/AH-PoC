# 검색 평가 v2 준비 기록 (feat/eval-v2)

B의 v2 흐름(확장 → 검색 → MIN_SCORE 보류, `expand_query` 반환값 `[원 질문, ko, en]` / `[]`(NONE) / `[원 질문]`(확장 실패), `answer()`의 `reason`, `is_insufficient`)에 A의 검색 평가 코드(`eval_search.py`)를 맞추는 작업의 기록이다. 이 브랜치에서는 Gemini를 호출하지 않았고, Colab에서 돌릴 준비까지만 했다.

## 0. 시작 시점의 상태 (2026-12-01, origin/main 기준)

- origin/feat/search-v2는 **main에 병합돼 있다** (`git merge-base --is-ancestor origin/feat/search-v2 origin/main` 성공). 그래서 feat/eval-v2에는 별도 병합이 없다.
- 파일별 존재: `search.py`(형태소 BM25 기본값 `BM25_TOKENIZER="morph"`) ○ · `tokenizer.py` ○ · 평가 코드 `eval_search.py`(2,520줄)·`compare.py` ○ · 평가셋 `eval/*.json`(`questions.json`, `stability_set.json`, `offtopic_set.json`, `offtopic_holdout.json`, `gold_suspect.json`) ○.
- **`eval/out/`(실행 결과·확장 캐시·청크 판정 캐시·보고서)는 `.gitignore` 대상이라 저장소에 없다.** 보고서 3종(`report_order.md`, `report_gate_eval.md`, `report_quality_dev.md`)은 로컬 PC에만 있다.
- `eval_search.py`는 2026-11-30 병합 이후 일부가 이미 v2로 바뀌어 있었다 (`NONE_SOURCE="svc"`, `gen_expandfirst_none_morph` 구성, `gate-llm`의 `is_insufficient`). 아래 표는 그것을 반영한 실제 어긋남이다.

## 1. 어긋남 목록과 처리

| # | 위치 | 어긋남 | 처리 |
|---|---|---|---|
| 1 | `expand-gen` 기본값(`--prompt v1`), `cmd_expand_gen` v1 경로 | JSON 모드로 예전 프롬프트(`SYS_QUERY_LEGACY`)를 불러 JSON을 파싱, NONE을 표현할 수 없음 | v1 경로 삭제. `expand-gen`은 항상 서비스 `generate.SYS_QUERY`(JSON 모드 아님) + `generate.parse_expansion`으로 만든다. 기본 `--prompt svc` |
| 2 | `_parse_none_source`, `parse_expansion_v2` | NONE을 `[원 질문]`으로 저장해 확장 실패와 구분되지 않음 | NONE·거부 문구만 옴 → `[]`, 응답 이상 → `[원 질문]`으로 구분 저장 (`status`도 유지) |
| 3 | `load_expansions` (v1 형식 캐시 `expansions_<모델>.json`) | v1 프롬프트 산출물을 그대로 읽음. gen_retrieve_* run에 저장된 예전 확장 검색어도 섞어 읽음 | v2 캐시의 뷰로 교체(`[원 질문, ko, en]`/`[]`/`[원 질문]`). v1 파일이 있으면 경고만 하고 읽지 않음 |
| 4 | 확장 캐시 파일 이름 | 프롬프트 버전 표시 없음(항목에 `prompt` 해시만 있었음) | 파일 이름에 `generate.SYS_QUERY` 해시 12자를 넣음 (`expansions_svc-<해시>_<모델>.json`). 프롬프트가 바뀌면 다른 파일이라 이전 캐시를 자동으로 안 쓰고, 해시 없는 옛 이름·다른 해시 파일은 경고 후 무시 |
| 5 | `cmd_run` 재사용 부분 `list(s) if s else [qq]`, `qs = list(saved) if (saved and …) else [q]` | 저장된 `[]`(NONE)을 원 질문 검색으로 바꿈 | `is not None`으로 구분. NONE이면 검색 없이 보류(점수 0, `gate.none`=True). 레거시 `_retrieve_legacy`도 NONE이면 검색하지 않음 |
| 6 | `cmd_gate_eval`의 xcos | 없는 확장을 inline으로 `_legacy_expand`(v1 프롬프트)로 생성, v1 캐시에 저장 | 보고서 단계에서 Gemini를 부르지 않는다. v2 캐시(`load_expansions`)만 읽고 없으면 "expand-gen 먼저"라고 알린다. NONE은 xcos 0 (서비스와 같음) |
| 7 | `--min-score` 기본값 `LEGACY_MIN_SCORE`(0.60) 하드코딩 (`run`, `gate-diag`), `gate-eval`의 `maxcos ≥ 0.60 (현재)` | 서비스 MIN_SCORE(0.50)와 다른 값으로 돎 | 기본값을 `generate.MIN_SCORE`로(`resolve_min_score`). 옛 값은 `--min-score 0.60`으로 명시. run 파일에 `service_min_score` 기록, 서비스와 다르면 경고. `report-order`는 두 구성의 임계값이 다르면 경고 |
| 8 | `gate-llm` | `gen.INSUFFICIENT.rstrip(".") in text` 였다고 알려졌으나 | **이미 `generate.is_insufficient(text)`로 바뀌어 있었다.** 캐시를 읽을 때도 저장된 답변 원문을 현재 규칙으로 다시 판정한다. 변경 없음 |
| 9 | `report-order` 문구 | "현재(순서)"가 v1 서비스를 가리켜 틀림 | "이전(v1 서비스) / 확장 먼저(v2 서비스 흐름)"로 표기 |
| 10 | `resume-v2` | BM25 캐시 경로가 코드에 박혀 Colab에서 쓸 수 없음 | `--bm25-cache` 옵션 추가 |

레거시 구성(`gen_retrieve_*`: 원 질문 점수로 먼저 보류 → 통과한 질의만 확장)은 **v1 서비스의 동작을 비교 기준으로 남겨 둔 것**이라 삭제하지 않았다 (`_legacy_expand`는 v1 프롬프트를 쓰므로 이 구성을 새로 돌리면 v1 기준이다). 서비스 흐름은 `gen_expandfirst_none_morph`(= 이제 `gen_expandfirst_morph`도 같은 v2 캐시를 읽는다)다.

## 2. 새로 만든 것

- `eval/data/none_set_v1.jsonl` — 합성 질문 100개 (NONE 기대 6범주 × 10, EXPAND 기대 4범주 × 10, 행마다 `expected`·`category`·`rationale`). 기존 세트(안정성셋·무관 질문·확인용)와 겹치지 않음을 테스트로 확인.
- `scripts/eval_search_v2.py`
  - `none-eval`: (a) dev·구어체 증상 세트의 NONE 비율과 해당 id 목록, (b) none_set 범주별 정답률·NONE 오분류 목록·확장 실패 건수. Gemini 호출은 확장뿐.
  - `gate-sweep`: MIN_SCORE 0.40~0.65(0.05 간격)별 의학 질문 보류율, 보류된 질문 중 답할 수 있었던 비율, 무관 질문 통과율, 구어체 그룹 내 뒤집힘, 최고 코사인 히스토그램. 확장·검색만 쓰고 답변 생성 없음. 검색은 서비스 `generate._retrieve`를 그대로 쓴다.
  - 공통: `--dry-run`, `--max-cost`(기본 $1, 초과 예상이면 종료 코드 3, 실행 중 누적 추정이 넘어도 중단), 확장 캐시·보고서는 `--out-dir`에 둔다.

## 3. 기존 보고서에서 v2 변경으로 내용이 틀려지는 부분

### report_order.md (순서 비교)
- 표의 "현재 순서" 열 = `gen_retrieve_morph`(보류 → 확장, **v1 서비스**)이고, "확장 먼저" 열 = `gen_expandfirst_morph`를 **v1 확장 프롬프트(NONE 없음)·임계값 0.60**으로 돌린 결과다. v2 서비스(확장 먼저 + NONE + 0.50 + 새 확장 프롬프트)의 수치가 아니다.
  - 무관 질문 통과율 14/40(35%), 비의학 6/20은 NONE 규칙이 없을 때의 값. v2에서는 크게 달라진다.
  - 보류율(구어체 3.8%, dev 2.0%)과 뒤집힘(0.150)은 임계값 0.60 기준. 서비스는 0.50.
  - "확장 검색어 결과 상태" 표(정상 확장 / 거부 문구가 확장으로 옴 …)는 v1 캐시 기준. v2에는 "NONE / 확장 실패" 열이 필요 (`--new gen_expandfirst_none_morph` 보고서에 이미 있음).
  - "질문당 Gemini 호출" 열은 확장 먼저에서 `1 + 통과율`로 계산하는데, v2에서 NONE으로 보류된 질문은 확장 1회만 쓰므로 통과율이 낮아지면 값이 달라진다.
- "현재 순서"라는 이름이 이제 v1이라 오해를 준다 (코드 문구는 수정함).

### report_gate_eval.md (보류 기준 비교)
- `maxcos ≥ 0.60 (현재)` 줄: 서비스 임계값은 0.50이고, 서비스의 점수는 "원 질문 dense top-1"이 아니라 "확장 검색어까지 합친 hybrid 상위 5개 최고 코사인"이다. 이 줄은 **현재 서비스 판정이 아니다.** v2 서비스 판정에 가장 가까운 것은 xcos 줄(원 질문 + 확장, 단 dense 기준)이다.
- xcos는 v1 프롬프트 확장 기준이고 NONE을 반영하지 못한다.
- 안정성셋 "뒤집힘" 열은 임계값 0.60 기준.
- 2단계 줄의 Gemini 판정은 이 보고서 시점에 `gate-llm`이 끝나지 않은 "대기" 상태였다 (판정 완료 0개).

### report_quality_dev.md (dev 품질)
- `gen_retrieve_*`와 `--ref gen_retrieve_morph`는 **v1 서비스 흐름**이라 "현재 서비스"가 아니다. 쌍체 차이 표의 기준 구성을 `gen_expandfirst_none_morph`로 바꿔야 한다.
- `gen_expandfirst_morph`·`gen_rrf_morph`·`gen_retrieve_*`의 nDCG·P@5는 모두 **v1 확장 검색어**로 만든 값. v2 프롬프트로 확장하면 검색어가 달라져 값이 변한다 (큰 변화는 아닐 가능성이 높지만 재측정 전에는 모름).
- 지연(p50/p95)은 확장 호출을 어떻게 포함했는지가 구성마다 달라 비교에 주의 (`gen_expandfirst_*`는 캐시된 확장을 읽어 확장 지연이 빠짐).
- 새 구성을 dev에서 돌리면 풀에 새 청크가 생겨 `judge`(Gemini 호출)가 필요하다. 판정이 없는 청크는 0점으로 계산돼 nDCG가 낮게 나오므로(†잠정 표시) 판정 후 확정한다.

## 4. 재생성 명령 (실제 재생성은 Colab 결과가 나온 뒤)

전제: 아래 명령은 로컬 `eval/out/`(`gate_sets.json`, 기존 run 파일. 청크 판정 캐시는 `eval/data/judge_gemini-3.5-flash-lite_j1.jsonl`로 저장소에 있다)과 원본 검증 QA 폴더(`--qa-dir`)가 필요하다. 둘 다 저장소에 없으므로 Colab에서 돌리려면 PC의 `eval/out/`을 Drive에 올려 `eval/out/`으로 복사해 둔다 (`--qa-dir`은 `validation_qa.zip` 압축 해제 폴더. zip 내부 구조는 확인하지 못했다).

```
# 1) v2 확장 캐시 (서비스 프롬프트). 필요한 호출 수는 --plan 으로 먼저 확인
python eval_search.py expand-gen --plan
python eval_search.py expand-gen

# 2) 서비스 임계값(기본 generate.MIN_SCORE)으로 v2 흐름 검색 (Gemini 호출 없음)
python eval_search.py run --data-dir <DATA> --bm25-cache <DRIVE>/bm25_index \
    --set quality,stability,offtopic,holdout --configs gen_expandfirst_none_morph --force

# 3) 새 청크 판정 (Gemini 호출, 먼저 --plan)
python eval_search.py judge --split dev --plan
python eval_search.py judge --split dev

# 4) 보고서
python eval_search.py report-order --current gen_retrieve_morph --new gen_expandfirst_none_morph   # report_order_gen_expandfirst_none_morph.md
python eval_search.py gate-eval --data-dir <DATA> --no-llm                                         # report_gate_eval_rr512.md
python eval_search.py report --set quality --split dev --configs dense,hybrid_morph,gen_retrieve_morph,gen_expandfirst_none_morph --ref gen_expandfirst_none_morph
python eval_search.py report --set stability --split dev --configs dense,hybrid_morph,gen_retrieve_morph,gen_expandfirst_none_morph --ref gen_expandfirst_none_morph

# 한 줄 (2~3과 보고서를 이어서): python eval_search.py resume-v2 --data-dir <DATA> --bm25-cache <DRIVE>/bm25_index
```

`gen_retrieve_morph`(v1 서비스)의 기존 run은 임계값 0.60으로 저장돼 있어 새 run(0.50)과 `report-order`에서 임계값이 다르다는 경고가 나온다. 순서 효과만 보려면 `gen_retrieve_morph`도 `--min-score 0.50 --force`로 다시 돌린다 (Gemini 확장 호출이 들어가므로 `--replay-queries expansions`로 v2 확장을 재생해도 되지만, 이 구성은 v1 순서(원 질문 점수 → 확장)라 서비스 동작과는 다르다).

## 5. 서비스 코드에 대한 제안 (수정하지 않았다)

- `generate.py`: 평가에서 NONE 비율을 읽을 수 있도록 `answer()`가 이미 `reason="not_answerable"`을 돌려주므로 추가 변경은 필요 없다. 다만 `expand_query()`가 API 오류와 응답 형식 오류를 둘 다 `[원 질문]`으로 돌려줘서 평가에서 "확장 실패"를 원인별로 나눌 수 없다. 오류 종류를 `_log`에 남기고 있어 평가 쪽에서는 `bad`(형식 오류)만 따로 센다 (API 오류는 캐시에 저장하지 않고 재시도).
