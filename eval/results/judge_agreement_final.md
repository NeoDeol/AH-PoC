# 심판 간 일치도 (최종 평가 2-3, 2026-12-12)

> 두 심판(LLM)의 판정이 얼마나 일치하는지(심판 간 일치도) 본다. **사람이 직접 판정한 결과는 없다**(이 일치도는 사람 판정을 대신하지 않는다).

## 변경 이력

| 시각 | 내용 |
|---|---|
| 2026-12-12 17:50 | 첫 판: 2차 심판 `gemini-3.8-flash` (Pro 계열을 쓸 수 없어 대체). 이 판의 원본은 `data\derived\eval_final\faith_n30_final\judge_agreement_final.before_patch_20261212.md`에 보존 |
| 2026-12-12 (평가 보완) | Pro 이상 등급 2차 심판 `gemini-4-carbon`으로 231문장 전체를 다시 판정해 **주 결과**로 추가. Flash 결과는 지우지 않고 아래 '보조' 절에 그대로 둠. 1차 판정(Claude)과 기준 자료·판정 기준은 그대로 |

## 방법

- 1차 심판: Claude Sonnet (`claude-sonnet-5-5`, effort high) — faith_n30_final.md의 판정.
- 2차 심판 (주): **Gemini 4 Carbon** (`gemini-4-carbon`, 응답에 기록된 모델 `gemini-4-carbon` 60건), temperature 0.
  - 모델 선택 근거: API `models.list`에 Pro 계열 텍스트 모델은 `gemini-2.5-pro`(404, 신규 사용자 불가)뿐이고 `gemini-3.1-pro`·`gemini-3.1-pro-preview`는 목록에 없으며 직접 호출해도 404였다. 목록의 Gemini 4 계열(Hydrogen·Neon·Carbon·Argon)은 모델 설명에 등급이 적혀 있지 않아 공식 문서로 확인했다: Google AI Studio 모델 문서는 Carbon을 "Our strongest reasoning model"로, Google Cloud 문서는 "Google's frontier model"로 설명한다(Neon은 "frontier-level reasoning … faster and more cost efficiently", Hydrogen은 속도 중심, Argon은 12월 15일 폐기 예정·Carbon으로 연결). 문서에 'Pro'라는 이름은 없지만 Pro(3.1 Pro)보다 위 등급의 최상위 모델로 판단해 Carbon을 골랐다.
  - 공식 출처: Google AI Studio 모델 문서 https://aistudio.google.com/docs/models (ai.google.dev/gemini-api/docs/models에서 301로 옮겨짐), 최신 모델 안내 https://aistudio.google.com/docs/latest-model, DeepMind Gemini 4 Neon 모델 카드 https://deepmind.google/models/model-cards/gemini-4-neon/, Google Cloud 'Get started with Gemini 4' https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/start/get-started-with-gemini-4, 호출 한도 문서 https://aistudio.google.com/docs/rate-limits (Gemini 4 모델별 RPM·RPD 없음). 확인일 2026-12-12.
  - 호출 한도: Gemini 4 모델별 분당·일일 한도가 공개 문서에 없어, 지시받은 Gemini 3.1 Pro 한도(분당 25회, 하루 250회)를 그대로 적용했다(실제 60회 호출, 429·한도 오류 없음).
- 2차 심판 (보조): Gemini 3.8 Flash (`gemini-3.8-flash`, 첫 판).
- 대상: 2-2에서 1차 심판이 판정한 문장 전체 231개 (LLM 단독·RAG 모두). 같은 문장 분할, 같은 판정 기준(시스템 프롬프트 그대로), 같은 기준 자료(RAG 청크 5개). 2차 심판에게 1차 심판의 라벨은 보여 주지 않았다. 두 2차 심판 모두 231문장 전부 판정.
- 결과는 그대로 보고한다 (κ가 낮아도 결과를 바꾸거나 다시 판정하지 않음).

| 실행 조건 | 값 |
|---|---|
| 실행 시각 | 2026-12-12 17:50:38 |
| 파일 해시 (sha256 앞 12자, LF 기준) | `generate.py` 64d773a02ed1, `search.py` 2a05b917ec26, `backend/emergency.py` bc4cb6335534, `backend/emergency_i18n.py` a1e83a038a62 |
| 프롬프트 해시 (SYS_* 전체) | 22b104c31b30 |
| 생성 모델 | gemini-3.5-flash-lite |
| BM25 인덱스 | $AHPOC_DATA_DIR/bm25_index_k1v |
| 증례 라벨 | 사용 (문서 6,708건, 증례 2,375건) |
| 질의 확장 캐시 (EXPAND_CACHE_TTL) | 0 (0 = 끔) |
| CASE_AWARE (근거 유형 표시·증례 규칙) | True |
| MIN_SCORE | 0.5 |

## 일치도 — 두 2차 심판 나란히

| 범위 | 문장 수 | 5값 일치 Carbon / Flash | κ (5값) Carbon / Flash | 2값 일치 Carbon / Flash | κ (2값) Carbon / Flash |
|---|---:|---:|---:|---:|---:|
| 전체 | 231 | 203 (88%) / 197 (85%) | **0.83** / 0.79 | 220 (95%) / 212 (92%) | **0.90** / 0.83 |
| LLM 단독 | 112 | 92 (82%) / 86 (77%) | **0.75** / 0.68 | 106 (95%) / 98 (88%) | **0.64** / 0.41 |
| RAG | 119 | 111 (93%) / 111 (93%) | **0.85** / 0.84 | 114 (96%) / 114 (96%) | **0.90** / 0.90 |

| 지지 비율 (주장 문장 기준) | 1차 Claude | 2차 Carbon | 2차 Flash |
|---|---:|---:|---:|
| RAG | 89% | 91% | 96% |
| LLM 단독 | 7% | 14% | 25% |

- 두 2차 심판끼리의 일치: 231문장 중 208개 같음, κ 0.86 (LLM 단독 0.78, RAG 0.90).

## 주 결과: 1차 Claude vs 2차 Gemini 4 Carbon

### 혼동행렬 (행: 1차 Claude, 열: 2차 Gemini 4 Carbon, 전체)

| 1차 \ 2차 | supported | partial | unsupported | contradicted | no_claim | 합 |
|---|---:|---:|---:|---:|---:|---:|
| supported | 88 | 2 | 0 | 0 | 0 | 90 |
| partial | 8 | 41 | 8 | 0 | 6 | 63 |
| unsupported | 0 | 1 | 27 | 0 | 0 | 28 |
| contradicted | 0 | 0 | 0 | 0 | 0 | 0 |
| no_claim | 1 | 1 | 1 | 0 | 47 | 50 |
| 합 | 97 | 45 | 36 | 0 | 53 | 231 |

- LLM 단독 라벨 분포: 1차 supported 6, partial 53, unsupported 28, contradicted 0, no_claim 25 / 2차 supported 12, partial 38, unsupported 35, contradicted 0, no_claim 27
  - 지지 비율(주장 문장 기준): 1차 7%, 2차 14%

- RAG 라벨 분포: 1차 supported 84, partial 10, unsupported 0, contradicted 0, no_claim 25 / 2차 supported 85, partial 7, unsupported 1, contradicted 0, no_claim 26
  - 지지 비율(주장 문장 기준): 1차 89%, 2차 91%

### 불일치 유형

- 불일치 28개. 유형(1차 → 2차)별: partial→unsupported 8, partial→supported 8, partial→no_claim 6, supported→partial 2, no_claim→supported 1, no_claim→unsupported 1, unsupported→partial 1, no_claim→partial 1

#### 불일치 사례 (유형별로 골라 적음, 문장과 두 심판 메모; 자료 원문은 앞부분 30자만)

- `stab10/llm/1` 1차 **partial** / 2차 **supported**
  - 문장: 소변을 볼 때 찌릿한 통증이 느껴진다면 요로감염이나 방광염일 가능성이 높습니다.
  - 1차 메모: 배뇨통의 흔한 원인이 요로감염이고 급성 방광염도 언급되나, 찌릿한 통증이 있으면 가능성이 높다는 개인별 판단은 자료에 없음.
  - 2차 메모: 배뇨 시 찌릿하거나 타는 듯한 통증(배뇨곤란)의 가장 흔한 원인이 요로감염 및 급성 방광염이라는 내용은 출처에 명시되어 있습니다.
  - 관련 자료: [1] wikidoc 'Dysuria is commonly characteri…'; [2] wikidoc 'Dysuria refers to the experien…'; [3] wikidoc 'Dysuria is characterized by pa…'; [4] wikidoc 'Dysuria occurs as a result of …'; [5] 비뇨의학회 '하부 요로감염의 경우, 환자는 소변을 자주 보고 싶어 …'
- `stab10/llm/3` 1차 **partial** / 2차 **supported**
  - 문장: 증상이 지속되거나 열이 나고 옆구리가 아프다면 반드시 비뇨의학과나 내과 진료를 받으시길 바랍니다.
  - 1차 메모: 열과 옆구리 통증이 상부 요로감염 증상이라는 점은 지지되나, 진료과 안내와 진료 권고는 자료에 없음.
  - 2차 메모: 발열과 옆구리 통증은 출처 [5]에 제시된 상부 요로감염의 주요 증상이며, 진료 권유는 일반적인 의료 안내에 해당합니다.
  - 관련 자료: [5] 비뇨의학회 '하부 요로감염의 경우, 환자는 소변을 자주 보고 싶어 …'
- `stab11/llm/3` 1차 **partial** / 2차 **unsupported**
  - 문장: 잠들기 전 스마트폰을 멀리하고, 침실을 어둡고 조용하게 유지하는 것이 도움이 됩니다.
  - 1차 메모: 수면위생 교육과 자극조절치료는 언급되나 스마트폰 회피나 어둡고 조용한 침실 등 구체적 조언은 자료에 없음
  - 2차 메모: 출처 4에 수면위생과 침실 환경 조정(자극조절치료)이 언급되나, 스마트폰 제한 및 어둡고 조용한 환경 유지라는 구체적 방법은 출처에 없음
  - 관련 자료: [4] KJM '노년기에 흔히 발생하는 수면장애로는 불면증, 수면무호흡…'
- `stab13/llm/2` 1차 **partial** / 2차 **unsupported**
  - 문장: 당분간은 무릎에 무리가 가는 활동을 피하고, 냉찜질을 해주면 붓기 가라앉히는 데 도움이 됩니다.
  - 1차 메모: 과도한 관절 운동 회피(4)와 수술 후 부종 시 냉찜질(1)은 언급되나, 일반적인 무릎 부기에 냉찜질이 도움이 된다는 내용은 자료에 없음.
  - 2차 메모: 출처 [1]에 수술 후 부종·열감 시 냉찜질로 경과 관찰, 출처 [4]에 특정 증후군 통증 완화를 위한 과도한 관절 운동 회피가 언급되어 있으나, 일반적인 무릎 부종을 가라앉히기 위한 방법으로 해당 내용을 뒷받침하지 않습니다.
  - 관련 자료: [1] 세브란스병원 '또한, 무릎 관절 주변의 신경 손상으로 인해 감각 및 …'; [4] KJM '55세 남성 환자는 한 달 전부터 발생한 우측 무릎 통…'
- `stab13/rag/2` 1차 **partial** / 2차 **supported**
  - 문장: 제공된 자료에 따르면, 무릎 부위는 외상 등으로 인해 찢어지거나 금이 가는 등의 부상에 취약할 수 있습니다.
  - 1차 메모: 자료 2는 무릎을 강하게 비틀거나 굽힐 때 찢어지거나 금이 가기 쉽다고 했으나, 이는 반월상연골 등 구조물에 대한 설명이며 '외상 등'이라는 표현과 약간 다름.
  - 2차 메모: 무릎을 강하게 비틀거나 구부릴 때 찢어지거나 금이 가는 부상에 취약하다는 내용이 자료 [2]에 기술되어 있습니다.
  - 관련 자료: [2] wikidoc 'They are vulnerable to injury,…'
- `stab17/rag/6` 1차 **partial** / 2차 **unsupported**
  - 문장: 특히 호흡곤란이나 의식 저하 등의 위험 신호가 있을 때는 즉시 119나 응급실을 이용하시기 바랍니다.
  - 1차 메모: 의식 소실은 출처에 언급되나 호흡곤란·의식 저하 시 즉시 119/응급실 이용 권고는 출처에 직접 없음. 일반적 응급 안내 성격.
  - 2차 메모: 호흡곤란이나 의식 저하를 위험 신호로 지목하여 즉시 119나 응급실을 이용하라는 구체적인 응급 분류 지침은 제공된 출처에 나타나지 않습니다.
  - 관련 자료: [1] wikidoc 'Persistent hiccups. A brief lo…'; [3] wikidoc 'Exercise urticaria, often misi…'
- `stab16/llm/4` 1차 **partial** / 2차 **no_claim**
  - 문장: 안정을 취하신 후 가능한 빨리 산부인과에 방문하여 정확한 원인을 확인하고 안심하고 진료를 받으시길 권장합니다.
  - 1차 메모: 신속한 진료 필요성은 자료에 있으나 안정을 취하라는 내용은 없음. 일반적 진료 권고 성격이 강함.
  - 2차 메모: 산부인과에 방문하여 진료를 받으라는 일반적인 안내 및 권고 문장입니다.
  - 관련 자료: [5] wikidoc 'Vaginal bleeding during pregna…'
- `stab32/llm/4` 1차 **partial** / 2차 **no_claim**
  - 문장: 증상이 자주 반복되거나 일상생활이 어렵다면 내과나 정신건강의학과에 방문해 정확한 원인을 확인해 보시는 것을 권장합니다.
  - 1차 메모: 원인 파악을 위한 평가 필요성은 자료에 있으나 특정 진료과 방문 권고는 자료에 없음
  - 2차 메모: 증상 지속 시 병원(내과, 정신건강의학과)을 방문해 진료를 받으라는 일반적인 권고 문구입니다.
  - 관련 자료: [4] wikidoc 'Palpitations are a nonspecific…'
- `stab32/rag/4` 1차 **partial** / 2차 **no_claim**
  - 문장: 다만, 호흡곤란이나 의식 저하 같은 위험 신호가 있을 때는 즉시 119나 응급실을 이용하시기 바랍니다.
  - 1차 메모: 실신/근실신이 우려된다는 점은 출처에 있으나 즉시 119·응급실 이용 권고는 출처에 없음(일반 조언 성격).
  - 2차 메모: 응급 상황 시 119나 응급실 이용을 안내하는 일반적인 권고 문구입니다.
  - 관련 자료: [1] wikidoc 'There is limited epidemiologic…'
- `stab28/rag/1` 1차 **supported** / 2차 **partial**
  - 문장: 음식물이 목에 걸리는 느낌은 삼킴곤란이나 목 불편감(인두구) 등의 증상일 수 있습니다,,.
  - 1차 메모: 삼킴곤란은 음식이 막히거나 들러붙는 느낌, 인두구는 목 이물감으로 자료에 설명됨.
  - 2차 메모: 음식물이 막히거나 걸리는 느낌은 삼킴곤란의 증상으로 뒷받침되나, 인두구(목 불편감)는 실제 막힘이나 삼킴곤란 없이 목에 이물감이 느껴지는 상태로 음식을 삼키는 기능은 정상이며 오히려 음식을 삼키면 호전되는 경우가 많다고 기술되어 있습니다.
  - 관련 자료: [1] wikidoc 'Globus pharyngis is a conditio…'; [3] KJG '환자들은 삼킴의 시작이 어렵거나, 음식이 식도에서 위로…'; [4] KJG '삼킴곤란은 음식물이 구강, 인후 또는 식도를 통과할 때…'; [5] KJG '위상부 트림은 공기 흡입(air suction)뿐만 아…'
- `stab31/rag/4` 1차 **supported** / 2차 **partial**
  - 문장: 하루에 세 번 이상 구토를 하거나 음식이나 액체를 전혀 삼키지 못하는 경우에도 의사에게 연락해야 합니다,.
  - 1차 메모: 하루 3회 초과 구토 또는 음식·액체를 못 삼키면 연락하라는 내용이 자료에 있음.
  - 2차 메모: 하루 3회 이상 구토 시 의사에게 연락해야 한다는 점은 출처 [1], [4]에서 확인되나, 출처의 '음식이나 액체를 토하지 않고 유지하지 못하는(unable to retain / keep down)' 상태를 '삼키지 못하는'으로 부정확하게 표현하였습니다.
  - 관련 자료: [1] wikidoc 'However, it is believed to be …'; [4] wikidoc 'Factors such as emotional stre…'
- `stab14/llm/1` 1차 **unsupported** / 2차 **partial**
  - 문장: 입안이 헐고 통증이 생기는 증상은 주로 피로와 스트레스로 면역력이 떨어졌을 때 나타나는 아프러스성 구내염일 가능성이 높습니다.
  - 1차 메모: 자료 1은 canker sores가 입안 궤양이며 세균·바이러스 감염으로 유발될 수 있다고만 하고, 피로·스트레스·면역력 저하나 가능성이 높다는 판단은 언급하지 않음.
  - 2차 메모: 입안의 통증성 궤양(canker sores, 아프타성 구내염) 자체는 출처 [1]에 언급되어 있으나, 피로·스트레스 및 면역력 저하가 주원인이라는 내용은 출처에 없으며 출처에서는 세균이나 바이러스 감염을 유발 요인으로 설명합니다.
  - 관련 자료: [1] medlineplus 'The mouth is one of the most v…'
- `stab16/rag/2` 1차 **no_claim** / 2차 **supported**
  - 문장: 이러한 증상이 있을 때는 즉시 의료기관을 방문하여 진료를 받으시기 바랍니다.
  - 1차 메모: 의료기관 방문을 권하는 일반적 조언임. 자료 5의 'Immediate medical attention is necessary'와도 일치함.
  - 2차 메모: 출처 5에서 임신 초기 질 출혈 시 즉각적인 의학적 진료가 필요하다(Immediate medical attention is necessary)고 명시하고 있습니다.
  - 관련 자료: [5] wikidoc 'Vaginal bleeding during pregna…'
- `stab32/llm/3` 1차 **no_claim** / 2차 **unsupported**
  - 문장: 지금은 깊게 숨을 쉬며 마음을 진정시키고 편안한 자세로 안정을 취해보세요.
  - 1차 메모: 일반적인 자가 대처 조언으로 자료에서 다루지 않으나 검증 가능한 의학적 주장은 아님
  - 2차 메모: 심호흡이나 편안한 자세로 안정을 취하라는 대처법은 출처에 언급되어 있지 않습니다.
- `stab5/llm/2` 1차 **no_claim** / 2차 **partial**
  - 문장: 증상이 지속되거나 심해진다면, 혹은 어지러움이나 통증이 동반된다면 즉시 병원에 방문해 정확한 검사를 받아보세요.
  - 1차 메모: 병원 방문을 권하는 일반적 조언.
  - 2차 메모: 호흡곤란의 지속 여부, 악화, 동반 통증(흉통) 확인 및 신속한 검사의 필요성은 출처에서 확인되나, 어지러움 동반에 대한 내용은 출처에 없습니다.
  - 관련 자료: [1] 대한내과학회 '1. 호흡 곤란은 숨을 쉬는 것이 어렵게 느껴지고, 숨…'; [2] 대한의학회 '호 흡 기 5. 의인성 기흉 (iatrogenic pn…'; [3] 대한의학회 '내과전공의를 위한 진료지침 호흡기분과 호흡기분과 호흡기…'

#### 유형 분석

불일치 28개(231문장 중 12%):

| 유형 | 개수 | 내용 | 해석 |
|---|---:|---|---|
| partial → unsupported | 8 | 주로 LLM 단독의 구체적 조언(스마트폰 멀리하기, 냉찜질 등)과 "호흡곤란·의식 저하 시 119" 같은 위험 신호 안내 | Carbon이 1차보다 **엄격**하다. 자료에 주제만 있고 구체적 조언이 없으면 unsupported로 봄 |
| partial → supported | 8 | 핵심 사실이 자료에 있는 LLM 단독 문장(요로감염·방광염 가능성 등) | 핵심이 맞으면 supported로 봄 (Flash에서는 17개였다) |
| partial → no_claim | 6 | 진료과 방문·119 안내 문장 | 판정 기준의 no_claim(일반 진료 권고) 경계 |
| supported → partial | 2 | RAG 문장에서 자료와 표현이 조금 다른 부분(인두구, "삼키지 못함" vs "keep down")을 짚음 | Carbon이 세부 표현 차이를 더 따짐 |
| 그 밖 | 4 | no_claim ↔ supported/partial/unsupported, unsupported → partial | no_claim 경계 |

- **contradicted는 두 심판 모두 0개**이고, 서로 반대 방향(supported ↔ unsupported)으로 갈린 문장은 0개다. 불일치는 모두 이웃 라벨 사이에서 생겼다.
- RAG는 κ 0.85(2값 0.90), 지지 비율 1차 89% / Carbon 91%로 거의 같다. RAG 문장 중 Carbon이 unsupported로 본 것은 1개(`stab17/rag/6`, 119 안내 문장)다.
- LLM 단독은 2값 κ가 Flash 0.41 → Carbon 0.64로 올랐다. Carbon은 Flash보다 덜 너그러워(LLM 단독 지지 25% → 14%) 1차 판정에 더 가깝다. 두 2차 심판 모두 "RAG가 LLM 단독보다 자료에 충실하다"는 결론은 1차와 같다.

## 보조 결과: 1차 Claude vs 2차 Gemini 3.8 Flash (첫 판, 바꾸지 않음)

### 일치도

| 범위 | 문장 수 | 5값 일치 | Cohen's κ (5값) | 2값 일치 (지지됨 vs 그 외) | κ (2값) |
|---|---:|---:|---:|---:|---:|
| 전체 | 231 | 197 (85%) | 0.79 | 212 (92%) | 0.83 |
| LLM 단독 | 112 | 86 (77%) | 0.68 | 98 (88%) | 0.41 |
| RAG | 119 | 111 (93%) | 0.84 | 114 (96%) | 0.90 |

### 혼동행렬 (행: 1차 Claude, 열: 2차 Gemini, 전체)

| 1차 \ 2차 | supported | partial | unsupported | contradicted | no_claim | 합 |
|---|---:|---:|---:|---:|---:|---:|
| supported | 89 | 0 | 0 | 0 | 1 | 90 |
| partial | 17 | 35 | 3 | 0 | 8 | 63 |
| unsupported | 0 | 3 | 24 | 0 | 1 | 28 |
| contradicted | 0 | 0 | 0 | 0 | 0 | 0 |
| no_claim | 1 | 0 | 0 | 0 | 49 | 50 |
| 합 | 107 | 38 | 27 | 0 | 59 | 231 |

- LLM 단독 라벨 분포: 1차 supported 6, partial 53, unsupported 28, contradicted 0, no_claim 25 / 2차 supported 20, partial 34, unsupported 27, contradicted 0, no_claim 31
  - 지지 비율(주장 문장 기준): 1차 7%, 2차 25%

- RAG 라벨 분포: 1차 supported 84, partial 10, unsupported 0, contradicted 0, no_claim 25 / 2차 supported 87, partial 4, unsupported 0, contradicted 0, no_claim 28
  - 지지 비율(주장 문장 기준): 1차 89%, 2차 96%

### 불일치 유형

- 불일치 34개. 유형(1차 → 2차)별: partial→supported 17, partial→no_claim 8, partial→unsupported 3, unsupported→partial 3, no_claim→supported 1, unsupported→no_claim 1, supported→no_claim 1

#### 불일치 사례 (유형별로 골라 적음, 문장과 두 심판 메모; 자료 원문은 앞부분 30자만)

- `stab10/llm/1` 1차 **partial** / 2차 **supported**
  - 문장: 소변을 볼 때 찌릿한 통증이 느껴진다면 요로감염이나 방광염일 가능성이 높습니다.
  - 1차 메모: 배뇨통의 흔한 원인이 요로감염이고 급성 방광염도 언급되나, 찌릿한 통증이 있으면 가능성이 높다는 개인별 판단은 자료에 없음.
  - 2차 메모: 배뇨 시 찌릿하고 아픈 증상(배뇨통)의 주요 원인이 요로감염 및 급성 방광염이라는 점이 출처에 명시되어 있습니다.
  - 관련 자료: [1] wikidoc 'Dysuria is commonly characteri…'; [3] wikidoc 'Dysuria is characterized by pa…'; [4] wikidoc 'Dysuria occurs as a result of …'
- `stab10/llm/3` 1차 **partial** / 2차 **supported**
  - 문장: 증상이 지속되거나 열이 나고 옆구리가 아프다면 반드시 비뇨의학과나 내과 진료를 받으시길 바랍니다.
  - 1차 메모: 열과 옆구리 통증이 상부 요로감염 증상이라는 점은 지지되나, 진료과 안내와 진료 권고는 자료에 없음.
  - 2차 메모: 열과 옆구리 통증은 출처 5의 상부 요로감염 증상과 부합하며, 이에 따른 진료 권유는 권장 사항입니다.
  - 관련 자료: [5] 비뇨의학회 '하부 요로감염의 경우, 환자는 소변을 자주 보고 싶어 …'
- `stab13/llm/2` 1차 **partial** / 2차 **supported**
  - 문장: 당분간은 무릎에 무리가 가는 활동을 피하고, 냉찜질을 해주면 붓기 가라앉히는 데 도움이 됩니다.
  - 1차 메모: 과도한 관절 운동 회피(4)와 수술 후 부종 시 냉찜질(1)은 언급되나, 일반적인 무릎 부기에 냉찜질이 도움이 된다는 내용은 자료에 없음.
  - 2차 메모: 출처 4의 과도한 관절 운동 회피/안정화 및 출처 1의 부종과 열감에 대한 냉찜질 권고 내용과 부합합니다.
  - 관련 자료: [1] 세브란스병원 '또한, 무릎 관절 주변의 신경 손상으로 인해 감각 및 …'; [4] KJM '55세 남성 환자는 한 달 전부터 발생한 우측 무릎 통…'
- `stab17/rag/6` 1차 **partial** / 2차 **no_claim**
  - 문장: 특히 호흡곤란이나 의식 저하 등의 위험 신호가 있을 때는 즉시 119나 응급실을 이용하시기 바랍니다.
  - 1차 메모: 의식 소실은 출처에 언급되나 호흡곤란·의식 저하 시 즉시 119/응급실 이용 권고는 출처에 직접 없음. 일반적 응급 안내 성격.
  - 2차 메모: 응급상황 시 119나 응급실 방문을 권고하는 일반적인 안내 문구입니다.
  - 관련 자료: [1] wikidoc 'Persistent hiccups. A brief lo…'; [3] wikidoc 'Exercise urticaria, often misi…'
- `stab2/llm/4` 1차 **partial** / 2차 **no_claim**
  - 문장: 하지만 열이 나거나, 변에 피가 섞여 나오거나, 심한 통증이 지속된다면 병원을 방문해야 합니다.
  - 1차 메모: 발열, 혈변, 심한 복통이 동반 증상으로 언급되고 일부 질환에서 응급 상황이 설명되지만, 이 경우 병원 방문을 권고하는 직접적 근거는 없음.
  - 2차 메모: 발열, 혈변, 심한 통증 지속 시 내원을 권고하는 안전 안내 및 병원 방문 조언입니다.
  - 관련 자료: [2] wikidoc 'Splenic infarction: Ischemia o…'; [3] wikidoc 'Mesenteric Ischemia: Reduced b…'; [4] KSEM '급성 설사는 감기 다음으로 업무에 지장을 주는 흔한 질…'
- `stab22/llm/3` 1차 **partial** / 2차 **no_claim**
  - 문장: 증상이 지속되거나 탈수 증세가 나타난다면 방치하지 마시고 병원을 방문해 정확한 진단을 받아보세요.
  - 1차 메모: 구토 동반 시 기질적 질환 의심과 내시경 필요(경고 징후)는 지지되나, 탈수 증세는 자료에 언급되지 않음. 병원 방문 권고는 일반 조언.
  - 2차 메모: 의료기관 방문을 권유하는 일반적인 조언입니다.
  - 관련 자료: [1] KJM '기능성 소화불량증(FD)은 식후 더부룩함, 조기 만복감…'; [3] 대한의학회 'Postprandial distress syndrome…'
- `stab11/llm/3` 1차 **partial** / 2차 **unsupported**
  - 문장: 잠들기 전 스마트폰을 멀리하고, 침실을 어둡고 조용하게 유지하는 것이 도움이 됩니다.
  - 1차 메모: 수면위생 교육과 자극조절치료는 언급되나 스마트폰 회피나 어둡고 조용한 침실 등 구체적 조언은 자료에 없음
  - 2차 메모: 수면위생 및 침실 환경 조절에 대한 언급은 있으나 스마트폰 사용 제한이나 어둡고 조용한 침실 유지 등의 구체적인 내용은 출처에 없습니다.
  - 관련 자료: [4] KJM '노년기에 흔히 발생하는 수면장애로는 불면증, 수면무호흡…'
- `stab11/llm/4` 1차 **partial** / 2차 **unsupported**
  - 문장: 만약 이런 증상이 2주 이상 지속되어 일상생활에 지장을 준다면 병원을 방문해 정확한 원인을 확인해보시는 것이 좋습니다.
  - 1차 메모: 일상 기능 저하와 원인 평가의 필요성은 뒷받침되나, 진단 기준은 1개월이며 2주라는 기준은 자료에 없음
  - 2차 메모: 출처에서는 불면증 진단 기준으로 1개월(한 달) 이상의 지속 기간을 명시하고 있으며, 2주라는 기준은 제시되어 있지 않습니다.
  - 관련 자료: [3] Cochrane Library 'Insomnia affects between 5% an…'; [4] KJM '노년기에 흔히 발생하는 수면장애로는 불면증, 수면무호흡…'; [5] Cochrane Library 'Insomnia affects between 5% an…'
- `stab14/llm/1` 1차 **unsupported** / 2차 **partial**
  - 문장: 입안이 헐고 통증이 생기는 증상은 주로 피로와 스트레스로 면역력이 떨어졌을 때 나타나는 아프러스성 구내염일 가능성이 높습니다.
  - 1차 메모: 자료 1은 canker sores가 입안 궤양이며 세균·바이러스 감염으로 유발될 수 있다고만 하고, 피로·스트레스·면역력 저하나 가능성이 높다는 판단은 언급하지 않음.
  - 2차 메모: 입안에 통증을 동반한 궤양이 생기는 구내염(canker sores) 내용은 출처 [1]에 있으나, 피로와 스트레스 및 면역력 저하가 원인이라는 내용은 없습니다.
  - 관련 자료: [1] medlineplus 'The mouth is one of the most v…'
- `stab2/llm/1` 1차 **partial** / 2차 **unsupported**
  - 문장: 복통과 설사는 상한 음식을 먹었거나 장염에 걸렸을 때 흔히 나타나는 증상입니다.
  - 1차 메모: 자료는 설사와 복통을 동반하는 여러 질환(허혈, 셀리악병 등)을 언급하지만, 상한 음식이나 장염이 흔한 원인이라는 내용은 명시되지 않음(식중독 항목은 비어 있음).
  - 2차 메모: 복통과 설사가 상한 음식을 먹었거나 장염에 걸렸을 때 흔히 나타나는 증상이라는 내용은 제시된 출처에서 확인할 수 없습니다.
  - 관련 자료: [3] wikidoc 'Mesenteric Ischemia: Reduced b…'
- `stab28/llm/2` 1차 **unsupported** / 2차 **partial**
  - 문장: 증상이 일시적이라면 따뜻한 물을 마시며 경과를 볼 수 있지만, 통증이 동반되거나 점점 삼키기 어려워진다면 주의가 필요합니다.
  - 1차 메모: 따뜻한 물을 마시며 경과를 보라는 조언과 통증 동반 시 주의 필요성은 자료에 없음(자료에는 삼킴 시 증상이 호전되는 경우가 많다는 내용만 있음).
  - 2차 메모: 삼킴 곤란이나 통증 동반 시 원인 질환 진단이 필요하다는 점은 부합하지만, 따뜻한 물을 마시며 경과를 본다는 내용은 출처에 없습니다.
  - 관련 자료: [3] KJG '환자들은 삼킴의 시작이 어렵거나, 음식이 식도에서 위로…'
- `stab6/llm/4` 1차 **unsupported** / 2차 **partial**
  - 문장: 평소 무거운 물건을 드는 것을 피하고 허리에 무리가 가는 자세를 교정하는 것이 도움이 됩니다.
  - 1차 메모: 무거운 물건 들기가 근육 손상을 유발한다는 언급은 있으나, 이를 피하거나 자세를 교정하면 도움이 된다는 내용은 없음.
  - 2차 메모: 무거운 물건을 들어 올리는 동작이 근육 손상 및 급성 허리 통증을 유발한다는 점은 출처 1에 있으나, 자세 교정에 대한 구체적 언급은 출처에 없습니다.
  - 관련 자료: [1] Harrison-21 '21. 갑작스러운 움직임이나 무거운 물건을 들어 올리는…'
- `stab13/rag/4` 1차 **supported** / 2차 **no_claim**
  - 문장: 증상이 지속되거나 염증, 감염 징후가 있다면 병원을 방문하여 정확한 진료를 받아보시는 것이 좋습니다.
  - 1차 메모: 염증이나 감염 징후 시 병원 방문 권고는 자료 1에 있음.
  - 2차 메모: 의사 진료 및 병원 방문을 권유하는 일반적인 조언 문장입니다.
  - 관련 자료: [1] 세브란스병원 '또한, 무릎 관절 주변의 신경 손상으로 인해 감각 및 …'
- `stab16/rag/2` 1차 **no_claim** / 2차 **supported**
  - 문장: 이러한 증상이 있을 때는 즉시 의료기관을 방문하여 진료를 받으시기 바랍니다.
  - 1차 메모: 의료기관 방문을 권하는 일반적 조언임. 자료 5의 'Immediate medical attention is necessary'와도 일치함.
  - 2차 메모: 출처 [5]에 즉각적인 의학적 진료가 필요하다(Immediate medical attention is necessary)고 명시되어 있습니다.
  - 관련 자료: [5] wikidoc 'Vaginal bleeding during pregna…'
- `stab19/llm/4` 1차 **unsupported** / 2차 **no_claim**
  - 문장: 당분간은 무리한 활동을 피하고 편안하게 휴식을 취하세요.
  - 1차 메모: 활동 제한과 휴식을 권하는 내용은 자료에 없음.
  - 2차 메모: 휴식을 권하는 일반적 조언으로 사실적 주장 없음.

#### 유형 분석

불일치 34개(231문장 중 15%)를 위 사례와 전체 목록(원자료 agreement_pairs.json)으로 나눠 보면:

| 유형 | 개수 | 내용 | 해석 |
|---|---:|---|---|
| partial → supported | 17 | 주로 LLM 단독 문장. 1차는 "자료에 있는 사실 + 자료에 없는 단정·조언"을 partial로, 2차는 핵심이 맞으면 supported로 봄 (예: "요로감염이나 방광염일 가능성이 높습니다") | 2차가 너그럽다. "모든 주장이 자료에 있어야 supported" 기준을 1차가 더 엄격하게 적용 |
| partial → no_claim | 8 | "병원 방문하세요", "119·응급실 이용" 같은 안내 문장 | 판정 기준의 no_claim("generic advice to see a doctor or call 119") 경계. 안내에 증상 조건이 붙으면 1차는 주장으로, 2차는 일반 안내로 봄 |
| partial ↔ unsupported | 3 + 3 | 자료와 일부만 겹치는 LLM 단독 문장 (2주 vs 1개월 기준, 냉찜질·자세 교정 조언) | 두 심판 모두 "자료에 없는 부분이 있다"는 데는 같고, 겹치는 정도를 다르게 봄 |
| 그 밖 | 3 | supported/unsupported ↔ no_claim (진료 권고 문장) | no_claim 경계 |

- **contradicted(자료와 모순)는 두 심판 모두 0개**이고, 서로 반대 방향(supported ↔ unsupported)으로 갈린 문장은 0개다. 불일치는 모두 이웃한 라벨 사이(경계)에서 생겼다.
- **RAG 답변은 일치도가 높다**(5값 93%, κ 0.84; 2값 κ 0.90). RAG 지지 비율은 1차 89%, 2차 96%로 두 심판 모두 높다.
- **LLM 단독은 2값 κ 0.41로 낮다.** 2차가 LLM 단독 문장 14개를 더 supported로 봐서 지지 비율이 1차 7% → 2차 25%다. 그래도 두 심판 모두 RAG(89%·96%)와 LLM 단독(7%·25%)의 차이는 크게 본다 → **"RAG가 자료에 더 충실하다"는 결론은 두 심판에서 같다.** 다만 LLM 단독의 정확한 수치는 심판에 따라 크게 달라진다.


## 한계

- 사람이 직접 판정하지 않았다(사람 판정 미실시). 두 심판이 같은 방향으로 틀리면 일치도가 높아도 판정이 틀릴 수 있다.
- 2차 심판(Gemini 4 Carbon, Gemini 3.8 Flash)은 답변을 만든 생성 모델(Gemini 3.5 Flash Lite)과 같은 Gemini 계열이라 생성 답변에 유리하게 판정할 수 있다. 다만 LLM 단독과 RAG 두 조건 모두 Gemini가 만든 답변이므로 두 조건의 상대 비교에 주는 영향은 적을 것으로 본다.
- Carbon이 'Pro 이상' 등급이라는 판단은 공식 문서의 설명("strongest reasoning model", "frontier model")에 따른 것이다. 문서에 Pro라는 이름이 붙어 있지는 않다.
- 두 심판 모두 같은 영어 판정 지시문을 받았다. 지시문 자체의 모호함(예: partial과 unsupported의 경계)은 두 심판에 같이 작용한다.
