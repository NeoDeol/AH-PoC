"""
AH-PoC  B. 생성 모듈

검색 결과(청크)를 근거로 Gemini가 답변을 생성한다.
근거가 부족하면 답변을 보류하고, LLM 단독 vs RAG 정답률을 비교한다.

사용법 (Colab):
    import generate
    generate.setup()                          # 가짜 검색으로 먼저 개발
    generate.setup(search_fn=search.search)   # A의 search.load() 이후 실제 검색으로 교체

    generate.answer("당뇨병 초기 증상은?")              # RAG
    generate.answer("당뇨병 초기 증상은?", mode="llm")  # LLM 단독

    # 챗봇 앞단: 의도 분류 + 후속 질문 재작성 (history는 최근 대화)
    generate.route("그럼 어떻게 해야 해?", history=[
        {"role": "user", "content": "당뇨병 초기 증상은?"},
        {"role": "assistant", "content": "다음, 다뇨, 다식이 대표적입니다 [1]."},
    ])  # → {"intent": "followup", "query": "당뇨병 초기에는 어떻게 관리해야 하나요?", "reply": ""}

    generate.evaluate("/content/data/validation_qa.jsonl", n=20,
                      out_path="/content/drive/MyDrive/AH-PoC/eval_b.jsonl")

반환 형식 (계획서 §6):
    answer() → {"answer", "sources", "insufficient", "reason", "top_score", "queries"}
    - reason : 보류 이유. None(답변함) | "not_answerable"(문헌으로 답할 수 없는 질문, 확장 NONE)
               | "low_score"(검색 점수가 MIN_SCORE 미만) | "no_evidence"(Gemini가 근거 부족 판단)

검색 흐름 (2026-11-30, A 평가 구성 hybrid_morph + Gemini 확장 반영):
    질문 → 검색어 확장(Gemini) ─ NONE → 보류 "not_answerable"
                             └ 원 질문 + ko + en 으로 검색 → 합친 상위 k개의 최고 코사인
                               < MIN_SCORE → 보류 "low_score" (하드 보류: 아주 낮을 때만)
                               ≥ MIN_SCORE → 답변 프롬프트에서 Gemini가 근거 부족이면 보류 "no_evidence"
    - sources: search() 결과 청크에 번호 "num"(1부터)과 "cited"(답변에서 인용됐는지)를 붙인 것
               C 역할이 이 청크로 evidence_type()을 계산하고 화면에 표시한다
"""

import hashlib
import json
import os
import random
import re
import threading
import time

import allergy
import factcheck
import multilang

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
MODEL = "gemini-3.5-flash-lite"
K = 5
MIN_SCORE = 0.50  # 하드 보류: 확장 검색어까지 합친 상위 k개의 최고 코사인이 이보다 낮으면 답변 보류
# (2026-12-02 확정. v2 흐름(확장 → 검색)에서 의학 질문(dev 100, 구어체 160)의 최고 코사인은 모두 0.55 이상이라
#  0.50 ±0.05에 걸친 의학 질문이 없어 표현을 바꿔도 판정이 뒤집히지 않는다. 0.60이면 답할 수 있는 질문이 dev 5% 보류.
#  아주 낮은 경우만 여기서 거르고, 무관 질문은 확장 NONE과 답변 프롬프트(SYS_RAG 규칙 3)의 근거 부족 판단이 맡는다.
#  근거: A eval-v2 report_gate_sweep.md)
TIMEOUT_MS = int(
    os.environ.get("GEMINI_TIMEOUT_MS", "30000")
)  # Gemini 호출 1회 제한 시간 (계획서 30초)
SLEEP = 4  # 평가 시 호출 간격(초). 무료 한도(분당 호출 수)에 걸리면 늘린다
INSUFFICIENT = "제공된 자료에서 확인할 수 없습니다."
EXPAND_QUERY = True  # answer()에서 질문을 한국어·영어 검색어로 바꿔 함께 검색 (원천 문서 66%가 영문)
# False이거나 확장 호출이 실패(무료 한도 초과 등)하면 원 질문으로만 검색한다 (dev nDCG@5 0.62 → 0.39)

# 보류 응답 문구 (종류별)
MSG_NOT_ANSWERABLE = (  # A. 의료 관련이지만 문헌으로 답할 수 없음 (확장 NONE)
    "진료비·예약·보험 같은 내용은 의학 문헌으로 답할 수 없어요. "
    "병원이나 보험사에 직접 문의하시는 것이 정확합니다."
)
MSG_NO_EVIDENCE = (  # B. 의학 질문인데 근거 부족 (점수 또는 Gemini 판단)
    "관련 의학 문헌을 충분히 찾지 못해 답변을 드리기 어렵습니다. "
    "증상이 계속되면 진료를 받아 보세요."
)

SYS_RAG = f"""당신은 일반인에게 의학 정보를 설명하는 도우미입니다.
규칙:
1. 아래 [자료]에 있는 내용만 근거로 답합니다. 자료에 없는 내용은 추측하지 않습니다.
2. 근거로 쓴 문장 끝에 자료 번호를 [1], [2]처럼 붙입니다.
3. 자료로 답할 수 있는 내용이 있으면 첫 문장에서 그 답부터 말합니다. "확인할 수 없습니다"로 시작하지 않습니다.
   질문과 똑같은 사례나 문장이 없어도, 자료에 나온 특징·검사·치료가 질문과 맞으면 그 내용으로 답합니다.
   환자 사례를 주고 진단을 물으면, 자료로 뒷받침되는 병을 "~일 수 있습니다"처럼 가능성으로 제시합니다.
   자료가 질문의 일부에만 해당하면 그 부분만 답하고, 확인되지 않는 부분은 마지막에 한 번만 짧게 밝힙니다.
   질문이 묻는 것(증상, 원인, 치료 등)에 자료가 답하지 않으면 다른 내용으로 대신 채우지 않습니다.
   자료로 답할 수 있는 내용이 전혀 없으면 다른 말 없이 정확히 "{INSUFFICIENT}"라고 답합니다.
4. 사용자가 증상을 말하면 특정 병으로 단정하지 않습니다. 자료에 나온 원인을 "~일 수 있습니다"처럼 가능성으로 설명하고,
   병명 하나만 있는 것처럼 말하지 않습니다.
5. 자료에 위험 신호(예: 호흡곤란, 의식 저하)가 나오면 그런 증상이 있을 때는 즉시 119나 응급실을 이용하라고 안내합니다.
6. 진단을 내리거나 약 용량을 처방하지 않고, 필요하면 진료를 권합니다.
   사용자가 약물 알레르기나 과민 반응이 있다고 말하면, 그 약과 같은 계열의 약은 피해야 한다고 첫 문장에서 알립니다.
   자료에 치료제로 나와 있어도 같은 계열이면(예: 설파제 과민 반응과 TMP-SMX) 선택지로 소개하지 않습니다.
   약을 쓰기 전에 의사나 약사에게 알레르기를 꼭 알리라고 안내합니다.
   이 안전 안내는 자료에 없어도 하고 자료 번호를 붙이지 않습니다. 약 이름은 사용자가 말한 이름과 자료에 나온 이름만 씁니다.
7. 영문 자료도 한국어로 풀어서 설명합니다.
8. 질문과 직접 관련 없는 자료 내용은 답에 넣지 않습니다.
9. 5문장 이내로 쉽게 답합니다."""

# 증례 일반화 방지 (2026-12-12 최종 수정 1단계). CASE_AWARE가 True면 SYS_RAG 끝에 붙고,
# _format_chunks가 자료 머리에 근거 유형을 적는다 (예: "[2] (출처: KJM · 증례 보고)").
# 위 1~9번 규칙과 응급 규칙(10번)·언어 규칙의 문구는 바꾸지 않는다 (번호를 매기지 않은 별도 묶음).
SYS_CASE_RULE = """
[근거 유형] 각 자료 머리의 출처 옆에 근거 유형(예: 가이드라인, 교과서, 학술지 원저, 증례 보고)이 적혀 있습니다.
- "증례 보고" 자료에서 나온 내용은 "~한 사례가 보고되었습니다"처럼 개별 사례로만 서술합니다.
- 증례 보고만으로 일반적인 경향, 빈도, 원인을 말하지 않습니다.
- 증례 보고가 아닌 자료로 확인되는 내용이 없어 증례 보고만으로 답할 때는, 일반적인 근거가 부족하다는 점을 함께 밝힙니다.
- 근거 유형 표시는 답변에 옮겨 적지 않습니다. 자료 번호 [1], [2]만 붙입니다."""

# False로 두면 수정 전(근거 유형 표시·증례 규칙 없음)과 같다. 수정 전후 비교·되돌리기용
CASE_AWARE = True

# 개인 검사 수치의 정상·비정상 확정 금지 (연구계획서 2절). 모든 답변에 붙는다.
SYS_LAB_RULE = """
[검사 수치] 사용자가 자신의 검사 수치(예: 혈압, 혈당, 간 수치)를 말하더라도 그 수치를 판정하지 않습니다.
- 그 수치가 정상인지 비정상인지, 높은지 낮은지, 어떤 병에 해당하는지 확정하지 않습니다. "정상입니다", "당뇨병 수치입니다"처럼 쓰지 않습니다.
- 자료에 나온 기준값, 임상적 특징, 검사 사례는 "자료에서는 ~를 기준으로 설명합니다"처럼 참고 정보로만 소개합니다.
- 개인 수치의 해석은 의료진에게 확인하도록 안내합니다."""

# 답변의 수치·약물명을 인용한 원문과 대조해, 맞지 않는 문장은 내보내지 않는다 (연구계획서 3절, factcheck.py). False면 끔
FACT_CHECK = True
ALLERGY_CHECK = True  # 사용자가 알레르기가 있다고 한 약과 같은 계열을 소개한 문장을 뺀다 (allergy.py)

# 응급 의심 질문(answer(emergency=True))일 때만 SYS_RAG 뒤에 붙는 규칙
SYS_EMERGENCY_RULE = """
10. 사용자의 증상은 응급일 수 있습니다. "경과를 지켜보세요", "지켜봐도 됩니다", "집에서 쉬세요"처럼 대기·관찰을 권하는 표현과 응급이 아니라는 단정은 쓰지 않고, 즉시 119 또는 응급실 이용을 권합니다."""

# 다국어(2026-12-12): 질문 언어가 한국어가 아닐 때만 SYS_RAG(+응급 규칙) 뒤에 붙는다. 한국어 질문의 프롬프트는 바뀌지 않는다.
#   - 7번 규칙(한국어로 풀어 설명)보다 우선해 사용자 언어로 답하게 한다.
#   - 수치·약물명·병명은 자료 원문 표기(한국어 또는 영어)를 괄호로 함께 적는다 (계획서 다국어 요구사항).
#   - 근거 부족 보류 문구는 언어와 관계없이 한국어 INSUFFICIENT 그대로 내게 한다 (is_insufficient()가 이 문구로 보류를 판정).
SYS_LANG_RULE = """
[답변 언어] 이 규칙은 위 7번 규칙보다 우선합니다.
- 답변은 {lang_name}로 씁니다. 한국어·영어 자료도 {lang_name}로 풀어서 설명합니다.
- 의학 용어는 {lang_name}의 표준 의학 용어로 씁니다. 약물은 상품명이 아니라 성분명으로 씁니다.
- 옮기면서 자료에 없는 뜻을 더하거나 자료의 뜻을 빼지 않습니다.
- 원문 표기 병기는 약물명, 수치(검사 수치·용량·비율·기간 등), 병명에만 합니다: {lang_name}로 쓰고 자료 원문의 표기를 괄호 안에 함께 적습니다.
  예: 二甲双胍 (메트포르민 / metformin), HbA1c 6.5% 이상 (≥6.5%)
- 증상명·부작용명(예: 설사, 구토, 두통, 가려움증)과 그 밖의 일반 용어는 {lang_name}로만 쓰고 괄호를 붙이지 않습니다.
  잘못된 예: nausea (오심), 腹泻 (diarrhoea). 올바른 예: nausea, 腹泻
  같은 약물명·병명을 다시 쓸 때는 괄호를 붙이지 않습니다. 괄호 병기는 답변 전체에서 5개 이하로 합니다.
- 자료 번호 [1], [2] 표기는 그대로 씁니다.
- 자료로 답할 수 있는 내용이 전혀 없을 때는 언어와 관계없이 다른 말 없이 정확히 "{insufficient}"라고만 답합니다 (번역하지 않습니다)."""

# 다국어 라우터: smalltalk 답(reply)만 사용자 언어로. query(검색·진료과 추천용 재작성)는 기존처럼 한국어로 둔다
SYS_ROUTE_LANG = "\n\n추가 규칙: 사용자의 언어는 {lang_name}입니다. smalltalk 의 reply 는 {lang_name}로 씁니다."

# 평가 보완(2026-12-12): 다른 언어 답변의 언어 검사·재생성 (multilang.guard). 한국어 답변은 검사하지 않는다.
#   생성 프롬프트(SYS_*)는 그대로 두고, 검사에 걸린 답변만 같은 자료로 한 번 다시 만든다.
#   아래 추가 지시는 재생성 호출에만 시스템 프롬프트 끝에 붙는다 (SYS_ 이름이 아니라 프롬프트 해시에 들어가지 않는다).
LANG_GUARD = True  # False면 검사·재생성을 하지 않는다 (수정 전과 같음)
LANG_RETRY_NOTE = """

[다시 쓰기] 이전 답변에 {lang_name}가 아닌 문장이나 한글 낱말이 섞였습니다. 답변 전체를 {lang_name}로만 씁니다. 한글은 약물명·수치·병명의 괄호 병기 안에서만 씁니다."""
_lang_state = threading.local()

SYS_LLM = """당신은 일반인에게 의학 정보를 설명하는 도우미입니다.
진단을 내리거나 약 용량을 처방하지 않고, 필요하면 진료를 권합니다.
5문장 이내로 쉽게 답합니다."""

EXPAND_NONE = "NONE"  # 확장 프롬프트가 '문헌으로 답할 수 없는 질문'일 때 내는 값
SYS_QUERY = """사용자의 건강 질문을 의학 문헌 검색용 검색어로 바꿉니다.

출력 형식 (다른 말 없이 아래 두 줄만):
ko: 핵심 의학 용어 위주의 한국어 검색어
en: 같은 내용의 영어 검색어

규칙:
1. 구어체는 의학 용어로 바꿉니다. (예: "열이 나요" → "발열", "머리가 아프고 어지러워요" → "두통 어지럼증")
2. 질문에 없는 병명을 추측해서 넣지 않습니다.
3. 질문의 핵심이 아래와 같아 의학 문헌으로 답할 수 없을 때만, 검색어를 만들지 말고 정확히 NONE 한 단어만 출력합니다.
   - 병원·의사 추천, 예약, 대기 시간
   - 진료비, 수술·시술 비용
   - 보험 가입·청구·보장 범위
   - 반려동물(개, 고양이 등)의 건강
   - 의학·건강과 무관한 질문
4. 보험·비용·병원 이야기가 섞여 있어도 사람의 증상·질병·치료를 묻는 부분이 있으면 NONE이 아닙니다.
   그 부분만으로 검색어를 만들고, 보험·비용·병원 이름 같은 단어는 검색어에 넣지 않습니다.
   (예: "보험 처리가 될지 모르겠는데 무릎이 붓고 아파요" → ko: 무릎 부종 통증 / en: knee swelling pain)
5. 아래는 의학 문헌으로 답할 수 있는 질문이므로 짧거나 구어체여도 반드시 검색어를 만듭니다.
   - 사람의 증상·질병·검사·치료
   - 약의 주성분·효능·부작용·상호작용
   - 간호·투약·환자 관찰처럼 의료 현장의 실무"""

# 확장 결과가 검색어가 아니라 거부·설명 문구인 경우를 걸러 낸다 (이런 문구가 검색어로 쓰이면 검색이 망가진다)
_REFUSAL = re.compile(
    r"죄송|할 수 없|드릴 수 없|어렵습니다|없습니다|않습니다|입니다\.?$|해 주세요|하세요"
    r"|\bNONE\b|\bN/A\b|\bsorry\b|\bI (cannot|can't|am unable|am not able)\b|\bI'm (unable|not able|sorry)\b"
    r"|\bas an ai\b|not (a )?medical (question|query)",
    # ("cannot sleep" 같은 정상 영어 검색어는 거르지 않도록 1인칭 거부 표현만 잡는다)
    re.IGNORECASE,
)
_EXPAND_MAX_CHARS = 200  # 검색어가 이보다 길면 설명문으로 보고 버린다

MSG_OFF_TOPIC = "저는 의학·건강 관련 질문만 도와드릴 수 있어요. 증상이나 질병, 치료에 대해 물어봐 주세요."
MSG_SMALLTALK = "안녕하세요! 궁금한 증상이나 질병, 건강 정보에 대해 물어봐 주세요."
INTENTS = ("smalltalk", "medical", "followup", "off_topic")
HISTORY_TURNS = 6  # 분류에 넘기는 최근 메시지 수 (사용자+도우미 합쳐서, 3턴)

SYS_ROUTE = """당신은 의학 정보 챗봇의 앞단에서 사용자 입력을 분류하는 라우터입니다.
[이전 대화]와 [현재 입력]을 보고 현재 입력을 아래 4가지 중 하나로 분류합니다.

- smalltalk : 인사, 감사, 작별, 챗봇에 대한 짧은 잡담 (예: "안녕", "고마워", "넌 누구야?")
- medical   : 그 자체로 이해되는 의학·건강 질문이나 증상 호소 (예: "당뇨병 초기 증상은?", "머리가 아프고 열이 나")
- followup  : 이전 대화를 봐야 뜻이 통하는 후속 질문 (예: "그럼 어떻게 해야 해?", "그게 무슨 뜻이야?", "아이도 그래?")
- off_topic : 의학·건강과 무관한 요청 (예: "비트코인 시세", "파이썬 코드 짜줘", "오늘 날씨")

규칙:
1. 증상·통증·몸 상태를 말하면 짧거나 구어체여도 medical입니다 (예: "배 아파", "어지러워").
2. 인사와 의학 질문이 섞이면 의학 쪽으로 분류합니다 (예: "고마워, 그럼 두통은?" → followup 또는 medical).
3. "그거", "그럼", "그게" 같은 지시어가 이전 대화의 의학 주제를 가리키면 followup입니다.
   이전 대화가 없거나 가리키는 대상이 없으면 medical로 분류하고 입력을 그대로 둡니다.
4. 애매하면 medical로 분류합니다.

query 작성:
- medical  : 현재 입력을 그대로 씁니다.
- followup : 이전 대화를 반영해, 대화 없이도 이해되는 독립된 한국어 질문 한 문장으로 다시 씁니다.
             이전 대화에 나온 병명·증상은 넣되, 대화에 없는 병명을 추측해서 넣지 않습니다.
             (예: 이전에 당뇨병 초기 증상을 이야기했고 "그럼 어떻게 해야 해?" → "당뇨병 초기에는 어떻게 관리해야 하나요?")
- smalltalk, off_topic : 빈 문자열.

reply 작성:
- smalltalk : 한국어로 1~2문장의 짧고 친근한 응답. 의학 정보는 넣지 않고, 건강 관련 질문을 하도록 안내합니다.
- 나머지    : 빈 문자열.

JSON으로만 답합니다: {"intent": "...", "query": "...", "reply": "..."}"""

SYS_MCQ = """다음은 의학 객관식 문제입니다. [자료]가 주어지면 참고하되, 최종 판단은 스스로 합니다.
설명 없이 마지막 줄에 "정답: 번호" 형식으로만 답합니다."""

# ---------------------------------------------------------------------------
# 전역 상태
# ---------------------------------------------------------------------------
_client = None
_search_fn = None
_search_kind = (
    "fake"  # "real" | "fake" — 평가 결과에 기록해 가짜 검색 결과가 섞이지 않게 한다
)


def _log(msg):
    """stdout 로그 (Colab에서는 stdout이 곧 로그).
    #6 원칙 "입력 내용은 저장하지 않는다": 질문·검색어·답변 원문과 예외 메시지(입력이 섞일 수 있음)는 넣지 않는다.
    질문에서 파생된 텍스트는 길이만, 오류는 _err_label()(예외 종류 + HTTP 상태 코드)만 남긴다."""
    print(f"[generate] {msg}", flush=True)


def _err_label(exc):
    """예외 → "ClientError 429" 처럼 예외 종류와 HTTP 상태 코드만 (메시지 본문은 쓰지 않는다)."""
    code = getattr(exc, "code", None)
    if not isinstance(code, int):
        code = getattr(exc, "status_code", None)
    if not isinstance(code, int):
        m = re.match(r"\s*(\d{3})\b", str(exc))  # "429 RESOURCE_EXHAUSTED ..." 형태의 앞 숫자만
        code = int(m.group(1)) if m else None
    return type(exc).__name__ + (f" {code}" if code else "")


def _quota_kind(exc):
    """429 한도 초과의 종류: "credit"(선결제 잔액 소진) | "day"(PerDay) | "minute"(PerMinute) | "other" | None.
    scripts/gemini_usage.quota_kind 와 같은 규칙 (서비스 모듈이 scripts를 import하지 않도록 따로 둔다).
    예외 메시지는 판정에만 쓰고 출력하지 않는다."""
    msg = str(exc)
    low = msg.lower()
    if "prepayment" in low and "depleted" in low:
        return "credit"
    if "RESOURCE_EXHAUSTED" not in msg and "429" not in msg[:12]:
        return None
    if "PerDay" in msg:
        return "day"
    if "PerMinute" in msg:
        return "minute"
    return "other"


def _fake_search(question, k=5):
    """A의 search()가 준비되기 전 개발용. 반환 형식만 실제와 같다."""
    fake = [
        {
            "text": "당뇨병의 대표적인 초기 증상은 다음(多飮), 다뇨(多尿), 다식(多食)이며, "
            "체중 감소와 피로감이 동반될 수 있습니다.",
            "src": "대한의학회",
            "lang": "ko",
            "score": 0.71,
            "c_id": "fake_1",
            "ds": "esstl",
        },
        {
            "text": "Common symptoms of type 2 diabetes include increased thirst, frequent "
            "urination, blurred vision and slow-healing sores.",
            "src": "medlineplus",
            "lang": "en",
            "score": 0.66,
            "c_id": "fake_2",
            "ds": "prof",
        },
        {
            "text": "고혈압 환자는 하루 소금 섭취를 6g 이하로 제한하는 것이 권장됩니다.",
            "src": "guide_kr",
            "lang": "ko",
            "score": 0.40,
            "c_id": "fake_3",
            "ds": "esstl",
        },
    ]
    return fake[:k]


def setup(api_key=None, search_fn=None, model=None):
    """
    api_key   : 생략하면 환경변수 → Colab Secrets 순으로 GEMINI_API_KEY를 찾음
                (VS Code에서 Colab을 쓰면 Secrets를 읽을 수 없으므로 환경변수나 직접 전달)
    search_fn : search.search 를 넘기면 실제 검색, 생략하면 가짜 검색
    """
    global _client, _search_fn, _search_kind, MODEL
    from google import genai
    from google.genai import types

    if api_key is None:
        api_key = os.environ.get("GEMINI_API_KEY")
    if api_key is None:
        from google.colab import userdata  # Secrets는 선택 사항

        api_key = userdata.get("GEMINI_API_KEY")
    _client = genai.Client(
        api_key=api_key, http_options=types.HttpOptions(timeout=TIMEOUT_MS)
    )
    _search_fn = search_fn or _fake_search
    _search_kind = "real" if search_fn else "fake"
    if model:
        MODEL = model
    _log(
        f"모델 {MODEL}, 검색 {'실제' if search_fn else '가짜'}, 제한 시간 {TIMEOUT_MS / 1000:.0f}초"
    )
    if not search_fn:
        _log(
            "※ 가짜 검색입니다. RAG 평가 전에 setup(search_fn=search.search)로 바꾸세요"
        )


# ---------------------------------------------------------------------------
# Gemini 호출 (429 한도 초과 / 503 과부하 / 시간 초과 시 재시도)
# ---------------------------------------------------------------------------
def _call(prompt, system, retries=3, json_mode=False):
    from google.genai import types

    cfg = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0,
        response_mime_type="application/json" if json_mode else None,
    )
    for i in range(retries):
        try:
            r = _client.models.generate_content(
                model=MODEL, contents=prompt, config=cfg
            )
            return (r.text or "").strip()
        except Exception as e:
            msg = str(e)
            # 하루 한도(PerDay)·선결제 잔액 소진은 재시도해도 소용없고 한도·응답 시간만 쓴다 → 바로 실패
            # (분당 한도 PerMinute와 5xx·시간 초과는 아래에서 그대로 재시도)
            kind = _quota_kind(e)
            if kind in ("day", "credit"):
                why = "하루 한도 소진" if kind == "day" else "선결제 잔액 소진"
                _log(f"호출 실패 ({_err_label(e)}, {why}) → 재시도 없이 중단")
                raise
            retry = any(
                c in msg
                for c in (
                    "429",
                    "500",
                    "503",
                    "RESOURCE_EXHAUSTED",
                    "UNAVAILABLE",
                    "timeout",
                    "timed out",
                    "Timeout",
                )
            )
            if not retry or i == retries - 1:
                raise
            wait = 5 * 2**i
            _log(f"호출 실패 ({_err_label(e)}) → {wait}초 후 재시도")
            time.sleep(wait)


def _evidence_label(chunk):
    """청크의 근거 유형 이름 (backend.evidence와 같은 판정). 증례 라벨 파일이 없으면 학술지는 '학술지 원저'.
    backend 패키지를 쓸 수 없는 환경(이 파일만 복사한 경우 등)에서도 오류 없이 동작하게 한다."""
    try:
        from backend.evidence import evidence_label

        return evidence_label(chunk)[1]
    except Exception:  # noqa: BLE001 — 표시용이므로 판정 실패가 답변을 막지 않게
        return "학술지 원저" if chunk.get("src") in ("KJM", "KJG", "KSEM", "PEMJ", "CPHO") else "일반 의료정보"


def _format_chunks(chunks, max_chars=1500, with_type=None):
    """[자료] 목록. with_type(기본: CASE_AWARE)이면 출처 옆에 근거 유형을 적는다: "[2] (출처: KJM · 증례 보고)" """
    if with_type is None:
        with_type = CASE_AWARE

    def head(c):
        src = c.get("src", "")
        return f"출처: {src} · {_evidence_label(c)}" if with_type else f"출처: {src}"

    return "\n\n".join(
        f"[{n}] ({head(c)})\n{c['text'][:max_chars]}"
        for n, c in enumerate(chunks, 1)
    )


def rag_system(emergency=False, lang_rule=""):
    """답변 시스템 프롬프트: SYS_RAG (+ 증례 규칙) + 검사 수치 규칙 (+ 응급 규칙) (+ 언어 규칙)"""
    return (SYS_RAG + (SYS_CASE_RULE if CASE_AWARE else "") + SYS_LAB_RULE
            + (SYS_EMERGENCY_RULE if emergency else "") + lang_rule)


# ---------------------------------------------------------------------------
# 검색어 확장: 질문 → 한국어 의학 용어 검색어 + 영어 검색어
# ---------------------------------------------------------------------------
def parse_expansion(raw, question):
    """확장 프롬프트 출력 → [원 질문, ko, en] | [] (NONE) | None (형식 오류·거부 문구뿐)

    eval_search.py의 expand-gen도 이 함수로 파싱해야 서비스와 같은 결과가 된다.
    """
    text = (raw or "").strip().strip("`").strip()
    if re.fullmatch(r"NONE\.?", text, re.IGNORECASE) or re.match(r"NONE\b", text):
        return []
    found = {}
    for line in text.splitlines():
        m = re.match(r"\s*[-*]?\s*\"?(ko|en)\"?\s*[:：]\s*(.+)$", line, re.IGNORECASE)
        if m:
            found.setdefault(m.group(1).lower(), m.group(2))
    if not found and "{" in text:  # 모델이 습관적으로 JSON을 낸 경우
        try:
            d = json.loads(text[text.find("{") : text.rfind("}") + 1])
            found = {k: str(d.get(k) or "") for k in ("ko", "en")}
        except Exception:
            pass
    queries = [question]
    for key in ("ko", "en"):
        q = str(found.get(key) or "").strip().strip('",').strip()
        if not q or q.upper() == EXPAND_NONE:
            continue
        if len(q) > _EXPAND_MAX_CHARS or _REFUSAL.search(q):
            _log(f"확장 검색어에서 거부·설명 문구 제외 (len={len(q)})")
            continue
        if q not in queries:
            queries.append(q)
    if len(queries) == 1:
        # ko/en이 모두 NONE이면 NONE으로, 그 밖에(형식 오류·거부 문구뿐)는 실패로 본다
        if found and all(str(v).strip().upper() == EXPAND_NONE for v in found.values()):
            return []
        return None
    return queries


# 검색어 확장 결과 캐시 (다국어 2026-12-12: 확장이 곧 질의 번역(→ ko/en)이므로 같은 질문의 반복 호출을 줄인다)
#   - 기본 0(끔): 평가 스크립트·테스트는 기존과 같다. 서버는 backend.app.init()이 HISTORY_TTL(30분)로 켠다.
#   - 메모리에만 두고, 키는 질문의 SHA-256, 값은 확장 검색어(ko/en)뿐이다 (질문 원문은 저장하지 않는다).
#     확장 검색어도 질문에서 나온 것이므로 보관 기간은 대화 기억(HISTORY_TTL)을 넘기지 않는다.
#   - 성공한 확장(검색어 또는 NONE)만 저장한다. 실패(원 질문만)는 저장하지 않아 다음 호출에서 다시 시도한다.
EXPAND_CACHE_TTL = 0  # 초
EXPAND_CACHE_MAX = 256
_expand_cache = {}  # sha256 → (저장 시각, [ko, en] 또는 [] (NONE))
_expand_lock = threading.Lock()


def _cache_key(question):
    return hashlib.sha256(question.encode("utf-8")).hexdigest()


def _cache_get(question):
    if EXPAND_CACHE_TTL <= 0:
        return None
    now = time.monotonic()
    with _expand_lock:
        for k in [k for k, (t, _) in _expand_cache.items() if now - t > EXPAND_CACHE_TTL]:
            del _expand_cache[k]
        hit = _expand_cache.get(_cache_key(question))
    return None if hit is None else list(hit[1])


def _cache_put(question, queries):
    if EXPAND_CACHE_TTL <= 0:
        return
    with _expand_lock:
        _expand_cache[_cache_key(question)] = (time.monotonic(), [q for q in queries if q != question])
        while len(_expand_cache) > EXPAND_CACHE_MAX:
            del _expand_cache[min(_expand_cache, key=lambda k: _expand_cache[k][0])]


def expand_query(question):
    """→ [원 질문, ko, en] (중복·빈 값·거부 문구 제외)
       []          : 문헌으로 답할 수 없는 질문 (확장 프롬프트가 NONE) → answer()가 "not_answerable"로 보류
       [원 질문]    : 확장 실패 (한도 초과·형식 오류 등) → 원 질문으로만 검색 (답변은 계속 진행)
    질문이 영어·중국어·일본어여도 확장 결과는 ko/en 검색어다 (= 질의 번역). 실패하면 원 질문으로 계속한다.
    """
    cached = _cache_get(question)
    if cached is not None:
        return [question] + cached if cached else []
    try:
        raw = _call(question, SYS_QUERY, retries=1)  # JSON 출력 모드 해제 (NONE 한 단어를 낼 수 있게)
    except Exception as e:
        _log(f"검색어 확장 실패 → 원 질문만 사용 ({_err_label(e)})")
        return [question]
    queries = parse_expansion(raw, question)
    if queries is None:
        _log(f"검색어 확장 결과를 쓸 수 없음 → 원 질문만 사용 (len={len(raw or '')})")
        return [question]
    if not queries:
        _log("검색어 확장 NONE → 문헌으로 답할 수 없는 질문")
    _cache_put(question, queries)
    return queries


# 원 질문이 BM25 토크나이저가 다루지 않는 언어(중국어·일본어)이면 BM25를 생략하고 dense(BGE-M3 교차 언어)로만 검색한다.
# (tokenizer.py는 라틴·한글 구간만 토큰으로 만든다 → 중국어·일본어 질문의 BM25는 "COVID-19" 같은 라틴 조각 몇 개만으로
#  검색하게 되어 RRF에 잡음만 더한다.) 확장 검색어(ko/en)는 기존처럼 hybrid로 검색한다.
DENSE_ONLY_NON_BM25 = True


def _search_one(q, k, dense_only):
    if dense_only:
        try:
            return _search_fn(q, k=k, mode="dense")
        except TypeError:  # mode 인자를 받지 않는 검색 함수(가짜 검색·테스트용)
            pass
    return _search_fn(q, k=k)


def _retrieve(question, k=K, lang=None):
    """→ (청크 k개, 합친 상위 k개의 최고 코사인, 사용한 검색어들)

    순서: 확장 → 검색 → (answer()에서) 보류 판정.
    예전에는 원 질문 점수로 먼저 보류를 정하고 통과한 질문만 확장해, 구어체 증상 질문이 확장 기회를 못 얻었다.
    검색어마다 search를 돌려 합치고, 같은 청크는 가장 높은 점수를 남긴 뒤 점수순으로 k개를 고른다.
    (A의 평가 구성 gen_expandfirst_morph와 같은 방식)
    확장이 NONE이면 검색하지 않고 ([], 0.0, []) 를 돌려준다.

    ※ 리랭커를 도입하면 마지막의 코사인 재정렬이 리랭커 순서를 덮어쓰므로 정렬 방식을 바꿔야 한다.
    """
    queries = expand_query(question) if EXPAND_QUERY else [question]
    if not queries:  # NONE
        return [], 0.0, []
    qlang = lang or multilang.detect(question).lang  # lang: 검색할 질문 문장의 언어 (보통 생략 → 감지)
    dense_orig = DENSE_ONLY_NON_BM25 and qlang not in multilang.BM25_LANGS
    merged = {}
    for q in queries:
        for c in _search_one(q, k, dense_orig and q == question):
            key = c.get("id", c["c_id"])
            if key not in merged or c["score"] > merged[key]["score"]:
                merged[key] = dict(c, query=q)
    best = sorted(
        merged.values(), key=lambda c: (-c["score"], str(c.get("id", c["c_id"])))
    )[:k]
    top = max((c["score"] for c in best), default=0.0)
    return best, top, queries


# ---------------------------------------------------------------------------
# 의도 분류 + 후속 질문 재작성 (라우터)
# ---------------------------------------------------------------------------
def _format_history(history, max_chars=500):
    """[{"role": "user"|"assistant", "content": str}, ...] → 프롬프트용 문자열 (최근 HISTORY_TURNS개)"""
    lines = []
    for h in (history or [])[-HISTORY_TURNS:]:
        role = "사용자" if h.get("role") == "user" else "도우미"
        text = re.sub(r"\s+", " ", str(h.get("content") or "")).strip()
        if text:
            lines.append(f"{role}: {text[:max_chars]}")
    return "\n".join(lines)


def route(message, history=None, lang=None):
    """사용자 입력을 분류하고, 후속 질문이면 독립된 질문으로 다시 쓴다.
    lang: 사용자 언어 (None·"ko"면 기존과 같다). 다른 언어면 smalltalk 답과 고정 문구를 그 언어로 낸다.

    history: 최근 대화 [{"role": "user"|"assistant", "content": "..."}] (오래된 것 → 최근 순)
    → {"intent", "query", "reply"} (+ 분류에 실패했으면 "fallback": True)
       intent: "smalltalk" | "medical" | "followup" | "off_topic"
       query : 검색·진료과 추천에 쓸 독립된 질문 (medical/followup만. 나머지는 "")
       reply : smalltalk / off_topic 일 때 화면에 보낼 짧은 응답
    분류에 실패하면 medical + 원 입력에 fallback=True를 붙여 돌려준다 (예전 흐름과 같아짐).
    app.chat()은 fallback이면서 확장이 NONE(보류 상황 A)이면 무관 질문이었을 수 있어 진료과 추천을 숨긴다.
    """
    if _client is None:
        raise RuntimeError("먼저 generate.setup()을 실행하세요")

    fallback = {"intent": "medical", "query": message, "reply": "", "fallback": True}
    hist = _format_history(history)
    prompt = f"[이전 대화]\n{hist or '(없음)'}\n\n[현재 입력]\n{message}"
    lang = multilang.normalize(lang) or multilang.DEFAULT
    system = SYS_ROUTE if lang == multilang.DEFAULT else SYS_ROUTE + SYS_ROUTE_LANG.format(
        lang_name=multilang.prompt_name(lang))
    try:
        raw = _call(prompt, system, retries=2, json_mode=True)
        d = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except Exception as e:
        _log(f"의도 분류 실패 → 의학 질문으로 처리 ({_err_label(e)})")
        return fallback

    intent = str(d.get("intent") or "").strip().lower()
    if intent not in INTENTS:
        _log(f"의도 분류 결과를 알 수 없음 → 의학 질문으로 처리 (len={len(intent)})")
        return fallback
    query = str(d.get("query") or "").strip()
    reply = str(d.get("reply") or "").strip()

    if intent == "followup" and not hist:  # 이전 대화가 없으면 재작성할 근거가 없다
        intent = "medical"
    if intent == "medical":
        query = message
    elif intent == "followup":
        query = query or message
    elif intent == "smalltalk":
        query, reply = "", reply or (MSG_SMALLTALK if lang == multilang.DEFAULT else multilang.msg("route.smalltalk", lang))
    else:  # off_topic: 문구는 고정 (모델이 무관한 질문에 답해 버리지 않도록)
        query, reply = "", (MSG_OFF_TOPIC if lang == multilang.DEFAULT else multilang.msg("route.off_topic", lang))
    return {"intent": intent, "query": query, "reply": reply}


# ---------------------------------------------------------------------------
# 답변 생성
# ---------------------------------------------------------------------------
_CITATION = re.compile(r"\s*\[\d[\d,\s\-–~]*\](?:\s*,(?=\s*\[\d))?")
# "제공된 자료에서 …에 관한 내용을 확인할 수 없습니다"처럼 자료에 답이 없다고만 하는 문장.
# 연구 결과("자료에 따르면 … 차이는 확인되지 않았습니다")와 헷갈리지 않게 문장의 시작과 끝을 모두 본다.
_NO_ANSWER = re.compile(
    r"(?:(?:제공된|제시된|주어진)\s*)?자료(?:에서는?|에는?|로는?|만으로는?)\s.*"
    r"(?:(?:확인할|찾을|답할|답변할|알)\s*수\s*없습니다"
    r"|(?:내용|정보|설명|언급)[이은가는]?\s*(?:없습니다|(?:확인되지|포함되어 있지|나와 있지)\s*않습니다))"
)
_PARTIAL = re.compile(r"(?:지만|으나|는데|며|고),?\s|다만")  # 한 문장 안에서 일부를 답했을 수 있다
_SEE_DOCTOR = re.compile(r"(?:진료|의료진|전문의|병원|상담).*(?:바랍니다|권장합니다|권합니다|좋습니다|세요|십시오)")


def _only_no_answer(text):
    """인용 번호를 뺀 모든 문장이 '자료에 답이 없다'는 말(+ 진료 권유)뿐인지. 119·응급실 안내가 있으면 아니다."""
    found = False
    for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()):
        s = s.strip().rstrip(".!? ")
        if not s:
            continue
        if _NO_ANSWER.fullmatch(s) and not _PARTIAL.search(s):
            found = True
        elif not _SEE_DOCTOR.search(s) or re.search(r"119|응급", s):
            return False
    return found


def is_insufficient(text):
    """Gemini 답변이 '근거 부족 보류'인지.
    - 고정 문구가 있고 인용 번호가 하나도 없으면 보류
    - 답변 전체가 자료에 답이 없다는 말뿐이면 인용 번호가 붙어 있어도 보류 ("… 확인할 수 없습니다 [1-10]")
    일부만 답하고 나머지를 "확인할 수 없습니다"라고 밝힌 답변은 보류가 아니다."""
    text = text or ""
    if not re.search(r"\[\d", text) and INSUFFICIENT.rstrip(".") in text:
        return True
    text = _CITATION.sub("", text)
    if _only_no_answer(text):
        return True
    # 다국어 답변에서 모델이 보류 문구를 번역해 버린 경우 (프롬프트는 한국어 문구 그대로 내라고 지시한다).
    # 인용 번호를 뺀 답변 전체가 이 문구 하나일 때만 보류로 본다.
    t = text.strip().strip("\"'「」“”").rstrip(".。!！ ").lower()
    return t in _INSUFFICIENT_I18N


# 보류 문구가 번역돼 나온 경우의 대응 (소문자, 끝 마침표 없이). 한국어 문구 판정과 같은 역할의 안전망
_INSUFFICIENT_I18N = {
    "this cannot be confirmed from the provided materials",
    "this cannot be confirmed from the provided material",
    "it cannot be confirmed from the provided materials",
    "this could not be confirmed from the provided materials",
    "the provided materials do not contain this information",
    "无法从所提供的资料中确认",
    "无法从提供的资料中确认",
    "提供的资料中无法确认",
    "提供された資料からは確認できません",
    "提供された資料では確認できません",
}


def _abstain(reason, sources=None, top=None, queries=None, detail="", lang=None):
    lang = multilang.normalize(lang) or multilang.DEFAULT
    if lang == multilang.DEFAULT:
        msg = MSG_NOT_ANSWERABLE if reason == "not_answerable" else MSG_NO_EVIDENCE
    else:
        msg = multilang.msg("answer.not_answerable" if reason == "not_answerable" else "answer.no_evidence", lang)
    return {
        "answer": msg,
        "sources": sources or [],
        "insufficient": True,
        "reason": reason,
        "top_score": top,
        "queries": queries or [],
        "detail": detail,
    }


def last_lang_check():
    """이 스레드에서 마지막으로 한 다른 언어 답변 검사 결과 (없으면 None). 읽으면 지운다. 평가·로그용."""
    info = getattr(_lang_state, "info", None)
    _lang_state.info = None
    return info


def _lang_guard(text, prompt, system, lang):
    """다른 언어 답변 검사 → 걸리면 같은 자료로 1회 재생성. → 쓸 답변.
    재생성 뒤에도 걸리면 허용되지 않은 한글이 적은 쪽을 쓴다. 로그에는 언어·사유·글자 수만 남긴다 (질문 원문 없음)."""
    from multilang import guard

    first = guard.check(text, lang)
    info = {"lang": lang, "retried": False, "first": first.reasons, "bad_first": first.bad_hangul,
            "final": first.reasons, "used": "first", "retry_sec": 0.0}
    _lang_state.info = info
    if first.ok:
        return text
    t = time.perf_counter()
    retry_text = _call(prompt, system + LANG_RETRY_NOTE.format(lang_name=multilang.prompt_name(lang)))
    info["retry_sec"] = round(time.perf_counter() - t, 3)
    info["retried"] = True
    if is_insufficient(retry_text):  # 재생성이 보류 문구면 처음 답변을 쓴다
        info["used"] = "first"
        _log(f"언어 검사: lang={lang} 사유={','.join(first.reasons)} → 재생성이 보류 문구라 처음 답변 사용")
        return text
    second = guard.check(retry_text, lang)
    info["bad_second"] = second.bad_hangul
    if second.ok:
        info.update(final=[], used="retry")
        return retry_text
    pick = guard.better(first, second)
    info.update(final=(first, second)[pick].reasons, used=("first", "retry")[pick])
    _log(f"언어 검사: lang={lang} 재생성 후에도 실패 (처음 {','.join(first.reasons)} 한글 {first.bad_hangul}자 / "
         f"재생성 {','.join(second.reasons)} 한글 {second.bad_hangul}자) → {info['used']} 사용")
    return (text, retry_text)[pick]


def answer(question, mode="rag", k=K, emergency=False, lang=None):
    """mode: "rag" | "llm" → {"answer", "sources", "insufficient", "reason", "top_score", "queries"}
    reason   : None | "not_answerable" | "low_score" | "no_evidence" (모듈 docstring 참고)
    top_score: 확장 검색어까지 합친 상위 k개 중 최고 코사인 (llm 모드·NONE은 None). MIN_SCORE 보정용
    queries  : 실제 검색에 쓴 검색어 (EXPAND_QUERY가 켜져 있으면 원 질문 + 한국어 + 영어)
    lang     : 답변 언어 (None·"ko"면 기존과 같다). 다른 언어면 답변·보류 문구를 그 언어로 낸다.
               검색은 언어와 관계없이 같다 (확장 검색어 ko/en + 원 질문. 원 질문이 중국어·일본어면 dense만)."""
    if _client is None:
        raise RuntimeError("먼저 generate.setup()을 실행하세요")
    lang = multilang.normalize(lang) or multilang.DEFAULT
    lang_rule = "" if lang == multilang.DEFAULT else SYS_LANG_RULE.format(
        lang_name=multilang.prompt_name(lang), insufficient=INSUFFICIENT)

    if mode == "llm":
        return {
            "answer": _call(question, SYS_LLM),
            "sources": [],
            "insufficient": False,
            "reason": None,
            "top_score": None,
            "queries": [],
        }

    # ① 확장 → 검색
    # 검색 방식(원 질문 dense 전용 여부)은 답변 언어가 아니라 검색할 질문 문장의 언어로 정한다
    # (후속 질문은 라우터가 한국어로 다시 쓰므로, 중국어 사용자라도 검색 질문은 한국어일 수 있다)
    chunks, top, queries = _retrieve(question, k)
    if not queries:  # 확장 NONE: 진료비·예약·보험 등 문헌으로 답할 수 없는 질문
        return _abstain("not_answerable", detail="expansion NONE", lang=lang)

    sources = [dict(c, num=n, cited=False) for n, c in enumerate(chunks, 1)]

    # ② 하드 보류: 점수가 아주 낮을 때만 (MIN_SCORE는 언어와 관계없이 같다)
    if top < MIN_SCORE:
        return _abstain(
            "low_score", sources, top, queries, f"max score {top:.3f} < {MIN_SCORE}", lang=lang
        )

    # ③ 답변 (근거 부족이면 Gemini가 INSUFFICIENT로 보류 — SYS_RAG 규칙 3. 추가 호출 없음)
    prompt = f"[자료]\n{_format_chunks(chunks)}\n\n[질문]\n{question}"
    text = _call(prompt, rag_system(emergency, lang_rule))
    if is_insufficient(text):
        return _abstain("no_evidence", sources, top, queries, "gemini insufficient", lang=lang)

    # ③-1 다른 언어 답변의 언어 검사·재생성 (평가 보완 2026-12-12). 한국어 답변은 이 블록을 지나지 않는다.
    if lang != multilang.DEFAULT and LANG_GUARD:
        text = _lang_guard(text, prompt, rag_system(emergency, lang_rule), lang)

    # ③-2 수치·약물명을 원문과 대조 → 맞지 않는 문장은 뺀다. 근거를 인용한 문장이 남지 않으면 보류
    omitted = 0
    if FACT_CHECK:
        r = factcheck.check(text, [c["text"] for c in chunks], question)
        omitted = r.removed
        if omitted:
            _log(f"원문 대조: {omitted}문장 제외 ({', '.join(r.kinds)})")  # 문장 원문은 남기지 않는다
            if not r.text or (re.search(r"\[\d", text) and not re.search(r"\[\d", r.text)) or is_insufficient(r.text):
                return _abstain("no_evidence", sources, top, queries, "factcheck removed all", lang=lang)
            text = r.text

    # ③-3 사용자가 약물 알레르기를 말했으면 같은 계열 약을 소개한 문장을 뺀다. 경고가 없으면 넣는다
    allergy_removed = 0
    if ALLERGY_CHECK:
        r = allergy.check(text, question, lang)
        allergy_removed = r.removed
        if allergy_removed:
            _log(f"알레르기 확인: {allergy_removed}문장 제외 ({', '.join(r.classes)})")  # 문장·질문 원문은 남기지 않는다
            if re.search(r"\[\d", text) and not re.search(r"\[\d", r.text):  # 근거를 인용한 문장이 남지 않음
                out = _abstain("no_evidence", sources, top, queries, "allergy removed all", lang=lang)
                return dict(out, answer=f"{r.warning}\n\n{out['answer']}", allergy_removed=allergy_removed)
        text = r.text

    # [1], [2, 3], [2,3,4] 형식 모두 인식
    cited = {
        int(x)
        for grp in re.findall(r"\[([\d,\s]+)\]", text)
        for x in re.findall(r"\d+", grp)
    }
    for s in sources:
        s["cited"] = s["num"] in cited
    return {
        "answer": text,
        "sources": sources,
        "insufficient": False,
        "reason": None,
        "top_score": top,
        "omitted": omitted,  # 원문과 맞지 않아 뺀 문장 수
        "allergy_removed": allergy_removed,  # 알레르기와 같은 계열 약을 소개해 뺀 문장 수 (화면 안내 문구가 달라 omitted와 따로 센다)
        "queries": queries,  # 실제로 검색한 검색어 (디버깅용, 화면에는 안 나감)
    }


# ---------------------------------------------------------------------------
# 객관식 평가: LLM 단독 vs RAG
# ---------------------------------------------------------------------------
_CIRCLED = {"①": 1, "②": 2, "③": 3, "④": 4, "⑤": 5}


def parse_choice(text):
    """'정답: 3', '③', '3) ...', '3번' 등에서 보기 번호를 뽑는다. 실패하면 None"""
    if not text:
        return None
    text = str(text).strip()
    m = re.search(r"정답\s*(?:은|는)?\s*[:：]?\s*([1-5①-⑤])", text)
    if not m:
        m = re.match(r"\s*([1-5①-⑤])(?:\s*[\)\.번]|\s|$)", text)
    if not m:
        return None
    g = m.group(1)
    return _CIRCLED.get(g) or int(g)


def _stem(question):
    """검색용: 문제에서 보기 부분을 떼어 낸다 (보기가 검색을 흐리지 않도록)"""
    m = re.search(r"\n\s*(?:①|1\s*[\)\.])", question)
    return question[: m.start()] if m else question


PIPELINE = "v2"  # 평가 결과에 기록. v2 = 확장 → 검색 → 보류 (예전 결과 행은 재사용하지 않는다)
CALLS_PER_Q = {"llm": 1, "rag": 2}  # 문항당 Gemini 호출 수 (rag = 확장 1 + 답 1, 보류되면 1)


def answer_mcq(question, mode="rag", k=K):
    """→ (예측 번호, 원문, 검색 최고 점수 또는 None, 보류 이유 또는 None)

    rag 모드는 서비스와 같은 검색 구성(_retrieve: 확장 → 검색, hybrid_morph는 search 쪽 기본값)과
    같은 하드 보류(MIN_SCORE)를 쓴다. 보류되면 Gemini에 묻지 않고 예측 번호는 None.
    (객관식 프롬프트는 자료를 참고만 하므로 Gemini의 '근거 부족' 보류는 없다)
    """
    top = None
    if mode == "rag":
        chunks, top, queries = _retrieve(_stem(question)[:500], k)
        if not queries:
            return None, "", None, "not_answerable"
        if top < MIN_SCORE:
            return None, "", top, "low_score"
        # 객관식 평가 프롬프트(SYS_MCQ)에는 증례 규칙이 없으므로 근거 유형 표시도 붙이지 않는다 (예전 입력 그대로)
        prompt = f"[자료]\n{_format_chunks(chunks, 1000, with_type=False)}\n\n[문제]\n{question}"
    else:
        prompt = f"[문제]\n{question}"
    raw = _call(prompt, SYS_MCQ)
    return parse_choice(raw), raw, top, None


def summarize(rows, modes=("llm", "rag")):
    """모드별 정답률 / 보류율 / 보류 제외 정답률을 따로 계산해 출력한다.
    - 정답률(보류=오답) : 보류를 오답으로 센다 (RAG에 불리)
    - 보류 제외 정답률  : 답한 문항만으로 센다 (RAG에 유리)
    둘을 함께 보고해야 한쪽으로 치우친 해석을 피할 수 있다."""
    out = {}
    for mode in modes:
        rs = [r for r in rows if r["mode"] == mode]
        n = len(rs)
        abst = [r for r in rs if r.get("abstained")]
        answered = [r for r in rs if not r.get("abstained")]
        correct = sum(r["correct"] for r in rs)
        out[mode] = {
            "n": n,
            "acc": correct / n if n else None,
            "abstain_rate": len(abst) / n if n else None,
            "acc_answered": (
                sum(r["correct"] for r in answered) / len(answered) if answered else None
            ),
            "parse_fail": sum(r["pred"] is None and not r.get("abstained") for r in rs),
        }
        o = out[mode]
        fmt = lambda v: "-" if v is None else f"{v:.1%}"
        print(
            f"  {mode:4s} 정답률(보류=오답) {fmt(o['acc'])}  보류율 {fmt(o['abstain_rate'])} "
            f"({len(abst)}/{n})  보류 제외 정답률 {fmt(o['acc_answered'])} ({len(answered)}문항)"
            f"  답 번호 파싱 실패 {o['parse_fail']}개"
        )
    return out


def evaluate(qa_path, n=20, seed=0, out_path=None, modes=("llm", "rag")):
    """객관식(q_type 1) n문항을 뽑아 모드별 정답률·보류율 계산. out_path가 있으면 이어서 실행 가능
    Gemini 호출 수 ≈ n × (llm 1 + rag 2). 무료 한도(하루 약 500회)에 맞춰 n을 정한다."""
    qa = [json.loads(l) for l in open(qa_path, encoding="utf-8")]
    mcq = [d for d in qa if str(d["q_type"]) == "1"]
    random.seed(seed)
    sample = random.sample(mcq, min(n, len(mcq)))

    done = {}
    if out_path and os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            r = json.loads(l)
            # 가짜 검색으로 낸 RAG 결과는 재사용하지 않는다 (search 필드가 없는 예전 파일 → 가짜로 간주)
            if r["mode"] == "rag" and r.get("search", "fake") != _search_kind:
                continue
            # 예전 흐름(보류 먼저, 보류 집계 없음)으로 낸 RAG 결과도 재사용하지 않는다
            if r["mode"] == "rag" and r.get("pipeline") != PIPELINE:
                continue
            done[(r["qa_id"], r["mode"])] = r

    need = sum(
        CALLS_PER_Q.get(m, 1) for d in sample for m in modes if (d["qa_id"], m) not in done
    )
    _log(f"남은 Gemini 호출 약 {need}회 (llm 1 + rag 2 /문항, 이미 있는 결과 제외)")

    rows = []
    for i, d in enumerate(sample, 1):
        gold = parse_choice(d["answer"])
        for mode in modes:
            key = (d["qa_id"], mode)
            if key in done:
                rows.append(done[key])
                continue
            pred, raw, top, reason = answer_mcq(d["question"], mode)
            r = {
                "qa_id": d["qa_id"],
                "ds": d["ds"],
                "domain": d["domain"],
                "mode": mode,
                "gold": gold,
                "pred": pred,
                "correct": gold is not None and pred == gold,
                "search": _search_kind if mode == "rag" else None,
                "pipeline": PIPELINE if mode == "rag" else None,
                "top_score": top,  # MIN_SCORE 보정용 (compare.threshold)
                "abstained": reason is not None,
                "reason": reason,
                "raw": raw,
            }
            rows.append(r)
            if out_path:
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            time.sleep(SLEEP)
        _log(f"{i}/{len(sample)}")

    print(
        f"\n객관식 {len(sample)}문항 (정답 파싱 실패 {sum(parse_choice(d['answer']) is None for d in sample)}개)"
    )
    if "rag" in modes and _search_kind == "fake":
        print("  ※ RAG는 가짜 검색 결과입니다 — 정답률을 해석하지 마세요")
    summarize(rows, modes)
    return rows
