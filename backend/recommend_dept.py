
import os
import re
import json

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

from .dept_codes import DEPT_CODES

import time
from google.genai.errors import ServerError

available_departments = "\n".join(
    f"- {name}: {code}"
    for name, code in DEPT_CODES.items()
)

# 프로젝트 루트의 .env 로드
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Gemini 설정
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "10000"))   # 응답 대기 최대 10초
MAX_ATTEMPTS = 3

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY가 설정되지 않았습니다.")

# timeout이 없으면 서버가 응답하지 않을 때 무한 대기함
client = genai.Client(
    api_key=GEMINI_API_KEY,
    http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
)

def _is_retryable(e):
    """서버 오류(5xx)와 응답 시간 초과만 재시도한다."""
    # timeout 예외 클래스는 google-genai 버전에 따라 패키지가 달라서 이름으로 판별
    return isinstance(e, ServerError) or "Timeout" in type(e).__name__


EMERGENCY_DEPT = "응급의학과"
EMERGENCY_NOTICE = "응급 상황이 의심되므로 즉시 가까운 응급실을 방문하거나 119에 연락하세요."

# LLM이 응급을 놓쳐도 잡아내기 위한 명백한 응급 표현 (오탐이 적은 표현만 둔다)
EMERGENCY_PATTERNS = [
    r"피가\s*(많이|엄청|계속|철철|안\s*멈|멈추지\s*않|안\s*그치)",
    r"출혈이\s*(심|많|멈추지\s*않|안\s*멈)",
    r"지혈이\s*(안|되지\s*않)",
    r"(피를|피가)\s*토",
    r"토혈|객혈",
    r"의식(을|이)\s*(잃|없)",
    r"기절|실신",
    r"숨(을|이)\s*(못\s*쉬|안\s*쉬어|막혀)",
    r"경련|발작",
    r"(깊게|깊이)\s*(베|찔|찢)",
    r"칼에\s*찔",
]


def _has_emergency_keyword(text):
    return any(re.search(p, text) for p in EMERGENCY_PATTERNS)


# 공식 진료과 목록
DEPARTMENTS = list(DEPT_CODES.keys())
DEPARTMENTS.append("판단 보류")


# Gemini 응답 JSON Schema
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "department": {
            "type": "STRING",
            "enum": DEPARTMENTS
        },
        "reason": {
            "type": "STRING"
        },
        "needs_emergency": {
            "type": "BOOLEAN"
        }
    },
    "required": [
        "department",
        "reason",
        "needs_emergency"
    ]
}


def recommend_dept(question):
    """
    사용자 증상을 분석하여 적절한 진료과를 추천한다.

    Args:
        question (str): 사용자 증상 및 질문

    Returns:
        dict:
            department: 추천 진료과
            dept_code: 진료과 코드
            reason: 추천 이유
            needs_emergency: 응급 평가 필요 여부
    """

    if not question or not question.strip():
        raise ValueError("증상이나 질문을 입력해 주세요.")

    prompt = f"""
    당신은 의료정보 안내를 위한 진료과 추천 보조 시스템입니다.

    사용자가 입력한 증상을 분석하고 적절한 진료과를 추천하세요.

    주의사항:
    1. 질병을 확정적으로 진단하지 마세요.
    2. 증상과 관련성이 높은 진료과를 하나 선택하세요.
    3. 증상만으로 적절한 진료과를 판단하기 어려운 경우 '판단 보류'를 선택하세요.
    4. 추천 이유는 사용자가 이해하기 쉽게 작성하세요.
    5. 심각한 응급 증상이 의심되는 경우 `needs_emergency`를 `true`로 설정하세요.
    6. 응급 상황이 의심되면 일반 병원 검색보다 즉각적인 응급의료 이용을 안내해야 합니다.
    7. 순환기내과, 호흡기내과, 소화기내과 등 세부 내과 진료가 필요한 경우 모두 '내과'를 선택하세요.
    8. 흉부외과, 외과, 신경외과 등 외과 계열은 수술이나 외과적 처치가 필요한 상황이 명확한 경우에만 선택하세요.
    9. 추천 이유에 언급하는 진료과는 최종 선택한 진료과와 일치해야 합니다. 선택할 수 없는 세부 진료과를 별도로 추천하지 마세요.
    10. 진료과 선택은 제공된 진료과 목록과 코드에 포함된 항목만 사용하세요.

    사용 가능한 진료과 목록:
    {available_departments}

    진료과 선택 규칙:
    - 위 목록에 포함된 진료과 중 하나를 선택하세요.
    - 세부 진료과가 목록에 없다면 해당 세부 진료과가 속하는 상위 진료과를 선택하세요.
    - 진료과 목록에 없는 명칭이나 코드를 임의로 생성하지 마세요.
    - 증상 부위, 증상의 종류, 동반 증상 등 핵심 정보가 부족하여 적절한 진료과를 선택하기 어려운 경우에는 '판단 보류'를 선택하세요.
    - 단순히 증상이 모호하다는 이유만으로 가정의학과를 선택하지 마세요.
    - 여러 증상이 있지만 특정 진료과로 연결하기 어려운 경우에도 임의로 진료과를 추측하지 말고 '판단 보류'를 선택하세요.
    - 증상이 불명확하더라도 전반적인 건강 상태 확인이나 초기 상담이 필요한 상황이라면 가정의학과를 선택할 수 있습니다.
    - 갑작스러운 심한 흉통, 심한 호흡곤란, 의식 소실 등 중대한 응급 증상이 의심되면 `needs_emergency`를 `true`로 설정하고 즉각적인 응급의료 이용을 안내하세요.

    [응급 판단 규칙]
    - 다음 중 하나라도 의심되면 `needs_emergency`를 `true`로 설정하세요.
      · 많은 출혈, 지혈되지 않는 출혈, 깊게 베이거나 찔린 상처
      · 갑작스러운 심한 흉통, 심한 호흡곤란, 의식 저하·소실, 경련
      · 한쪽 마비, 말이 어눌해짐, 얼굴 비대칭 등 뇌졸중 의심 증상
      · 머리 외상 후 구토·의식 변화, 뼈가 변형된 골절, 넓거나 깊은 화상
      · 전신 두드러기와 호흡곤란을 동반한 알레르기 반응, 약물·독극물 중독
      · 피를 토하거나 검은 변·많은 혈변
    - `needs_emergency`가 `true`이면 진료과는 반드시 '응급의학과'를 선택하고, 추천 이유에 즉시 응급실 방문 또는 119 연락을 안내하세요.

    [판단 보류 우선 규칙]
    - 사용자가 통증이나 불편함을 호소하더라도 증상 부위와 구체적인 증상 유형을 전혀 파악할 수 없다면 반드시 '판단 보류'를 선택하세요.
    - '몸이 아프다', '몸이 이상하다', '어디가 불편한지 모르겠다'처럼 구체적인 증상 정보가 없는 경우에는 가정의학과를 선택하지 마세요.
    - 가정의학과는 구체적인 증상이나 건강 상담 목적이 확인되어 초기 진료가 적절한 경우에만 선택하세요.
    - 판단 보류 조건에 해당하면 가정의학과보다 판단 보류를 우선하세요.

    사용자 질문:
    {question}
    """

    
    response = None
    
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_json_schema": RESPONSE_SCHEMA
                }
            )
            break
        
        except Exception as e:
            if not _is_retryable(e) or attempt == MAX_ATTEMPTS - 1:
                raise

            wait_time = 2 ** (attempt + 1)
            print(f"Gemini 오류. {wait_time}초 후 재시도합니다.")
            time.sleep(wait_time)
    
    result = json.loads(response.text)

    department = result["department"]
    reason = result["reason"]
    needs_emergency = bool(result["needs_emergency"])

    # LLM 판단은 호출마다 달라질 수 있으므로, 명백한 응급 표현은 규칙으로 한 번 더 잡는다
    if not needs_emergency and _has_emergency_keyword(question):
        needs_emergency = True
        reason = EMERGENCY_NOTICE + " " + reason

    # 응급이면 진료과와 무관하게 응급의학과(응급실)로 안내한다
    if needs_emergency:
        department = EMERGENCY_DEPT

    # 진료과 이름을 공식 API 코드로 변환
    dept_code = DEPT_CODES.get(department)

    return {
        "department": department,
        "dept_code": dept_code,
        "reason": reason,
        "needs_emergency": needs_emergency
    }


if __name__ == "__main__":
    question = input("증상을 입력하세요: ")

    result = recommend_dept(question)

    print("\n===== 진료과 추천 결과 =====")
    print("추천 진료과:", result["department"])
    print("진료과 코드:", result["dept_code"])
    print("추천 이유:", result["reason"])
    print("응급 평가 필요:", result["needs_emergency"])
