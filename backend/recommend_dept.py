
import os
import json

from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

from .dept_codes import DEPT_CODES

import time
from google.genai.errors import ServerError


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
    3. 증상만으로 진료과를 판단하기 어렵다면 '판단 보류'를 선택하세요.
    4. 추천 이유는 사용자가 이해하기 쉽게 작성하세요.
    5. 심각한 응급 증상이 의심되는 경우 needs_emergency를 true로 설정하세요.
    6. 응급 상황이 의심되면 일반 병원 검색보다 즉각적인 응급의료 이용을 안내해야 합니다.

    사용자 질문:
    {question}
    """

    
    response = None
    
    for attempt in range(3):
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
        
        except ServerError:
            if attempt == 2:
                raise
            
            wait_time = 2 ** (attempt + 1)
            print(f"Gemini 서버 오류. {wait_time}초 후 재시도합니다.")
            time.sleep(wait_time)
    
    result = json.loads(response.text)


    department = result["department"]

    # 진료과 이름을 공식 API 코드로 변환
    dept_code = DEPT_CODES.get(department)

    return {
        "department": department,
        "dept_code": dept_code,
        "reason": result["reason"],
        "needs_emergency": result["needs_emergency"]
    }


if __name__ == "__main__":
    question = input("증상을 입력하세요: ")

    result = recommend_dept(question)

    print("\n===== 진료과 추천 결과 =====")
    print("추천 진료과:", result["department"])
    print("진료과 코드:", result["dept_code"])
    print("추천 이유:", result["reason"])
    print("응급 평가 필요:", result["needs_emergency"])
