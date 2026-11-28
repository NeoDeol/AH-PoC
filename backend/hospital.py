import os
import requests
import xml.etree.ElementTree as ET

from dotenv import load_dotenv
from pathlib import Path
from .dept_codes import DEPT_CODES

# 프로젝트 루트의 .env 파일 불러오기
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# API Key
SERVICE_KEY = os.getenv("NMC_API_KEY")

# 국립중앙의료원 병·의원 검색 API 주소
BASE_URL = (
    "https://apis.data.go.kr/B552657/"
    "HsptlAsembySearchService/"
    "getHsptlMdcncListInfoInqire"
)

def find_hospitals(dept=None, region=None, num_rows=10):
    """
    지역 및 진료과목을 기준으로 병의원 검색

    Args:
        dept (str): 진료과목 코드 (예: D001)
        region (dict): {"sido": "서울특별시", "sigungu": "강남구"}
        num_rows (int): 조회할 병원 수

    Returns:
        list: [{"name", "addr", "tel"}]
    """

    service_key = SERVICE_KEY

    if not service_key:
        raise ValueError("NMC_API_KEY가 설정되지 않았습니다.")

    params = {
        "serviceKey": service_key,
        "numOfRows": num_rows,
        "pageNo": 1,
        "_type": "xml"
    }

    # 지역 조건
    if region:
        if region.get("sido"):
            params["Q0"] = region["sido"]

        if region.get("sigungu"):
            params["Q1"] = region["sigungu"]

    # 진료과목 조건
    if dept:
        dept_code = DEPT_CODES.get(dept, dept)
        params["QD"] = dept_code

    response = requests.get(
        BASE_URL,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    # XML 파싱
    root = ET.fromstring(response.content)

    # API 오류 확인
    result_code = root.findtext(
        ".//header/resultCode"
    )

    result_msg = root.findtext(
        ".//header/resultMsg"
    )

    if result_code != "00":
        raise RuntimeError(
            f"병원 API 오류: {result_code} / {result_msg}"
        )

    hospitals = []

    for item in root.findall(".//item"):

        name = item.findtext("dutyName")
        addr = item.findtext("dutyAddr")
        tel = item.findtext("dutyTel1")

        hospitals.append({
            "name": name or "정보 없음",
            "addr": addr or "정보 없음",
            "tel": tel or "정보 없음"
        })

    return hospitals
