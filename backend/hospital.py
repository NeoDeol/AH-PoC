import os
from math import radians, sin, cos, asin, sqrt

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
KAKAO_REST_API_KEY = os.getenv("KAKAO_REST_API_KEY")

# 국립중앙의료원 병·의원 검색 API 주소
BASE_URL = (
    "https://apis.data.go.kr/B552657/"
    "HsptlAsembySearchService/"
    "getHsptlMdcncListInfoInqire"
)

# 국립중앙의료원 응급의료기관 위치 기반 검색 API 주소
# (병·의원 API와 별도 서비스라 data.go.kr에서 따로 활용신청 필요)
EMERGENCY_URL = (
    "https://apis.data.go.kr/B552657/"
    "ErmctInfoInqireService/"
    "getEgytLcinfoInqire"
)

# 국립중앙의료원 응급의료기관 목록(지역 기반) 검색 API 주소
# 위치 기반 검색(getEgytLcinfoInqire)과 같은 서비스라 활용신청을 따로 하지 않아도 된다
EMERGENCY_LIST_URL = (
    "https://apis.data.go.kr/B552657/"
    "ErmctInfoInqireService/"
    "getEgytListInfoInqire"
)

# 카카오 좌표 → 행정구역 변환 API 주소
KAKAO_REGION_URL = "https://dapi.kakao.com/v2/local/geo/coord2regioncode.json"


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_nmc_items(content):
    """NMC API XML 응답에서 오류를 확인하고 item 목록을 반환한다."""
    root = ET.fromstring(content)

    result_code = root.findtext(".//header/resultCode")
    result_msg = root.findtext(".//header/resultMsg")

    if result_code != "00":
        raise RuntimeError(
            f"병원 API 오류: {result_code} / {result_msg}"
        )

    return root.findall(".//item")


def haversine(lat1, lon1, lat2, lon2):
    """
    두 좌표 사이의 직선 거리(km)를 계산한다.
    """
    R = 6371.0  # 지구 반지름(km)

    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)

    a = (
        sin(dlat / 2) ** 2
        + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    )

    return 2 * R * asin(sqrt(a))


def coord_to_region(lat, lon):
    """
    카카오 역지오코딩으로 좌표를 행정구역으로 변환한다.

    Returns:
        dict | None: {"sido": "서울특별시", "sigungu": "강남구"}
    """
    if not KAKAO_REST_API_KEY:
        raise ValueError("KAKAO_REST_API_KEY가 설정되지 않았습니다.")

    response = requests.get(
        KAKAO_REGION_URL,
        headers={"Authorization": f"KakaoAK {KAKAO_REST_API_KEY}"},
        params={"x": lon, "y": lat},  # x = 경도, y = 위도
        timeout=5
    )

    response.raise_for_status()

    for doc in response.json().get("documents", []):
        # B: 법정동, H: 행정동
        if doc.get("region_type") == "B":
            return {
                "sido": doc.get("region_1depth_name", ""),
                # 세종시는 빈 문자열
                "sigungu": doc.get("region_2depth_name", "")
            }

    return None

def find_hospitals(dept=None, region=None, num_rows=10):
    """
    지역 및 진료과목을 기준으로 병의원 검색

    Args:
        dept (str): 진료과목 코드 (예: D001)
        region (dict): {"sido": "서울특별시", "sigungu": "강남구"}
        num_rows (int): 조회할 병원 수

    Returns:
        list: [{"name", "addr", "tel", "lat", "lon"}]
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

    hospitals = []

    for item in _parse_nmc_items(response.content):

        name = item.findtext("dutyName")
        addr = item.findtext("dutyAddr")
        tel = item.findtext("dutyTel1")

        hospitals.append({
            "name": name or "정보 없음",
            "addr": addr or "정보 없음",
            "tel": tel or "정보 없음",
            "lat": _to_float(item.findtext("wgs84Lat")),
            "lon": _to_float(item.findtext("wgs84Lon")),
            # 기관 구분 코드 (A: 종합병원, B: 병원, C: 의원, D: 요양병원, E: 한방병원, N: 치과의원 등)
            "kind": item.findtext("dutyDiv") or ""
        })

    return hospitals


def find_emergency(lat, lon, num_rows=5):
    """
    사용자 좌표 기준으로 가까운 응급의료기관을 검색한다.

    Returns:
        list: [{"name", "addr", "tel", "lat", "lon", "distance_km"}]
    """
    if not SERVICE_KEY:
        raise ValueError("NMC_API_KEY가 설정되지 않았습니다.")

    params = {
        "serviceKey": SERVICE_KEY,
        "WGS84_LAT": lat,
        "WGS84_LON": lon,
        "numOfRows": num_rows,
        "pageNo": 1,
        "_type": "xml"
    }

    response = requests.get(
        EMERGENCY_URL,
        params=params,
        timeout=15
    )

    response.raise_for_status()

    hospitals = []

    for item in _parse_nmc_items(response.content):
        h_lat = _to_float(item.findtext("latitude"))
        h_lon = _to_float(item.findtext("longitude"))

        # API가 주는 distance 대신 haversine으로 직접 계산해 단위를 km로 통일
        distance = (
            round(haversine(lat, lon, h_lat, h_lon), 2)
            if h_lat is not None and h_lon is not None
            else None
        )

        hospitals.append({
            "name": item.findtext("dutyName") or "정보 없음",
            "addr": item.findtext("dutyAddr") or "정보 없음",
            "tel": item.findtext("dutyTel1") or "정보 없음",
            "lat": h_lat,
            "lon": h_lon,
            "distance_km": distance
        })

    hospitals.sort(
        key=lambda h: h["distance_km"] if h["distance_km"] is not None else float("inf")
    )

    return hospitals


def find_emergency_by_region(region, num_rows=5):
    """
    위치 대신 사용자가 고른 지역(시·도, 시·군·구)으로 응급의료기관을 검색한다.
    좌표가 없으므로 거리는 계산하지 않고(distance_km=None) 기관 이름 가나다순으로 돌려준다.

    Args:
        region (dict): {"sido": "서울특별시", "sigungu": "강남구"} (세종시는 sigungu 없음)

    Returns:
        list: [{"name", "addr", "tel", "lat", "lon", "distance_km"}]
    """
    if not SERVICE_KEY:
        raise ValueError("NMC_API_KEY가 설정되지 않았습니다.")

    params = {
        "serviceKey": SERVICE_KEY,
        "numOfRows": 100,
        "pageNo": 1,
        "_type": "xml"
    }
    if region.get("sido"):
        params["Q0"] = region["sido"]
    if region.get("sigungu"):
        params["Q1"] = region["sigungu"]

    response = requests.get(EMERGENCY_LIST_URL, params=params, timeout=15)
    response.raise_for_status()

    hospitals = [
        {
            "name": item.findtext("dutyName") or "정보 없음",
            "addr": item.findtext("dutyAddr") or "정보 없음",
            "tel": item.findtext("dutyTel1") or "정보 없음",
            "lat": _to_float(item.findtext("wgs84Lat")),
            "lon": _to_float(item.findtext("wgs84Lon")),
            "distance_km": None,
        }
        for item in _parse_nmc_items(response.content)
    ]
    hospitals.sort(key=lambda h: h["name"])
    return hospitals[:num_rows]
