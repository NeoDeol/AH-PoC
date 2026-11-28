from .recommend_dept import recommend_dept
from .hospital import (
    find_hospitals,
    find_emergency,
    coord_to_region,
    haversine,
)

# API 결과는 거리순이 아니라 이름순이므로, 해당 지역의 병원을 전부 받은 뒤
# 거리순으로 정렬해야 실제로 가까운 병원이 나온다.
# (강남구 내과 약 500건 기준 1초 내외)
SEARCH_ROWS = 1000


def _nearest(hospitals, lat, lon, top_k):
    """병원 목록에 거리(km)를 붙이고 가까운 순으로 top_k개 반환한다."""
    with_distance = []

    for h in hospitals:
        if h.get("lat") is None or h.get("lon") is None:
            continue

        h["distance_km"] = round(
            haversine(lat, lon, h["lat"], h["lon"]), 2
        )
        with_distance.append(h)

    with_distance.sort(key=lambda h: h["distance_km"])

    return with_distance[:top_k]


def _search_by_region(dept_code, region):
    """
    지역 + 진료과로 병원을 검색한다.

    카카오는 '수원시 장안구'처럼 시와 구를 함께 반환하는 경우가 있어,
    결과가 없으면 앞의 '수원시'만으로 다시 검색한다.
    """
    hospitals = find_hospitals(
        dept=dept_code,
        region=region,
        num_rows=SEARCH_ROWS
    )

    sigungu = region.get("sigungu", "")

    if not hospitals and " " in sigungu:
        hospitals = find_hospitals(
            dept=dept_code,
            region={**region, "sigungu": sigungu.split()[0]},
            num_rows=SEARCH_ROWS
        )

    return hospitals


def recommend(question, lat=None, lon=None, top_k=5):
    """
    증상 → 진료과 추천 → 사용자 위치 기준 근처 병원 추천을 한 번에 수행한다.

    Args:
        question (str): 사용자 증상 및 질문
        lat, lon (float | None): 사용자 위치 (없으면 병원 검색 생략)
        top_k (int): 반환할 병원 수

    Returns:
        dict: find_nearby() 결과와 같은 형식
    """
    dept = recommend_dept(question)
    return find_nearby(dept, lat, lon, top_k)


def find_nearby(dept, lat=None, lon=None, top_k=5):
    """
    이미 추천된 진료과 정보로 근처 병원(또는 응급의료기관)을 찾는다.

    채팅에서 진료과를 먼저 안내하고, 사용자가 병원 추천을 원할 때
    위치와 함께 따로 호출하기 위한 함수 (진료과 추천을 다시 하지 않음).

    Args:
        dept (dict): recommend_dept() 결과
            {"department", "dept_code", "reason", "needs_emergency"}
        lat, lon (float | None): 사용자 위치
        top_k (int): 반환할 병원 수

    Returns:
        dict:
            department, dept_code, reason, needs_emergency: 입력한 진료과 정보
            type: "emergency" | "general"
            region: 사용자 행정구역 (일반 검색 시)
            hospitals: [{"name", "addr", "tel", "lat", "lon", "distance_km"}]
            message: 병원 목록이 비었을 때 등 안내 문구
    """
    has_location = lat is not None and lon is not None

    # 응급 상황: 진료과와 무관하게 가까운 응급의료기관 안내
    if dept["needs_emergency"]:
        result = {
            **dept,
            "type": "emergency",
            "region": None,
            "hospitals": [],
            "message": "응급 상황이 의심됩니다. 즉시 119에 연락하거나 가까운 응급실을 방문하세요."
        }

        if has_location:
            result["hospitals"] = find_emergency(lat, lon, num_rows=top_k)

        return result

    result = {
        **dept,
        "type": "general",
        "region": None,
        "hospitals": [],
        "message": None
    }

    if not has_location:
        result["message"] = "위치 정보가 없어 근처 병원을 찾을 수 없습니다."
        return result

    if dept["department"] == "판단 보류" or not dept["dept_code"]:
        result["message"] = "증상만으로 진료과를 정하기 어려워 병원 검색을 생략했습니다."
        return result

    region = coord_to_region(lat, lon)
    result["region"] = region

    if not region:
        result["message"] = "현재 위치의 행정구역을 확인할 수 없습니다."
        return result

    hospitals = _search_by_region(dept["dept_code"], region)
    result["hospitals"] = _nearest(hospitals, lat, lon, top_k)

    if not result["hospitals"]:
        result["message"] = "근처에서 해당 진료과 병원을 찾지 못했습니다."

    return result


if __name__ == "__main__":
    question = input("증상을 입력하세요: ")
    lat = float(input("위도 (예: 37.4979): ") or 37.4979)
    lon = float(input("경도 (예: 127.0276): ") or 127.0276)

    result = recommend(question, lat, lon)

    print("\n===== 추천 결과 =====")
    print("추천 진료과:", result["department"])
    print("추천 이유:", result["reason"])
    print("응급 여부:", result["needs_emergency"])
    print("지역:", result["region"])

    if result["message"]:
        print("안내:", result["message"])

    for i, h in enumerate(result["hospitals"], 1):
        print(f"{i}. {h['name']} ({h['distance_km']}km) {h['tel']}")
        print(f"   {h['addr']}")
