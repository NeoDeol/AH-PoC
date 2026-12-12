from .dept_codes import DEPT_CODES
from .recommend_dept import recommend_dept
from .hospital import (
    find_hospitals,
    find_emergency,
    find_emergency_by_region,
    coord_to_region,
    haversine,
)

# API 결과는 거리순이 아니라 이름순이므로, 해당 지역의 병원을 전부 받은 뒤
# 거리순으로 정렬해야 실제로 가까운 병원이 나온다.
# (강남구 내과 약 500건 기준 1초 내외)
SEARCH_ROWS = 1000


# 병원 이름에 쓰이는 옛 이름·줄임말 → 진료과
_NAME_ALIASES = {
    "소아과": "소아청소년과",
    "정신과": "정신건강의학과",
    "신경정신과": "정신건강의학과",
    "신경내과": "신경과",
    "비뇨의학과": "비뇨기과",
    "통증의학과": "마취통증의학과",
}

# 긴 이름부터 찾아야 '정형외과' 안의 '외과', '신경내과' 안의 '내과'를 따로 세지 않는다
_NAME_KEYS = sorted(
    [(name, name) for name in DEPT_CODES] + list(_NAME_ALIASES.items()),
    key=lambda kv: len(kv[0]),
    reverse=True,
)


def _depts_in_name(name):
    """병원 이름에 들어 있는 진료과 집합 (예: '서울아트피부과의원' → {'피부과'})."""
    found = set()
    claimed = [False] * len(name)

    for key, dept in _NAME_KEYS:
        start = name.find(key)
        while start != -1:
            end = start + len(key)
            if not any(claimed[start:end]):
                found.add(dept)
                for i in range(start, end):
                    claimed[i] = True
            start = name.find(key, end)

    return found


# 기관 구분 코드(hospital.find_hospitals의 kind)
_GENERAL_HOSPITAL = {"A"}                  # 종합병원 (대학병원 포함): 해당 진료과가 실제로 있을 가능성이 높다
_DENTAL = {"N", "M"}                       # 치과의원, 치과병원
_NOT_OUTPATIENT = {"D", "E", "G", "I", "W"}  # 요양병원, 한방병원, 한의원, 기타, 기타(구급차)

# 상호명에 진료과가 없어도 해당 과로 인정하는 기관 구분 (진료과 → 기관 구분 코드)
_DEPT_KINDS = {
    "구강악안면외과": _DENTAL,
}


def _relevance(hospital, department):
    """
    진료과 적합도 (작을수록 우선).

    API의 진료과목(QD) 검색은 '그 과목을 진료과목으로 등록한 곳'을 모두 돌려준다.
    그래서 신경과로 검색해도 신경과를 함께 등록한 피부과·내과 의원이 섞여 나오고,
    거리순으로만 자르면 이런 곳이 위로 올라온다. 상호명과 기관 구분으로 순위를 나눈다.
        0: 상호명에 추천 진료과가 들어 있음 (예: OO신경과의원),
           종합병원·대학병원, 구강악안면외과의 치과의원·치과병원
        1: 상호명에 진료과가 없음 (일반 의원·병원 등)
        2: 상호명에 다른 진료과만 들어 있음 (예: 신경과 검색의 OO내과의원)
        3: 요양병원·한방병원 등 외래 진료 추천에 맞지 않는 곳
    """
    kind = hospital.get("kind") or ""
    if kind in _NOT_OUTPATIENT:
        return 3

    in_name = _depts_in_name(hospital.get("name") or "")
    if (
        department in in_name
        or kind in _GENERAL_HOSPITAL
        or kind in _DEPT_KINDS.get(department, ())
    ):
        return 0
    if not in_name:
        return 1
    return 2


def _nearest(hospitals, lat, lon, top_k, department=None):
    """
    병원 목록에 거리(km)를 붙이고 top_k개 반환한다.

    department가 있으면 진료과 적합도(_relevance)가 높은 곳을 먼저, 같은 적합도 안에서는 가까운 순.
    상호명에 다른 진료과만 있는 곳은 뺀다.
    """
    with_distance = []

    for h in hospitals:
        if h.get("lat") is None or h.get("lon") is None:
            continue

        h["distance_km"] = round(
            haversine(lat, lon, h["lat"], h["lon"]), 2
        )
        with_distance.append(h)

    if department:
        # 상호명에 다른 진료과만 있는 곳(적합도 2)은 진료과목 등록만 했을 수 있어 추천하지 않는다
        ranked = [(_relevance(h, department), h) for h in with_distance]
        ranked = [(r, h) for r, h in ranked if r != 2]
        ranked.sort(key=lambda rh: (rh[0], rh[1]["distance_km"]))
        with_distance = [h for _, h in ranked]
    else:
        with_distance.sort(key=lambda h: h["distance_km"])

    return with_distance[:top_k]


def _by_name(hospitals, top_k, department=None):
    """
    좌표가 없을 때(지역 직접 선택)의 정렬: 진료과 적합도(_relevance)가 높은 곳 먼저, 같은 적합도 안에서는 이름 가나다순.
    거리는 계산하지 않는다(distance_km=None). 상호명에 다른 진료과만 있는 곳은 거리순과 같은 이유로 뺀다.
    """
    ranked = []
    for h in hospitals:
        r = _relevance(h, department) if department else 0
        if r == 2:
            continue
        ranked.append((r, h.get("name") or "", {**h, "distance_km": None}))
    ranked.sort(key=lambda x: (x[0], x[1]))
    return [h for _, _, h in ranked[:top_k]]


def _clean_region(region):
    """{"sido", "sigungu"} 문자열만 남긴다. 시·도가 없으면 None."""
    if not isinstance(region, dict):
        return None
    sido = str(region.get("sido") or "").strip()
    sigungu = str(region.get("sigungu") or "").strip()
    return {"sido": sido, "sigungu": sigungu} if sido else None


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


def find_nearby(dept, lat=None, lon=None, top_k=5, region=None):
    """
    이미 추천된 진료과 정보로 근처 병원(또는 응급의료기관)을 찾는다.

    채팅에서 진료과를 먼저 안내하고, 사용자가 병원 추천을 원할 때
    위치와 함께 따로 호출하기 위한 함수 (진료과 추천을 다시 하지 않음).

    Args:
        dept (dict): recommend_dept() 결과
            {"department", "dept_code", "reason", "needs_emergency"}
        lat, lon (float | None): 사용자 위치
        top_k (int): 반환할 병원 수
        region (dict | None): 위치 대신 사용자가 고른 지역 {"sido", "sigungu"}.
            좌표가 있으면 쓰지 않는다. 선택한 지역은 저장하지 않는다.

    Returns:
        dict:
            department, dept_code, reason, needs_emergency: 입력한 진료과 정보
            type: "emergency" | "general"
            region: 사용자 행정구역 (일반 검색 시) 또는 사용자가 고른 지역
            hospitals: [{"name", "addr", "tel", "lat", "lon", "distance_km"}]
            message: 병원 목록이 비었을 때 등 안내 문구
            sort: "distance"(좌표 기준 거리순) | "name"(지역 선택: 진료과 적합도 → 이름 가나다순). 병원 목록이 있을 때만
    """
    has_location = lat is not None and lon is not None
    picked = None if has_location else _clean_region(region)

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
            result["sort"] = "distance"
        elif picked:
            result["region"] = picked
            result["hospitals"] = find_emergency_by_region(picked, num_rows=top_k)
            result["sort"] = "name"

        return result

    result = {
        **dept,
        "type": "general",
        "region": None,
        "hospitals": [],
        "message": None
    }

    if not has_location and not picked:
        result["message"] = "위치 정보가 없어 근처 병원을 찾을 수 없습니다."
        return result

    if dept["department"] == "판단 보류" or not dept["dept_code"]:
        result["message"] = "증상만으로 진료과를 정하기 어려워 병원 검색을 생략했습니다."
        return result

    if picked:
        # 지역 직접 선택: 좌표가 없으므로 거리순 대신 진료과 적합도 → 이름 가나다순
        result["region"] = picked
        hospitals = _search_by_region(dept["dept_code"], picked)
        result["hospitals"] = _by_name(hospitals, top_k, dept["department"])
        result["sort"] = "name"
        if not result["hospitals"]:
            result["message"] = "선택한 지역에서 해당 진료과 병원을 찾지 못했습니다."
        return result

    region = coord_to_region(lat, lon)
    result["region"] = region

    if not region:
        result["message"] = "현재 위치의 행정구역을 확인할 수 없습니다."
        return result

    hospitals = _search_by_region(dept["dept_code"], region)
    result["hospitals"] = _nearest(hospitals, lat, lon, top_k, dept["department"])
    result["sort"] = "distance"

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
