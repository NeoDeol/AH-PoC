"""병원 추천 순위: 진료과목(QD) 검색 결과에서 이름으로 전문 과목을 구분해 먼저 보여주는지 확인한다.

실행: PYTHONPATH=. python -m pytest tests/test_hospital_relevance.py
(backend.recommend_hospital은 import 시 루트 .env의 API 키가 필요하다)
"""
import pytest

rh = pytest.importorskip("backend.recommend_hospital")


@pytest.mark.parametrize(
    "name, expected",
    [
        ("몸편한신경과의원", {"신경과"}),
        ("독수리신경외과의원", {"신경외과"}),        # '신경과'로 세지 않는다
        ("OO정형외과의원", {"정형외과"}),            # 안의 '외과'를 따로 세지 않는다
        ("OO신경내과의원", {"신경과"}),              # 옛 이름
        ("OO신경정신과의원", {"정신건강의학과"}),
        ("OO소아과의원", {"소아청소년과"}),
        ("서울아트피부과의원", {"피부과"}),
        ("경희대학교병원", set()),
        ("OO내과·가정의학과의원", {"내과", "가정의학과"}),
    ],
)
def test_depts_in_name(name, expected):
    assert rh._depts_in_name(name) == expected


def _h(name, lat):
    return {"name": name, "addr": "", "tel": "", "lat": lat, "lon": 127.0}


def test_other_dept_clinics_excluded():
    hospitals = [
        _h("서울아트피부과의원", 37.5001),     # 가장 가깝지만 다른 과 → 제외
        _h("성모예스내과의원", 37.5002),       # 다른 과 → 제외
        _h("연세사랑의원", 37.5005),           # 상호명에 과 없음
        _h("김표한신경과의원", 37.5010),       # 가장 멀지만 해당 과
    ]
    names = [h["name"] for h in rh._nearest(hospitals, 37.5, 127.0, 5, "신경과")]
    assert names == ["김표한신경과의원", "연세사랑의원"]


@pytest.mark.parametrize(
    "name, kind, department, expected",
    [
        ("경희대학교병원", "A", "신경과", 0),          # 종합병원은 전문 의원과 같은 순위
        ("연세사랑의원", "C", "신경과", 1),
        ("베스트내과의원", "C", "신경과", 2),
        ("용인서울요양병원", "D", "신경과", 3),        # 요양병원은 맨 뒤
        ("굿모닝한방병원", "E", "신경과", 3),
        ("OO신경과요양병원", "D", "신경과", 3),        # 이름에 과가 있어도 요양병원은 맨 뒤
        ("조영준치과의원", "N", "구강악안면외과", 0),  # 구강악안면외과는 치과 인정
        ("경희대학교치과병원", "M", "구강악안면외과", 0),
        ("조영준치과의원", "N", "치과", 0),
    ],
)
def test_relevance_by_kind(name, kind, department, expected):
    assert rh._relevance({"name": name, "kind": kind}, department) == expected


def test_general_hospital_ranks_with_specialists_by_distance():
    hospitals = [
        {**_h("토마스신경과의원", 37.52), "kind": "C"},
        {**_h("용인서울요양병원", 37.5001), "kind": "D"},
        {**_h("경희대학교병원", 37.507), "kind": "A"},
        {**_h("연세사랑의원", 37.508), "kind": "C"},
    ]
    names = [h["name"] for h in rh._nearest(hospitals, 37.5, 127.0, 4, "신경과")]
    assert names == ["경희대학교병원", "토마스신경과의원", "연세사랑의원", "용인서울요양병원"]


def test_without_department_sorts_by_distance():
    hospitals = [_h("B신경과의원", 37.51), _h("A내과의원", 37.501)]
    names = [h["name"] for h in rh._nearest(hospitals, 37.5, 127.0, 2)]
    assert names == ["A내과의원", "B신경과의원"]
