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


def test_specialist_before_nearer_other_dept():
    hospitals = [
        _h("서울아트피부과의원", 37.5001),     # 가장 가깝지만 다른 과
        _h("성모예스내과의원", 37.5002),
        _h("경희대학교병원", 37.5005),
        _h("김표한신경과의원", 37.5010),       # 가장 멀지만 해당 과
    ]
    names = [h["name"] for h in rh._nearest(hospitals, 37.5, 127.0, 4, "신경과")]
    assert names == ["김표한신경과의원", "경희대학교병원", "서울아트피부과의원", "성모예스내과의원"]


def test_without_department_sorts_by_distance():
    hospitals = [_h("B신경과의원", 37.51), _h("A내과의원", 37.501)]
    names = [h["name"] for h in rh._nearest(hospitals, 37.5, 127.0, 2)]
    assert names == ["A내과의원", "B신경과의원"]
