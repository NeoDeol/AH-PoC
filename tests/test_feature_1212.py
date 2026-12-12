"""기능 마무리 (2026-12-12) 테스트:  python -m pytest tests/test_feature_1212.py

1. 증례 분리 표시: sources 각 항목에 evidence_group("confirmed" | "case")을 덧붙인다 (기존 필드·번호 그대로).
   증례 포함 / 증례만 / 증례 없음 세 경우.
2. 지역 직접 선택: /api/hospitals가 좌표 없이 region({sido, sigungu})으로도 검색한다.
   위치 거부 → 지역 선택 → 결과, 0건 안내, 좌표가 있으면 좌표 우선, 정렬 기준(sort) 표시.
외부 API(NMC·카카오·Gemini)는 모두 mock.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import generate  # noqa: E402
from backend import app as app_mod  # noqa: E402
from backend import emergency as em  # noqa: E402
from backend import evidence as ev  # noqa: E402
from backend import recommend_hospital as rh  # noqa: E402

DEPT = {"department": "신경과", "dept_code": "D003", "reason": "두통", "needs_emergency": False}
REGION = {"sido": "서울특별시", "sigungu": "강남구"}


def _src(num, src, c_id, cited=True):
    return {"num": num, "src": src, "ds": "esstl", "c_id": c_id, "cited": cited, "text": "본문"}


class EvidenceGroups(unittest.TestCase):
    def setUp(self):
        # 학술지 문서 esstl/100 은 증례, esstl/200 은 원저
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump({"esstl/100_1": True, "esstl/200_1": False}, f)
        f.close()
        self.addCleanup(lambda: Path(f.name).unlink())
        ev.load_case_labels(f.name)
        self.addCleanup(lambda: ev.load_case_labels(None))

    def test_case_included(self):
        s = ev.attach_evidence([_src(1, "who", "1"), _src(2, "KJM", "100_1"), _src(3, "KJM", "200_1")])
        self.assertEqual([x["evidence_type"] for x in s], ["T4", "T3", "T2"])
        self.assertEqual([x["evidence_group"] for x in s], ["confirmed", "case", "confirmed"])
        self.assertEqual([x["num"] for x in s], [1, 2, 3])  # 번호는 그대로 (본문 [n]과 일치)

    def test_case_only(self):
        s = ev.attach_evidence([_src(1, "KSEM", "100_2")])  # 같은 문서의 다른 조각도 증례
        self.assertEqual((s[0]["evidence_type"], s[0]["evidence_group"]), ("T3", "case"))

    def test_no_case(self):
        srcs = [_src(i, src, str(i)) for i, src in enumerate(
            ["Cochrane Library", "KJG", "who", "Harrison-21", "medlineplus", "wikidoc"], 1)]
        s = ev.attach_evidence(srcs)
        self.assertEqual([x["evidence_type"] for x in s], ["T1", "T2", "T4", "T5", "T6", "T7"])
        self.assertTrue(all(x["evidence_group"] == "confirmed" for x in s))

    def test_without_case_labels_journals_are_confirmed(self):
        ev.load_case_labels(None)
        s = ev.attach_evidence([_src(1, "KJM", "100_1")])
        self.assertEqual((s[0]["evidence_type"], s[0]["evidence_group"]), ("T2", "confirmed"))


class ChatSourcesField(unittest.TestCase):
    """/api/chat: 응답 최상위 키는 그대로, sources 항목에 evidence_group만 늘어난다."""

    def setUp(self):
        self.client = TestClient(app_mod.app)
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump({"esstl/100_1": True}, f)
        f.close()
        self.addCleanup(lambda: Path(f.name).unlink())
        ev.load_case_labels(f.name)
        self.addCleanup(lambda: ev.load_case_labels(None))
        for p in [
            mock.patch.object(generate, "_client", object()),
            mock.patch.object(app_mod.search, "_index", object()),
            mock.patch.object(em, "gemini_classify", lambda t: []),
            mock.patch.object(generate, "route", mock.Mock(return_value={"intent": "medical", "query": "q", "reply": ""})),
            mock.patch.object(app_mod, "_dept_part", mock.Mock(return_value=None)),
        ]:
            p.start()
            self.addCleanup(p.stop)
        app_mod._histories.clear()

    def _chat(self, sources):
        ans = {"answer": "본문 [1] [2].", "insufficient": False, "sources": sources, "reason": None}
        with mock.patch.object(generate, "answer", mock.Mock(return_value=ans)):
            r = self.client.post("/api/chat", json={"message": "두통이 있어요", "session_id": self.id()[-60:]})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_three_cases(self):
        cases = {
            "증례 포함": ([_src(1, "who", "1"), _src(2, "KJM", "100_1")], ["confirmed", "case"]),
            "증례만": ([_src(1, "KJM", "100_1")], ["case"]),
            "증례 없음": ([_src(1, "who", "1"), _src(2, "wikidoc", "2")], ["confirmed", "confirmed"]),
        }
        for name, (srcs, groups) in cases.items():
            with self.subTest(name):
                d = self._chat(srcs)
                self.assertEqual(set(d), {"answer", "insufficient", "sources", "hospital", "intent", "emergency"})
                self.assertEqual([s["evidence_group"] for s in d["sources"]], groups)
                self.assertEqual([s["num"] for s in d["sources"]], [s["num"] for s in srcs])
                for s in d["sources"]:  # 기존 필드 유지
                    self.assertIn("evidence_type", s)
                    self.assertIn("evidence_label", s)


def _h(name, kind="C", lat=37.5, lon=127.0):
    return {"name": name, "addr": "서울특별시 강남구", "tel": "02", "lat": lat, "lon": lon, "kind": kind}


class FindNearbyRegion(unittest.TestCase):
    def test_region_general_sorted_by_relevance_then_name(self):
        found = [_h("하늘의원"), _h("가나내과의원"), _h("다라신경과의원"), _h("나나신경과의원"), _h("마바요양병원", "D")]
        with mock.patch.object(rh, "find_hospitals", return_value=found) as fh, \
                mock.patch.object(rh, "coord_to_region") as c2r:
            r = rh.find_nearby(dict(DEPT), region=dict(REGION))
        c2r.assert_not_called()  # 좌표가 없으니 역지오코딩을 하지 않는다
        self.assertEqual(fh.call_args.kwargs["region"], REGION)
        self.assertEqual(r["sort"], "name")
        self.assertEqual(r["region"], REGION)
        self.assertEqual([h["name"] for h in r["hospitals"]], ["나나신경과의원", "다라신경과의원", "하늘의원", "마바요양병원"])
        self.assertTrue(all(h["distance_km"] is None for h in r["hospitals"]))
        self.assertIsNone(r["message"])

    def test_region_zero_results_message(self):
        with mock.patch.object(rh, "find_hospitals", return_value=[]):
            r = rh.find_nearby(dict(DEPT), region={"sido": "세종특별자치시", "sigungu": ""})
        self.assertEqual(r["hospitals"], [])
        self.assertEqual(r["message"], "선택한 지역에서 해당 진료과 병원을 찾지 못했습니다.")

    def test_region_emergency(self):
        er = [{"name": "가병원", "addr": "a", "tel": "t", "lat": 1.0, "lon": 2.0, "distance_km": None}]
        with mock.patch.object(rh, "find_emergency_by_region", return_value=er) as fe, \
                mock.patch.object(rh, "find_emergency") as fnear:
            r = rh.find_nearby({**DEPT, "needs_emergency": True}, region=dict(REGION))
        fnear.assert_not_called()
        fe.assert_called_once()
        self.assertEqual((r["type"], r["sort"], r["hospitals"]), ("emergency", "name", er))
        self.assertIn("119", r["message"])

    def test_coords_win_over_region(self):
        with mock.patch.object(rh, "coord_to_region", return_value={"sido": "부산광역시", "sigungu": "중구"}), \
                mock.patch.object(rh, "find_hospitals", return_value=[_h("가신경과의원", lat=35.1, lon=129.0)]) as fh:
            r = rh.find_nearby(dict(DEPT), 35.1, 129.0, region=dict(REGION))
        self.assertEqual(fh.call_args.kwargs["region"]["sido"], "부산광역시")
        self.assertEqual(r["sort"], "distance")
        self.assertIsNotNone(r["hospitals"][0]["distance_km"])

    def test_no_location_no_region_unchanged(self):
        r = rh.find_nearby(dict(DEPT))
        self.assertEqual(r["message"], "위치 정보가 없어 근처 병원을 찾을 수 없습니다.")
        self.assertNotIn("sort", r)

    def test_dept_undecided_with_region(self):
        r = rh.find_nearby({"department": "판단 보류", "dept_code": None, "reason": "", "needs_emergency": False},
                           region=dict(REGION))
        self.assertEqual(r["message"], "증상만으로 진료과를 정하기 어려워 병원 검색을 생략했습니다.")


class HospitalsEndpointRegion(unittest.TestCase):
    """위치 거부 → 지역 선택 → 결과 표시 (프론트가 보내는 요청 모양 그대로)."""

    def setUp(self):
        self.client = TestClient(app_mod.app)

    def test_location_denied_then_region_search(self):
        found = [_h("나나신경과의원")]
        with mock.patch.object(rh, "find_hospitals", return_value=found), \
                mock.patch.object(rh, "coord_to_region") as c2r:
            r = self.client.post("/api/hospitals", json={**DEPT, "region": REGION, "lang": "en"})
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        c2r.assert_not_called()
        self.assertEqual((d["sort"], d["region"]), ("name", REGION))
        self.assertEqual(d["hospitals"][0]["name"], "나나신경과의원")  # 병원 이름은 번역하지 않는다

    def test_region_zero_results_localized(self):
        with mock.patch.object(rh, "find_hospitals", return_value=[]):
            r = self.client.post("/api/hospitals", json={**DEPT, "region": REGION, "lang": "ja"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["message"], "選択した地域に該当する診療科の病院が見つかりませんでした。")

    def test_coordinate_call_shape_unchanged(self):
        fake = mock.Mock(return_value={"hospitals": [], "message": None})
        with mock.patch.object(rh, "find_nearby", fake):
            self.client.post("/api/hospitals", json={**DEPT, "lat": 37.5, "lon": 127.0})
        self.assertEqual(fake.call_args.args[1:], (37.5, 127.0))
        self.assertNotIn("region", fake.call_args.kwargs)

    def test_bad_region_rejected(self):
        r = self.client.post("/api/hospitals", json={**DEPT, "region": {"sido": "", "sigungu": "강남구"}})
        self.assertEqual(r.status_code, 422)
        r = self.client.post("/api/hospitals", json={**DEPT, "region": {"sido": "가" * 31}})
        self.assertEqual(r.status_code, 422)


if __name__ == "__main__":
    unittest.main()
