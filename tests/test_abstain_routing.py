"""보류 응답·라우터 실패 처리 테스트 (Gemini 호출 없음):  python -m unittest tests.test_abstain_routing -v

- 라우터 실패(generate.route 내부 실패, app._route 예외)면 fallback=True가 붙는다
- 라우터 실패 + 확장 NONE(보류 상황 A)이면 진료과 추천을 숨긴다
- 라우터 정상 + NONE("소아과 추천" 같은 병원 행정 질문)이면 진료과 추천을 그대로 보여 준다
- 라우터 실패라도 상황 B(low_score·no_evidence)나 E1이면 기존대로
- 확장 프롬프트(SYS_QUERY) v2.1 규칙이 들어 있다
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.test_chat_emergency import ChatBase, DEPT_NORMAL  # noqa: E402

import generate  # noqa: E402

ROUTE_FAILED = {"intent": "medical", "query": "q", "reply": "", "fallback": True}
ROUTE_OK = {"intent": "medical", "query": "q", "reply": ""}
NONE_RESULT = {
    "answer": generate.MSG_NOT_ANSWERABLE,
    "insufficient": True,
    "sources": [],
    "reason": "not_answerable",
}


class GenerateRouteFallback(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(generate, "_client", object())
        p.start()
        self.addCleanup(p.stop)

    def test_call_error_marks_fallback(self):
        with mock.patch.object(generate, "_call", side_effect=RuntimeError("x")):
            r = generate.route("오늘 날씨 어때?")
        self.assertEqual(r, {"intent": "medical", "query": "오늘 날씨 어때?", "reply": "", "fallback": True})

    def test_unknown_intent_marks_fallback(self):
        with mock.patch.object(generate, "_call", return_value='{"intent": "weather"}'):
            self.assertTrue(generate.route("오늘 날씨 어때?").get("fallback"))

    def test_normal_route_has_no_fallback(self):
        with mock.patch.object(generate, "_call", return_value='{"intent": "medical", "query": "", "reply": ""}'):
            r = generate.route("머리가 아파요")
        self.assertNotIn("fallback", r)
        self.assertEqual(r["intent"], "medical")


class ChatRouterFailure(ChatBase):
    def test_route_failed_and_none_hides_dept(self):
        self.route.return_value = dict(ROUTE_FAILED)
        self.answer.return_value = dict(NONE_RESULT)
        d = self.post("파이썬 코드 짜줘")
        self.assertEqual(d["answer"], generate.MSG_NOT_ANSWERABLE)
        self.assertIsNone(d["hospital"])

    def test_route_exception_in_app_also_hides_dept(self):
        self.route.side_effect = RuntimeError("x")
        self.answer.return_value = dict(NONE_RESULT)
        d = self.post("파이썬 코드 짜줘")
        self.assertEqual(d["intent"], "medical")
        self.assertIsNone(d["hospital"])

    def test_route_ok_and_none_keeps_dept(self):
        # "소아과 추천" 같은 병원 행정 질문: 라우터가 정상이면 진료과 추천이 유용하다
        self.route.return_value = dict(ROUTE_OK)
        self.answer.return_value = dict(NONE_RESULT)
        d = self.post("근처 소아과 추천해 주세요")
        self.assertEqual(d["answer"], generate.MSG_NOT_ANSWERABLE)
        self.assertEqual(d["hospital"], DEPT_NORMAL)

    def test_route_failed_and_low_score_keeps_dept(self):
        self.route.return_value = dict(ROUTE_FAILED)
        self.answer.return_value = {
            "answer": generate.MSG_NO_EVIDENCE,
            "insufficient": True,
            "sources": [],
            "reason": "low_score",
        }
        d = self.post("손톱 밑이 이상하게 저려요")
        self.assertEqual(d["answer"], generate.MSG_NO_EVIDENCE)
        self.assertEqual(d["hospital"], DEPT_NORMAL)

    def test_route_failed_and_answered_keeps_dept(self):
        self.route.return_value = dict(ROUTE_FAILED)
        self.answer.return_value = {"answer": "답 [1].", "insufficient": False, "sources": [], "reason": None}
        d = self.post("감기 기운이 있어요")
        self.assertEqual(d["hospital"], DEPT_NORMAL)

    def test_route_failed_e1_keeps_emergency_hospital(self):
        self.route.return_value = dict(ROUTE_FAILED)
        self.answer.return_value = dict(NONE_RESULT)
        d = self.post("숨을 못 쉬겠어요")
        self.assertEqual(d["emergency"]["level"], "E1")
        self.assertIsNotNone(d["hospital"])
        self.assertTrue(d["hospital"]["needs_emergency"])
        self.assertNotIn(generate.MSG_NOT_ANSWERABLE, d["answer"])


class ExpansionPromptRules(unittest.TestCase):
    def test_insurance_rule_is_narrow(self):
        self.assertIn("보험 가입·청구·보장 범위", generate.SYS_QUERY)
        self.assertIn("증상·질병·치료를 묻는 부분이 있으면 NONE이 아닙니다", generate.SYS_QUERY)

    def test_drug_ingredient_and_practice_rules(self):
        self.assertIn("약의 주성분", generate.SYS_QUERY)
        self.assertIn("간호·투약·환자 관찰", generate.SYS_QUERY)

    def test_parse_still_handles_none_and_lines(self):
        q = "질문"
        self.assertEqual(generate.parse_expansion("NONE", q), [])
        self.assertEqual(generate.parse_expansion("ko: 무릎 부종\nen: knee swelling", q),
                         [q, "무릎 부종", "knee swelling"])


if __name__ == "__main__":
    unittest.main()


class NoticeDefaultOff(ChatBase):
    """EMERGENCY_NOTICE_IN_ANSWER 기본값 0: 안내는 emergency 필드에만 있고 answer 본문에는 붙지 않는다 (프론트가 그림 → 중복 방지)."""

    @classmethod
    def setUpClass(cls):
        # 환경변수 없이 서버 모듈을 새로 import했을 때의 기본값 (이 프로세스의 모듈 상태는 건드리지 않도록 별도 프로세스)
        import os
        import subprocess

        env = {k: v for k, v in os.environ.items() if k != "EMERGENCY_NOTICE_IN_ANSWER"}
        root = Path(__file__).resolve().parent.parent
        out = subprocess.run(
            [sys.executable, "-c", "from backend import app; print(app.EMERGENCY_NOTICE_IN_ANSWER)"],
            cwd=root, env=env, capture_output=True, text=True, check=True,
        )
        cls.default = out.stdout.strip().splitlines()[-1] == "True"

    def setUp(self):
        super().setUp()
        from backend import app as app_mod

        p = mock.patch.object(app_mod, "EMERGENCY_NOTICE_IN_ANSWER", self.default)
        p.start()
        self.addCleanup(p.stop)

    def test_default_is_off(self):
        self.assertFalse(self.default)

    def test_e1_notice_only_in_emergency_field(self):
        self.route.return_value = dict(ROUTE_OK)
        self.answer.return_value = {"answer": "답 [1].", "insufficient": False, "sources": [], "reason": None}
        d = self.post("숨을 못 쉬겠어요")
        self.assertEqual(d["emergency"]["level"], "E1")
        self.assertEqual(d["answer"], "답 [1].")
        for n in d["emergency"]["notices"]:
            self.assertNotIn(n["text"], d["answer"])
