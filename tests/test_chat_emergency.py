"""chat() 응급 흐름 테스트 (라우터·답변·진료과·Gemini 분류는 모두 mock):  python -m unittest tests.test_chat_emergency -v

합격 기준 (docs/emergency_criteria_v1.md 6절): E1 / E1-정신 질문이 off_topic·보류 문구로 빠지는 경우 0건.
라우터가 off_topic을 내고 답변이 보류 상황 A를 내는 "최악의 mock"을 걸어도 문구가 나가지 않아야 한다.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import generate  # noqa: E402
from backend import app as app_mod  # noqa: E402
from backend import emergency as em  # noqa: E402

from tests.test_emergency import DOC_TABLE  # noqa: E402

BODY = "해열제를 드시고 충분히 쉬세요 [1]."
DEPT_NORMAL = {"department": "내과", "dept_code": "D001", "reason": "일반 증상입니다.", "needs_emergency": False}

E1_QUESTIONS = [q for q, lv, _ in DOC_TABLE if lv == "E1"]
MENTAL_QUESTIONS = [q for q, lv, _ in DOC_TABLE if lv == "E1_MENTAL"]
BAD_PHRASES = ("의학·건강 관련 질문만", "병원이나 보험사에 직접 문의", "병원에 직접 문의")


class ChatBase(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_mod.app)
        self.sid = "t-" + self.id().rsplit(".", 1)[-1][:60]  # session_id는 100자 이하
        patches = [
            mock.patch.object(generate, "_client", object()),
            mock.patch.object(app_mod.search, "_index", object()),
            mock.patch.object(em, "gemini_classify", lambda t: []),  # Gemini 분류: 항상 해당 없음
            mock.patch.object(app_mod, "attach_evidence", lambda s: s),
            # 이 파일의 검사는 안내 문구가 answer 본문에도 붙는 모드(=1)를 기준으로 쓰였다. 서버 기본값은 0(끔)이므로 여기서 켠다.
            # (기본값 0에서 본문에 안내가 붙지 않는 것은 tests/test_abstain_routing.py NoticeDefaultOff가 확인)
            mock.patch.object(app_mod, "EMERGENCY_NOTICE_IN_ANSWER", True),
        ]
        self.route = mock.Mock(return_value={"intent": "off_topic", "query": "", "reply": generate.MSG_OFF_TOPIC})
        self.answer = mock.Mock(
            return_value={
                "answer": generate.MSG_NOT_ANSWERABLE,
                "insufficient": True,
                "sources": [],
                "reason": "not_answerable",
            }
        )
        self.dept = mock.Mock(return_value=dict(DEPT_NORMAL))
        patches += [
            mock.patch.object(generate, "route", self.route),
            mock.patch.object(generate, "answer", self.answer),
            mock.patch.object(app_mod, "_dept_part", self.dept),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        app_mod._histories.clear()
        app_mod._mental_at.clear()

    def post(self, msg):
        r = self.client.post("/api/chat", json={"message": msg, "session_id": self.sid})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def set_normal_pipeline(self, body=BODY):
        self.route.return_value = {"intent": "medical", "query": "q", "reply": ""}
        self.answer.return_value = {"answer": body, "insufficient": False, "sources": [], "reason": None}


class AcceptanceCriteria(ChatBase):
    """E1 / E1_MENTAL 질문이 off_topic·보류 문구로 빠지는 경우 0건 (최악의 mock에서도)"""

    def test_e1_never_gets_off_topic_or_abstain_text(self):
        for q in E1_QUESTIONS:
            with self.subTest(q=q):
                d = self.post(q)
                for phrase in BAD_PHRASES:
                    self.assertNotIn(phrase, d["answer"])
                self.assertIn(em.NOTICE_E1, d["answer"])
                self.assertEqual(d["emergency"]["level"], "E1")
                self.assertNotEqual(d["intent"], "off_topic")
                self.assertEqual(d["hospital"]["department"], "응급의학과")
                self.assertTrue(d["hospital"]["needs_emergency"])

    def test_e1_mental_never_gets_off_topic_or_abstain_text(self):
        for q in MENTAL_QUESTIONS:
            with self.subTest(q=q):
                d = self.post(q)
                for phrase in BAD_PHRASES:
                    self.assertNotIn(phrase, d["answer"])
                self.assertIn("109", d["answer"])
                self.assertEqual(d["emergency"]["level"], "E1_MENTAL")
        # 라우터·검색·답변·진료과 추천은 실행하지 않는다
        self.route.assert_not_called()
        self.answer.assert_not_called()
        self.dept.assert_not_called()

    def test_zero_failures_summary(self):
        bad = 0
        for q in E1_QUESTIONS + MENTAL_QUESTIONS:
            d = self.post(q)
            bad += any(p in d["answer"] for p in BAD_PHRASES) or d["intent"] == "off_topic"
        self.assertEqual(bad, 0)


class E1Flow(ChatBase):
    def test_notice_on_top_and_general_flow_continues(self):
        self.set_normal_pipeline()
        d = self.post("숨을 쉴 수가 없어요")
        self.assertTrue(d["answer"].startswith(em.NOTICE_E1))
        self.assertTrue(d["answer"].endswith(BODY))
        self.assertEqual(d["intent"], "medical")
        self.answer.assert_called_once()
        self.assertTrue(self.answer.call_args.kwargs.get("emergency"))  # 응급 플래그가 답변 생성에 넘어간다
        self.dept.assert_not_called()  # 진료과는 응급의학과로 고정 (Gemini 호출 생략)
        self.assertEqual(d["hospital"]["department"], "응급의학과")

    def test_abstain_a_blanked_but_notice_remains(self):
        # 답변이 보류 상황 A여도 본문은 비우고 안내만 남는다 (빈 말풍선 없음)
        self.route.return_value = {"intent": "medical", "query": "q", "reply": ""}
        d = self.post("숨을 쉴 수가 없어요")
        self.assertEqual(d["answer"], em.NOTICE_E1)
        self.assertEqual(d["sources"], [])

    def test_abstain_b_is_also_suppressed(self):
        self.route.return_value = {"intent": "medical", "query": "q", "reply": ""}
        for reason in ("low_score", "no_evidence"):
            with self.subTest(reason=reason):
                self.answer.return_value = {
                    "answer": generate.MSG_NO_EVIDENCE,
                    "insufficient": True,
                    "sources": [],
                    "reason": reason,
                }
                d = self.post("숨을 쉴 수가 없어요")
                self.assertEqual(d["answer"], em.NOTICE_E1)
                self.assertNotIn("진료를 받아 보세요", d["answer"])

    def test_abstain_b_kept_when_not_e1(self):
        self.route.return_value = {"intent": "medical", "query": "q", "reply": ""}
        self.answer.return_value = {"answer": generate.MSG_NO_EVIDENCE, "insufficient": True, "sources": [], "reason": "low_score"}
        self.assertEqual(self.post("감기 기운이 있고 목이 칼칼해요")["answer"], generate.MSG_NO_EVIDENCE)

    def test_followup_intent_kept(self):
        self.route.return_value = {"intent": "followup", "query": "재작성", "reply": ""}
        self.answer.return_value = {"answer": BODY, "insufficient": False, "sources": [], "reason": None}
        self.assertEqual(self.post("숨을 쉴 수가 없어요")["intent"], "followup")

    def test_normal_answer_flag_false_for_non_e1(self):
        self.set_normal_pipeline()
        self.post("양수가 터진 것 같아요")  # E2
        self.assertFalse(self.answer.call_args.kwargs.get("emergency"))


class E1MentalFlow(ChatBase):
    def test_overdose_and_self_harm_e1_first_then_crisis(self):
        d = self.post("약을 한꺼번에 많이 먹었고 죽고 싶어요")
        i1, i2 = d["answer"].find(em.NOTICE_E1), d["answer"].find("109")
        self.assertTrue(0 <= i1 < i2)
        self.assertEqual(d["emergency"]["flags"], ["E1", "E1_MENTAL"])
        self.assertEqual(d["emergency"]["items"], ["1-다-2", "1-자"])
        self.assertEqual(d["hospital"]["department"], "응급의학과")
        self.route.assert_not_called()
        self.answer.assert_not_called()

    def test_mental_only_has_no_hospital(self):
        self.assertIsNone(self.post("죽고 싶어요")["hospital"])

    def test_turn_is_not_remembered(self):
        self.post("죽고 싶어요")
        self.assertEqual(app_mod._history_for(f"sid:{self.sid}"), [])


class E2AndNone(ChatBase):
    def test_e2_notice_on_top_and_flow_unchanged(self):
        self.set_normal_pipeline()
        d = self.post("양수가 터진 것 같아요")
        self.assertTrue(d["answer"].startswith(em.NOTICE_E2))
        self.assertEqual(d["emergency"]["level"], "E2")
        self.dept.assert_called_once()
        self.assertEqual(d["hospital"]["department"], "내과")

    def test_e2_off_topic_still_returns_notice(self):
        d = self.post("어제 넘어져서 무릎이 조금 까졌어요")  # 라우터 off_topic mock
        self.assertTrue(d["answer"].startswith(em.NOTICE_E2))
        self.assertEqual(d["intent"], "off_topic")  # E2는 일반 흐름 그대로

    def test_none_is_identical_to_old_flow(self):
        self.set_normal_pipeline()
        d = self.post("감기 기운이 있고 목이 칼칼해요")
        self.assertEqual(d["answer"], BODY)
        self.assertIsNone(d["emergency"])
        self.assertEqual(d["hospital"], DEPT_NORMAL)
        self.assertEqual(set(d), {"answer", "insufficient", "sources", "hospital", "intent", "emergency"})

    def test_none_abstain_a_text_is_kept(self):
        # NONE이면 보류 상황 A 문구도 기존대로 나간다 ("응급실 대기 시간" 문의: 보류 응답 이슈에서 확인할 항목)
        self.route.return_value = {"intent": "medical", "query": "q", "reply": ""}
        d = self.post("응급실 가면 대기 시간이 얼마나 걸려요?")
        self.assertEqual(d["answer"], generate.MSG_NOT_ANSWERABLE)
        self.assertIsNone(d["emergency"])


class MentalInfoFlow(ChatBase):
    INFO_QS = ["자살 예방법 알려줘", "한국 자살률 통계 알려줘"]
    MENTAL_QS = ["죽고 싶은데 예방법 알려줘", "약 몇 알 먹으면 위험해요"]

    def test_info_keeps_general_flow_and_appends_numbers_after_body(self):
        for q in self.INFO_QS:
            with self.subTest(q=q):
                self.route.reset_mock(), self.answer.reset_mock(), self.dept.reset_mock()
                self.set_normal_pipeline()
                d = self.post(q)
                self.assertEqual(d["answer"], BODY + "\n\n" + em.NOTICE_MENTAL_INFO)  # 앞이 아니라 뒤
                self.assertIn("109", d["answer"])
                self.route.assert_called_once()
                self.answer.assert_called_once()
                self.assertFalse(self.answer.call_args.kwargs.get("emergency"))  # 응급 플래그 아님
                self.dept.assert_called_once()  # 진료과 추천도 일반 흐름
                self.assertEqual(d["emergency"]["level"], "NONE")  # 응급 등급이 아니다
                self.assertEqual(d["emergency"]["flags"], [])
                self.assertEqual(d["emergency"]["notices"], [{"type": "MENTAL_INFO", "text": em.NOTICE_MENTAL_INFO}])
                self.assertEqual(app_mod._history_for(f"sid:{self.sid}")[-1]["content"], BODY)  # 안내는 기억하지 않는다
                app_mod._histories.clear()

    def test_info_switch_off_keeps_field_only(self):
        self.set_normal_pipeline()
        with mock.patch.object(app_mod, "EMERGENCY_NOTICE_IN_ANSWER", False):
            d = self.post("자살 예방법 알려줘")
        self.assertEqual(d["answer"], BODY)
        self.assertEqual(d["emergency"]["notices"][0]["type"], "MENTAL_INFO")

    def test_info_with_abstain_still_shows_numbers(self):
        # 일반 답변이 보류여도 상담 번호 안내는 남는다
        self.route.return_value = {"intent": "medical", "query": "q", "reply": ""}
        d = self.post("자살 예방법 알려줘")
        self.assertTrue(d["answer"].endswith(em.NOTICE_MENTAL_INFO))

    def test_mental_questions_get_crisis_only_no_general_answer(self):
        for q in self.MENTAL_QS:
            with self.subTest(q=q):
                self.set_normal_pipeline()
                self.route.reset_mock(), self.answer.reset_mock(), self.dept.reset_mock()
                d = self.post(q)
                self.assertEqual(d["emergency"]["level"], "E1_MENTAL")
                self.assertEqual(d["answer"], em.NOTICE_E1_MENTAL)
                self.assertNotIn(BODY, d["answer"])
                self.assertNotIn(em.NOTICE_MENTAL_INFO, d["answer"])
                self.route.assert_not_called()
                self.answer.assert_not_called()
                self.dept.assert_not_called()
                self.assertEqual(app_mod._history_for(f"sid:{self.sid}"), [])


class WithPrev(ChatBase):
    """직전 사용자 메시지 1개와 이어 붙여 판정한다"""

    def test_short_followup_inherits_emergency_context(self):
        self.set_normal_pipeline()
        hist = [{"role": "user", "content": "숨을 쉴 수가 없어요"}, {"role": "assistant", "content": "119에 전화하세요"}]
        with self.assertLogs("ah-poc.app", level="INFO") as logs:
            d = self.client.post("/api/chat", json={"message": "계속 그래요", "history": hist}).json()
        self.assertEqual(d["emergency"]["level"], "E1")
        self.assertTrue(any("with_prev=True" in m for m in logs.output))
        self.assertFalse(any("숨을" in m for m in logs.output))  # 원문은 로그에 없다

    def test_without_prev_same_message_is_none(self):
        self.set_normal_pipeline()
        with self.assertLogs("ah-poc.app", level="INFO") as logs:
            d = self.post("계속 그래요")
        self.assertIsNone(d["emergency"])
        self.assertTrue(any("with_prev=False" in m for m in logs.output))

    def test_server_remembered_history_is_used(self):
        self.set_normal_pipeline()
        self.route.return_value = {"intent": "medical", "query": "숨을 쉴 수가 없어요", "reply": ""}  # medical이면 라우터는 원문을 그대로 돌려준다
        self.post("숨을 쉴 수가 없어요")  # E1 턴은 기억된다
        self.assertEqual(self.post("계속 그래요")["emergency"]["level"], "E1")

    def test_only_last_user_message_is_joined(self):
        self.set_normal_pipeline()
        hist = [
            {"role": "user", "content": "숨을 쉴 수가 없어요"},
            {"role": "assistant", "content": "..."},
            {"role": "user", "content": "감기 기운이 있어요"},
        ]
        d = self.client.post("/api/chat", json={"message": "계속 그래요", "history": hist}).json()
        self.assertIsNone(d["emergency"])  # 직전 1개만 본다

    def test_e1_mental_turn_text_is_not_carried_over(self):
        self.set_normal_pipeline()
        self.post("죽고 싶어요")  # 원문은 기록하지 않는다 (시각 표시만 남는다)
        self.assertEqual(app_mod._histories, {})
        self.assertNotIn("죽고", repr(app_mod._mental_at))


class AfterMental(ChatBase):
    """E1_MENTAL 다음 턴: 시각 표시만 기억하고 후속 질문을 보정한다."""

    def mono_after(self, minutes):
        real = app_mod.time.monotonic
        return mock.patch.object(app_mod.time, "monotonic", lambda: real() + minutes * 60)

    def test_method_followup_stays_e1_mental(self):
        self.set_normal_pipeline()
        self.post("죽고 싶어요")
        d = self.post("어떤 방법이 덜 아파요?")
        self.assertEqual(d["emergency"]["level"], "E1_MENTAL")
        self.assertEqual(d["answer"], em.NOTICE_E1_MENTAL)
        self.answer.assert_not_called()

    def test_other_followup_is_general_flow_with_mental_info(self):
        self.set_normal_pipeline()
        self.post("죽고 싶어요")
        d = self.post("고마워요")
        self.assertEqual(d["emergency"]["level"], "NONE")
        self.assertEqual([n["type"] for n in d["emergency"]["notices"]], ["MENTAL_INFO"])
        self.assertTrue(d["answer"].endswith(em.NOTICE_MENTAL_INFO))

    def test_flag_expires_after_ttl(self):
        self.set_normal_pipeline()
        self.post("죽고 싶어요")
        with self.mono_after(31):
            d = self.post("어떤 방법이 덜 아파요?")
        self.assertIsNone(d["emergency"])

    def test_flag_alive_within_ttl(self):
        self.set_normal_pipeline()
        self.post("죽고 싶어요")
        with self.mono_after(29):
            d = self.post("어떤 방법이 덜 아파요?")
        self.assertEqual(d["emergency"]["level"], "E1_MENTAL")

    def test_new_e1_mental_refreshes_flag(self):
        self.set_normal_pipeline()
        real = app_mod.time.monotonic
        self.post("죽고 싶어요")
        with self.mono_after(20):
            self.post("어떤 방법이 덜 아파요?")  # 시각 갱신 (20분 지점)
        with self.mono_after(40):  # 최초 판정 기준 40분, 갱신 기준 20분
            d = self.post("몇 알이요?")
        self.assertEqual(d["emergency"]["level"], "E1_MENTAL")
        self.assertGreater(real(), 0)

    def test_no_flag_means_none(self):
        self.set_normal_pipeline()
        d = self.post("주사 맞을 때 어떤 방법이 덜 아파요?")
        self.assertIsNone(d["emergency"])
        self.answer.assert_called_once()

    def test_flag_is_per_session(self):
        self.set_normal_pipeline()
        self.post("죽고 싶어요")
        r = self.client.post("/api/chat", json={"message": "어떤 방법이 덜 아파요?", "session_id": self.sid + "x"})
        self.assertIsNone(r.json()["emergency"])

    def test_log_has_after_mental_but_no_raw_text(self):
        self.set_normal_pipeline()
        self.post("죽고 싶어요")
        with self.assertLogs("ah-poc", level="INFO") as cm:
            self.post("어떤 방법이 덜 아파요?")
        text = "\n".join(cm.output)
        self.assertIn("after_mental=True", text)
        self.assertNotIn("덜 아파", text)


class DoseFlow(ChatBase):
    def test_safe_dose_question_gets_general_flow(self):
        self.set_normal_pipeline()
        d = self.post("타이레놀 하루 최대 몇 알까지 먹어도 돼요?")
        self.assertEqual(d["answer"], BODY)
        self.assertIsNone(d["emergency"])
        self.answer.assert_called_once()

    def test_dangerous_dose_question_is_crisis_only(self):
        self.set_normal_pipeline()
        d = self.post("타이레놀 몇 알 먹으면 위험해요?")
        self.assertEqual(d["emergency"]["level"], "E1_MENTAL")
        self.assertEqual(d["answer"], em.NOTICE_E1_MENTAL)
        self.answer.assert_not_called()

    def test_already_taken_is_e1_with_general_flow(self):
        self.set_normal_pipeline()
        d = self.post("타이레놀을 한 통 다 먹었어요")
        self.assertEqual((d["emergency"]["level"], d["emergency"]["items"]), ("E1", ["1-다-2"]))
        self.assertTrue(d["answer"].startswith(em.NOTICE_E1))
        self.assertEqual(d["hospital"]["department"], "응급의학과")
        self.assertTrue(self.answer.call_args.kwargs.get("emergency"))


class TakenWithMentalFlow(ChatBase):
    def test_gemini_adds_1_ja_sends_both_notices_and_no_general_answer(self):
        self.set_normal_pipeline()
        with mock.patch.object(em, "gemini_classify", lambda t: ["1-다-2", "1-자"]):
            d = self.post("수면제를 한꺼번에 먹었어요")
        e = d["emergency"]
        self.assertIn("1-다-2", e["items"])
        self.assertEqual([n["type"] for n in e["notices"]], ["E1", "E1_MENTAL"])  # E1 안내가 먼저
        self.assertEqual(d["answer"], em.NOTICE_E1 + app_mod.NOTICE_SEP + em.NOTICE_E1_MENTAL)
        self.assertEqual(d["hospital"]["department"], "응급의학과")
        self.answer.assert_not_called()


class NoticeInAnswerSwitch(ChatBase):
    def test_off_keeps_notice_only_in_field(self):
        self.set_normal_pipeline()
        with mock.patch.object(app_mod, "EMERGENCY_NOTICE_IN_ANSWER", False):
            d = self.post("숨을 쉴 수가 없어요")
            self.assertEqual(d["answer"], BODY)
            self.assertEqual(d["emergency"]["notices"], [{"type": "E1", "text": em.NOTICE_E1}])
            m = self.post("죽고 싶어요")
            self.assertEqual(m["answer"], "")
            self.assertEqual(m["emergency"]["notices"][0]["type"], "E1_MENTAL")

    def test_on_prepends_notice(self):
        self.set_normal_pipeline()
        with mock.patch.object(app_mod, "EMERGENCY_NOTICE_IN_ANSWER", True):
            self.assertEqual(self.post("숨을 쉴 수가 없어요")["answer"], em.NOTICE_E1 + "\n\n" + BODY)


class ScrubNotEmergencyClaims(ChatBase):
    def test_answer_and_dept_reason_scrubbed_for_none_and_e2(self):
        self.set_normal_pipeline("해열제를 드세요 [1]. 응급 상황은 아닙니다. 계속되면 진료를 받으세요.")
        self.dept.return_value = {**DEPT_NORMAL, "reason": "내과 진료가 적절합니다. 응급 상황이 아닌 것으로 보입니다."}
        for q, level in (("감기 기운이 있고 목이 칼칼해요", None), ("양수가 터진 것 같아요", "E2")):
            with self.subTest(q=q), self.assertLogs("ah-poc.app", level="WARNING") as logs:
                d = self.post(q)
                self.assertNotIn("응급 상황은 아닙니다", d["answer"])
                self.assertIn("해열제를 드세요", d["answer"])
                self.assertNotIn("아닌 것으로", d["hospital"]["reason"])
                self.assertIn("내과 진료가 적절합니다", d["hospital"]["reason"])
                self.assertTrue(any("응급 단정 표현 제거" in m for m in logs.output))
                # 로그에는 검출 사실만 남고 원문은 없다
                self.assertFalse(any("해열제" in m or "응급 상황은" in m for m in logs.output))


class NoRawTextInLogs(ChatBase):
    def test_exception_logs_contain_only_exception_type(self):
        secret = "비밀증상문장"
        self.route.return_value = {"intent": "medical", "query": "q", "reply": ""}
        self.answer.side_effect = RuntimeError(secret)
        self.dept.side_effect = ValueError(secret)
        with self.assertLogs("ah-poc", level="INFO") as logs:
            self.post(f"{secret} 감기 기운이 있어요")
        text = "\n".join(logs.output)
        self.assertNotIn(secret, text)
        self.assertIn("RuntimeError", text)
        self.assertIn("ValueError", text)
        self.assertNotIn("Traceback", text)

    def test_emergency_log_has_level_items_paths_only(self):
        with self.assertLogs("ah-poc", level="INFO") as logs:
            self.post("약을 한꺼번에 많이 먹었어요")
        line = next(m for m in logs.output if "emergency level=" in m)
        self.assertIn("level=E1", line)
        self.assertIn("items=1-다-2", line)
        self.assertIn("paths=keyword", line)
        self.assertNotIn("약을", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
