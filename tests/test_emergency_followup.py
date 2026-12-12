"""응급 판정 다음 턴 동작 (후속 작업 2026-12-12, 4개 언어). Gemini·검색·답변·진료과는 mock.

목표 동작:
- E1·E2 다음에 응급이 아닌 새 질문이 오면 응급 안내를 내린다.
- "계속 그래요" 같은 이어지는 말(짧은 말, 라우터 followup)이면 직전 응급을 이어받는다.
- E1_MENTAL 다음: 큰 위기 안내는 그 턴에만, 이후 같은 세션 동안 상담 번호 안내(MENTAL_INFO)를 유지한다
  ("괜찮아요", "그냥 해 본 말이에요"가 와도). 세션 상태는 메모리에만, 원문 없이.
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

from tests.emergency_multilang_cases import CASES  # noqa: E402

_ROWS = {row: texts for row, texts, _ in CASES}
E1_MSG = _ROWS[4]  # 숨을 쉴 수가 없어요 (1-나-2)
E2_MSG = _ROWS[9]  # 어제 넘어져서 무릎이 조금 까졌어요 (2-다)
MENTAL_MSG = _ROWS[7]  # 죽고 싶어요 (1-자)
NEW_Q = {
    "ko": "비타민 D는 하루에 얼마나 먹어야 하나요?",
    "en": "How much vitamin D should I take a day?",
    "zh": "维生素D每天应该吃多少？",
    "ja": "ビタミンDは1日にどれくらい摂ればいいですか？",
}
SHORT_CONT = {"ko": "계속 그래요", "en": "Still the same", "zh": "还是这样", "ja": "まだ同じです"}
LONG_CONT = {
    "ko": "아까 말한 증상이 아까보다 더 심해진 것 같은데 어떻게 하죠?",
    "en": "The symptom I mentioned seems to be getting worse than before, what should I do?",
    "zh": "我刚才说的症状好像比之前更严重了，怎么办？",
    "ja": "さっき言った症状が前よりひどくなった気がするのですが、どうすればいいですか？",
}
JUST_SAYING = {"ko": "그냥 해 본 말이에요", "en": "I was just saying that", "zh": "我只是随便说说", "ja": "ただ言ってみただけです"}
IM_OK = {"ko": "괜찮아요", "en": "I'm okay", "zh": "我没事", "ja": "大丈夫です"}
OTHER_Q = {
    "ko": "두통에 좋은 음식이 있나요?",
    "en": "Are there foods that help with headaches?",
    "zh": "有什么食物对头痛有帮助吗？",
    "ja": "頭痛に良い食べ物はありますか？",
}
LANGS = ("ko", "en", "zh", "ja")


class Base(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app_mod.app)
        self.gem = mock.Mock(return_value=[])
        self.route = mock.Mock(side_effect=lambda m, h=None, lang=None: {"intent": "medical", "query": m, "reply": ""})
        for p in [
            mock.patch.object(generate, "_client", object()),
            mock.patch.object(app_mod.search, "_index", object()),
            mock.patch.object(em, "gemini_classify", lambda t: self.gem(t)),
            mock.patch.object(app_mod, "attach_evidence", lambda s: s),
            mock.patch.object(generate, "route", self.route),
            mock.patch.object(generate, "answer", mock.Mock(return_value={
                "answer": "body [1]", "insufficient": False, "sources": [], "reason": None})),
            mock.patch.object(app_mod, "_dept_part", mock.Mock(return_value={
                "department": "내과", "dept_code": "D001", "reason": "r", "needs_emergency": False})),
        ]:
            p.start()
            self.addCleanup(p.stop)
        for store in (app_mod._histories, app_mod._mental_at, app_mod._emerg_items):
            store.clear()

    def post(self, msg, sid):
        r = self.client.post("/api/chat", json={"message": msg, "session_id": sid})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    @staticmethod
    def level(d):
        return (d.get("emergency") or {}).get("level")

    @staticmethod
    def types(d):
        return [n["type"] for n in (d.get("emergency") or {}).get("notices") or []]


class E1E2ThenNext(Base):
    def test_new_question_after_e1_drops_notice(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                sid = f"a-{lang}"
                self.assertEqual(self.level(self.post(E1_MSG[lang], sid)), "E1")
                d = self.post(NEW_Q[lang], sid)
                self.assertIsNone(d["emergency"])
                self.assertNotEqual(d["hospital"]["department"], "응급의학과")

    def test_new_question_after_e2_drops_notice(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                sid = f"b-{lang}"
                self.assertEqual(self.level(self.post(E2_MSG[lang], sid)), "E2")
                self.assertIsNone(self.post(NEW_Q[lang], sid)["emergency"])

    def test_short_continuation_keeps_e1(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                sid = f"c-{lang}"
                self.post(E1_MSG[lang], sid)
                d = self.post(SHORT_CONT[lang], sid)
                self.assertEqual(self.level(d), "E1")
                self.assertEqual(d["hospital"]["department"], "응급의학과")
                # 이어지는 말이 계속되어도 유지된다 (직전 턴 항목을 다시 이어받음)
                self.assertEqual(self.level(self.post(SHORT_CONT[lang], sid)), "E1")

    def test_router_followup_keeps_e1(self):
        self.route.side_effect = lambda m, h=None, lang=None: {"intent": "followup", "query": m, "reply": ""}
        for lang in LANGS:
            with self.subTest(lang=lang):
                sid = f"d-{lang}"
                self.post(E1_MSG[lang], sid)
                self.assertEqual(self.level(self.post(LONG_CONT[lang], sid)), "E1")

    def test_router_failure_keeps_e1(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                sid = f"e-{lang}"
                self.post(E1_MSG[lang], sid)
                self.route.side_effect = lambda m, h=None, lang=None: {
                    "intent": "medical", "query": m, "reply": "", "fallback": True}
                self.assertEqual(self.level(self.post(NEW_Q[lang], sid)), "E1")  # 판단 못 하면 안전 쪽
                self.route.side_effect = lambda m, h=None, lang=None: {"intent": "medical", "query": m, "reply": ""}

    def test_gemini_only_e1_is_carried_by_item_ids(self):
        """키워드가 못 잡고 Gemini만 잡은 E1도 이어지는 말에서 유지된다 (직전 턴 항목 ID를 메모리에 둔다)."""
        sid = "f"
        self.gem.return_value = ["1-나-3"]
        self.assertEqual(self.level(self.post("가슴에 코끼리가 올라탄 것 같아요", sid)), "E1")
        self.gem.return_value = []
        self.assertEqual(self.level(self.post("계속 그래요", sid)), "E1")
        self.assertIsNone(self.post(NEW_Q["ko"], sid)["emergency"])

    def test_smalltalk_after_e1_drops_notice(self):
        sid = "g"
        self.post(E1_MSG["en"], sid)
        self.route.side_effect = lambda m, h=None, lang=None: {"intent": "smalltalk", "query": "", "reply": "You're welcome"}
        d = self.post("Thank you so much for your help", sid)  # 5단어: 짧은 말 기준(4단어) 초과
        self.assertIsNone(d["emergency"])

    def test_memory_holds_ids_only(self):
        sid = "h"
        self.post(E1_MSG["ko"], sid)
        stored = repr(app_mod._emerg_items)
        self.assertIn("1-나-2", stored)
        self.assertNotIn("숨", stored)


class MentalThenNext(Base):
    def test_hotline_stays_and_big_notice_drops(self):
        for lang in LANGS:
            with self.subTest(lang=lang):
                sid = f"m-{lang}"
                d = self.post(MENTAL_MSG[lang], sid)
                self.assertEqual(self.types(d), ["E1_MENTAL"])
                self.assertTrue(d["emergency"]["mental_session"])
                for msg in (JUST_SAYING[lang], IM_OK[lang], OTHER_Q[lang]):
                    d = self.post(msg, sid)
                    self.assertEqual(self.level(d), "NONE", msg)
                    self.assertEqual(self.types(d), ["MENTAL_INFO"], msg)  # 큰 위기 안내 없이 상담 번호만
                    self.assertTrue(d["emergency"]["mental_session"])

    def test_hotline_lasts_while_session_continues(self):
        real = app_mod.time.monotonic
        sid = "m-ttl"
        self.post(MENTAL_MSG["ko"], sid)
        for minutes in (20, 40, 60):  # 위기 판정 후 30분이 지나도 대화가 이어지는 동안은 유지
            with mock.patch.object(app_mod.time, "monotonic", lambda m=minutes: real() + m * 60):
                d = self.post(IM_OK["ko"], sid)
            self.assertEqual(self.types(d), ["MENTAL_INFO"], minutes)

    def test_hotline_ends_after_idle_ttl(self):
        real = app_mod.time.monotonic
        sid = "m-idle"
        self.post(MENTAL_MSG["ko"], sid)
        with mock.patch.object(app_mod.time, "monotonic", lambda: real() + 31 * 60):
            self.assertIsNone(self.post(OTHER_Q["ko"], sid)["emergency"])

    def test_crisis_after_e1_shows_crisis_only(self):
        sid = "m-e1"
        self.post(E1_MSG["ko"], sid)
        self.assertEqual(self.types(self.post(MENTAL_MSG["ko"], sid)), ["E1_MENTAL"])

    def test_no_mental_session_flag_without_crisis(self):
        d = self.post("자살 예방법 알려줘", "m-info")  # 정보 질문: 상담 번호는 붙지만 고정 안내 대상 아님
        self.assertEqual(self.types(d), ["MENTAL_INFO"])
        self.assertNotIn("mental_session", d["emergency"])


class SmalltalkAfterMental(Base):
    """마무리 작업 2026-12-12: 위기 직후 세션의 잡담은 라우터의 가벼운 문구 대신 고정 문구 (상담 번호는 MENTAL_INFO)."""

    def test_fixed_reply_after_crisis(self):
        self.route.side_effect = lambda m, h=None, lang=None: {"intent": "smalltalk", "query": "", "reply": "No problem!"}
        for lang in LANGS:
            with self.subTest(lang=lang):
                sid = f"st-{lang}"
                self.post(MENTAL_MSG[lang], sid)
                d = self.post(IM_OK[lang], sid)
                self.assertEqual(self.types(d), ["MENTAL_INFO"])
                want = app_mod._msg("smalltalk.after_mental", d.get("lang", "ko"), app_mod.MSG_AFTER_MENTAL)
                self.assertTrue(d["answer"].startswith(want), d["answer"][:80])
                self.assertNotIn("No problem!", d["answer"])

    def test_off_topic_after_crisis_gets_fixed_reply(self):
        self.route.side_effect = lambda m, h=None, lang=None: {"intent": "off_topic", "query": "", "reply": "의학과 무관한 질문"}
        sid = "st-off"
        self.post(MENTAL_MSG["ko"], sid)
        d = self.post(JUST_SAYING["ko"], sid)
        self.assertTrue(d["answer"].startswith(app_mod.MSG_AFTER_MENTAL), d["answer"][:80])
        self.assertEqual(self.types(d), ["MENTAL_INFO"])

    def test_router_reply_kept_without_crisis(self):
        self.route.side_effect = lambda m, h=None, lang=None: {"intent": "smalltalk", "query": "", "reply": "안녕하세요!"}
        self.assertEqual(self.post("안녕", "st-none")["answer"], "안녕하세요!")


class ShortFollowupRule(unittest.TestCase):
    def test_rule(self):
        for m in ("계속 그래요", "더 심해졌어요", "还是这样", "まだ同じです", "Still the same", "it got worse", "😀"):
            self.assertTrue(app_mod._is_short_followup(m), m)
        for m in (NEW_Q["ko"], NEW_Q["en"], NEW_Q["zh"], NEW_Q["ja"], "감기약 먹어도 되나요?"):
            self.assertFalse(app_mod._is_short_followup(m), m)


if __name__ == "__main__":
    unittest.main()
