"""직전 답변 번역 ("한국어로 해석해줘") 테스트. Gemini·검색은 mock."""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate  # noqa: E402
from backend import app as app_mod  # noqa: E402
from backend import emergency as em  # noqa: E402
from backend import translate as tr  # noqa: E402
from multilang import translate_request as treq  # noqa: E402


class Parse(unittest.TestCase):
    def test_requests(self):
        for msg, lang in [
            ("한국어로 해석해줘", "ko"), ("이거 한국어로 번역해 주세요.", "ko"), ("방금 답변 다시 한국어로 말해줘", "ko"),
            ("위에 답변 한국말로 바꿔줄래?", "ko"), ("일본어를 한국어로 번역해줄 수 있어?", "ko"), ("한국어 번역 부탁드려요", "ko"),
            ("한국어로", "ko"), ("일본어 못 읽겠어 한국어로 해줘", "ko"), ("영어로도 알려줘", "en"), ("이거 한국어로 무슨 뜻이야?", "ko"),
            ("Translate that into Korean, please", "ko"), ("Can you say this in English?", "en"), ("in Japanese please", "ja"),
            ("请把上面的回答翻译成韩语", "ko"), ("用中文再说一遍", "zh"), ("能翻译成英文吗？", "en"),
            ("韓国語に翻訳してください", "ko"), ("さっきの回答を英語でお願いします", "en"), ("韓国語で教えて", "ko"),
            ("번역해줘", None), ("해석해 줘", None), ("翻訳して", None), ("translate this", None),
        ]:
            with self.subTest(msg=msg):
                r = treq.parse(msg)
                self.assertIsNotNone(r)
                self.assertEqual(r.lang, lang)

    def test_not_requests(self):
        for msg in ["혈액검사 결과 해석해줘", "두통을 일본어로 뭐라고 해?", "당뇨병 증상을 한국어로 알려줘", "다시 말해줘", "한국어", "설명해줘",
                    "머리가 아파요", "그럼 어떻게 해야 해?", "What are the symptoms of diabetes in English?", "头痛怎么办", "頭が痛いです",
                    "이거 한국어로 번역해줘 그리고 두통약 알려줘", "", "123", "이거" * 100 + "번역"]:
            with self.subTest(msg=msg[:30]):
                self.assertIsNone(treq.parse(msg))

    def test_target(self):
        t = lambda m, last, msg, ui=None: treq.target(treq.parse(m), last, msg, ui)
        self.assertEqual(t("영어로 번역해줘", "ja", "ko"), "en")
        self.assertEqual(t("해석해줘", "ja", "ko"), "ko")
        self.assertEqual(t("일본어 해석해줘", "ja", "ko"), "ko")  # 일본어(답변)를 → 메시지 언어로
        self.assertIsNone(t("해석해줘", "ko", "ko", "ja"))       # 한국어 답변을 풀어 달라는 말
        self.assertEqual(t("번역해줘", "ko", "ko", "ja"), "ja")
        self.assertIsNone(t("번역해줘", "ko", "ko", "ko"))


class Translate(unittest.TestCase):
    SRC = ["メトホルミン (metformin)は1日2回、500 mgから始めます [1]。"]
    GOOD = "메트포르민은 1일 2회, 500 mg부터 시작합니다 [1]."
    CHUNK = ["metformin 500 mg twice daily"]

    def run_with(self, *outs):
        call = mock.Mock(side_effect=[o if isinstance(o, Exception) else o if isinstance(o, str) and o.startswith("!") else
                                      json.dumps({"texts": o}, ensure_ascii=False) for o in outs])
        with mock.patch.object(generate, "_call", call):
            try:
                return tr.translate(self.SRC, "ko", self.CHUNK), call
            except Exception as e:
                return e, call

    def test_good_first_time(self):
        r, call = self.run_with([self.GOOD])
        self.assertEqual((r, call.call_count), (([self.GOOD], 0), 1))

    def test_retry_on_wrong_number_language_citation_or_format(self):
        for bad in (["메트포르민은 1일 2회, 850 mg부터 시작합니다 [1]."], ["メトホルミンは500 mgから [1]。"],
                    ["메트포르민은 500 mg부터 시작합니다 [2]."], ["인슐린은 500 mg부터 시작합니다 [1]."], "!형식 오류", ["a", "b"]):
            with self.subTest(bad=bad):
                r, call = self.run_with(bad, [self.GOOD])
                self.assertEqual((r, call.call_count), (([self.GOOD], 0), 2))
                self.assertIn(tr.RETRY_NOTE, call.call_args.args[1])

    def test_wrong_number_twice_is_dropped(self):
        bad = [self.GOOD + " 최대 9000 mg까지 씁니다 [1]."]
        r, _ = self.run_with(bad, bad)
        self.assertEqual(r[1], 1)
        self.assertNotIn("9000", r[0][0])
        r, _ = self.run_with(["9000 mg입니다 [1]."], ["9000 mg입니다 [1]."])
        self.assertIsInstance(r, ValueError)

    def test_kanji_numbers_and_man(self):
        with mock.patch.object(generate, "_call", return_value='{"texts": ["하루 2회, 약 1만 명입니다."]}') as call:
            self.assertEqual(tr.translate(["一日二回、約1万人です。"], "ko")[1], 0)
            self.assertEqual(call.call_count, 1)


class Chat(unittest.TestCase):
    JA = "頭痛には休息が役立ちます [1]。"
    KO = "두통에는 휴식이 도움이 됩니다 [1]."

    def setUp(self):
        from fastapi.testclient import TestClient

        self.client = TestClient(app_mod.app)
        self.sid = self.id()[-80:]
        src = [{"num": 1, "cited": True, "text": "휴식", "src": "교과서", "ds": "esstl", "c_id": "1"}]
        self.route = mock.Mock(return_value={"intent": "medical", "query": "두통", "reply": ""})
        self.answer = mock.Mock(return_value={"answer": self.JA, "insufficient": False, "sources": src, "reason": None})
        self.dept = mock.Mock(return_value={"department": "신경과", "dept_code": "D1", "reason": "理由です", "needs_emergency": False,
                                            "departments": [{"department": "신경과", "dept_code": "D1", "reason": "理由です"},
                                                            {"department": "내과", "dept_code": "D2", "reason": "別の理由です"}]})
        table = {self.JA: self.KO, "理由です": "이유입니다", "別の理由です": "다른 이유입니다"}
        self.call = mock.Mock(side_effect=lambda p, s, **k: json.dumps(
            {"texts": [table[t] if "한국어" in s else "Rest helps [1]." if "[1]" in t else "A reason." for t in json.loads(p)["texts"]]}, ensure_ascii=False))
        for p in [mock.patch.object(generate, "_client", object()), mock.patch.object(app_mod.search, "_index", object()),
                  mock.patch.object(em, "gemini_classify", lambda t: []), mock.patch.object(generate, "route", self.route),
                  mock.patch.object(generate, "answer", self.answer), mock.patch.object(app_mod, "_dept_part", self.dept),
                  mock.patch.object(generate, "_call", self.call)]:
            p.start()
            self.addCleanup(p.stop)
        for store in (app_mod._histories, app_mod._mental_at, app_mod._last_replies, app_mod._emerg_items):
            store.clear()

    def post(self, msg, lang="ja"):
        r = self.client.post("/api/chat", json={"message": msg, "session_id": self.sid, "lang": lang})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_same_answer_in_korean(self):
        first = self.post("頭が痛いです")
        d = self.post("한국어로 해석해줘")
        self.assertEqual((d["intent"], d["answer"]), ("translate", self.KO))
        self.assertNotIn("lang", d)  # 한국어 응답 모양
        self.assertEqual(d["sources"], first["sources"])
        self.assertEqual([x["reason"] for x in d["hospital"]["departments"]], ["이유입니다", "다른 이유입니다"])
        self.assertEqual([x["department"] for x in d["hospital"]["departments"]], ["신경과", "내과"])
        # 검색·답변·진료과 추천·라우터를 다시 돌리지 않는다
        self.assertEqual((self.answer.call_count, self.route.call_count, self.dept.call_count, self.call.call_count), (1, 1, 1, 1))
        self.assertEqual(first["hospital"]["departments"][0]["reason"], "理由です")

    def test_next_translation_uses_original_and_history_is_clean(self):
        self.post("頭が痛いです")
        self.post("한국어로 해석해줘")
        self.assertEqual(self.post("영어로도 번역해줘")["lang"], "en")
        self.assertIn(self.JA, self.call.call_args.args[0])
        n = self.call.call_count
        self.assertEqual(self.post("일본어로 다시 보여줘")["answer"], self.JA)  # 처음 답변 그대로, 호출 없음
        self.assertEqual(self.call.call_count, n)
        turns = app_mod._history_for(f"sid:{self.sid}")
        self.assertEqual([t["content"] for t in turns], ["두통", self.JA])

    def test_no_previous_answer(self):
        d = self.post("한국어로 해석해줘")
        self.assertEqual((d["answer"], d["intent"]), (app_mod.MSG_TRANSLATE_NONE, "translate"))
        self.route.assert_not_called()

    def test_explain_request_on_korean_answer_goes_to_router(self):
        self.answer.return_value["answer"] = self.KO
        self.post("머리가 아파요", "ko")
        self.assertNotEqual(self.post("해석해줘", "ko")["intent"], "translate")
        self.assertEqual(self.route.call_count, 2)

    def test_emergency_notice_is_translated_too(self):
        first = self.post("突然胸が激しく痛くて息ができません")
        self.assertEqual(first["emergency"]["level"], "E1")
        d = self.post("한국어로 해석해줘")
        self.assertEqual(d["emergency"]["notices"][0]["text"], em.NOTICE_E1)
        self.assertEqual(d["hospital"]["reason"], em.NOTICE_E1)
        self.assertEqual(d["answer"], self.KO)

    def test_crisis_notice_is_translated_without_gemini(self):
        self.assertEqual(self.post("死にたいです")["emergency"]["level"], "E1_MENTAL")
        d = self.post("한국어로 번역해줘")
        self.assertIn(em.NOTICE_E1_MENTAL, [n["text"] for n in d["emergency"]["notices"]])
        self.assertTrue(d["emergency"]["mental_session"])
        self.assertEqual(d["answer"], "")
        self.call.assert_not_called()

    def test_abstain_text_uses_fixed_translation(self):
        import multilang

        self.answer.return_value.update(answer=multilang.msg("answer.no_evidence", "ja"), insufficient=True, reason="no_evidence")
        self.dept.return_value = None
        self.post("頭が痛いです")
        d = self.post("한국어로 해석해줘")
        self.assertEqual(d["answer"], generate.MSG_NO_EVIDENCE)
        self.call.assert_not_called()

    def test_failure_message(self):
        self.post("頭が痛いです")
        self.call.side_effect = RuntimeError("x")
        self.assertEqual(self.post("한국어로 해석해줘")["answer"], app_mod.MSG_TRANSLATE_FAILED)


if __name__ == "__main__":
    unittest.main()
