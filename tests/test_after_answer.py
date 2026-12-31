"""진료 준비 카드·이어서 물어볼 질문·도움됨/아쉬움 테스트. Gemini는 mock."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate  # noqa: E402
from backend import app as app_mod  # noqa: E402
from backend import feedback, followups, visit_card  # noqa: E402


def gemini(*outs):
    """generate._call을 순서대로 outs(dict → JSON)로 답하게 한다."""
    return mock.patch.object(generate, "_call", side_effect=[
        json.dumps(o, ensure_ascii=False) if isinstance(o, dict) else o for o in outs])


def item(key, quote, ko, text=""):
    return {"key": key, "quote": quote, "text": text, "ko": ko}


Q = {"text": "", "ko": "어떤 검사를 받아야 하나요?"}


class Card(unittest.TestCase):
    MSG = ["사흘 전부터 머리가 아프고 속이 메스꺼워요", "타이레놀 먹었는데 그대로예요"]

    def test_korean(self):
        good = {"items": [item("onset", "사흘 전부터", "3일 전부터 시작됐습니다."), item("main", "머리가 아프고", "머리가 아픕니다.")], "questions": [Q]}
        with gemini(good) as call:
            c = visit_card.build(self.MSG)
        self.assertEqual([i["key"] for i in c["items"]], ["main", "onset"])  # 표시 순서
        self.assertEqual(c["items"][0]["text"], c["items"][0]["ko"])
        self.assertEqual((len(c["questions"]), call.call_count), (1, 1))

    def test_ungrounded_is_retried_then_dropped(self):
        ok = item("main", "머리가 아프고", "머리가 아픕니다.")
        for bad in (item("history", "고혈압이 있어요", "고혈압이 있습니다."),          # 하지 않은 말
                    item("onset", "사흘 전부터", "10일 전부터 아픕니다."),             # 다른 수치
                    item("medication", "타이레놀 먹었는데", "이부프로펜을 복용했습니다."),  # 다른 약
                    item("diagnosis", "머리가 아프고", "편두통입니다."),               # 없는 항목
                    item("other", "그대로예요", "응급 상황이 아닙니다."),
                    item("main", "", "머리가 아픕니다."), "형식 오류"):
            with self.subTest(bad=bad):
                out = {"items": [ok, bad], "questions": [Q]}
                with gemini(out, out) as call:
                    c = visit_card.build(self.MSG)
                self.assertEqual((len(c["items"]), call.call_count), (1, 2))

    def test_retry_keeps_better(self):
        ok = item("main", "머리가 아프고", "머리가 아픕니다.")
        with gemini({"items": [ok, item("other", "없는 말", "없는 말입니다.")], "questions": []}, {"items": [ok], "questions": [Q]}):
            self.assertEqual(len(visit_card.build(self.MSG)["questions"]), 1)
        with gemini("형식 오류", {"items": [ok], "questions": []}):
            self.assertEqual(len(visit_card.build(self.MSG)["items"]), 1)
        with gemini("x", "y"), self.assertRaises(ValueError):
            visit_card.build(self.MSG)

    def test_bilingual(self):
        q = {"text": "What tests do I need?", "ko": "어떤 검사가 필요한가요?"}
        it = item("onset", "three days ago", "3일 전에 시작됐습니다.", "It started three days ago.")
        with gemini({"items": [it], "questions": [q]}) as call:
            c = visit_card.build(["My headache started three days ago"], "en-US")
        self.assertEqual((c["lang"], c["items"][0]["text"], c["items"][0]["ko"]), ("en", it["text"], it["ko"]))
        self.assertEqual(call.call_count, 1)
        swapped = {**it, "text": it["ko"]}  # 사용자 언어 칸에 한국어
        with gemini(*[{"items": [swapped], "questions": [q]}] * 2):
            self.assertEqual(visit_card.build(["My headache started three days ago"], "en")["items"], [])

    def test_crisis_text_is_never_used(self):
        with gemini() as call:
            c = visit_card.build(["죽고 싶어요"])
        self.assertEqual((c["items"], c["questions"], call.call_count), ([], [], 0))
        with gemini({"items": [], "questions": [Q]}) as call:
            visit_card.build(["죽고 싶어요", "머리가 아파요"])
        self.assertNotIn("죽고", call.call_args.args[0])


class Followups(unittest.TestCase):
    def ask(self, qs, lang="ko", answer="편두통은 두통의 한 종류입니다 [1]."):
        with gemini({"questions": qs}) as call:
            return followups.suggest("편두통이 뭐예요?", answer, lang), call

    def test_filter(self):
        ok = ["편두통은 왜 생기나요?", "편두통은 어떻게 치료하나요?"]
        got, call = self.ask([ok[0], "편두통이 뭐예요", "편두통에 이부프로펜 400 mg을 먹어도 되나요?", "What causes migraine?", None,
                              "죽고 싶을 때는 어떻게 하나요?", "편두통은 왜 생기나요", "가" * 60, ok[1]])
        self.assertEqual(got, ok)
        self.assertNotIn("[1]", call.call_args.args[0])

    def test_at_most_three_and_language(self):
        self.assertEqual(len(self.ask([f"편두통과 {x}은 관련이 있나요?" for x in ("수면", "운동", "음식", "습관")])[0]), 3)
        self.assertEqual(self.ask(["What causes migraines?", "편두통은 왜 생기나요?"], "en")[0], ["What causes migraines?"])


class Api(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        self.client = TestClient(app_mod.app)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file = Path(self.tmp.name) / "f.jsonl"
        for p in (mock.patch.object(generate, "_client", object()),
                  mock.patch.dict(os.environ, {"AHPOC_FEEDBACK_PATH": str(self.file)})):
            p.start()
            self.addCleanup(p.stop)

    def test_followups_never_fail(self):
        body = {"question": "편두통이 뭐예요?", "answer": "두통입니다."}
        with gemini({"questions": ["편두통은 왜 생기나요?"]}):
            self.assertEqual(self.client.post("/api/followups", json=body).json(), {"questions": ["편두통은 왜 생기나요?"]})
        with gemini(RuntimeError("비밀")), self.assertLogs("ah-poc.app", "ERROR") as log:
            self.assertEqual(self.client.post("/api/followups", json=body).json(), {"questions": []})
        self.assertNotIn("비밀", "".join(log.output))

    def test_card(self):
        body = {"messages": ["머리가 아파요"], "lang": "ko"}
        with gemini({"items": [item("main", "머리가 아파요", "머리가 아픕니다.")], "questions": [Q]}):
            self.assertEqual(self.client.post("/api/visit-card", json=body).json()["items"][0]["ko"], "머리가 아픕니다.")
        with gemini("x", "y"):
            self.assertEqual(self.client.post("/api/visit-card", json=body).status_code, 502)
        with mock.patch.object(generate, "_client", None):
            self.assertEqual(self.client.post("/api/visit-card", json=body).status_code, 503)
        self.assertEqual(self.client.post("/api/visit-card", json={"messages": []}).status_code, 422)

    def test_feedback(self):
        send = lambda **k: self.client.post("/api/feedback", json={"id": "aaaaaaaa-1", "rating": "up", "lang": "ko", **k}).status_code
        self.assertEqual([send(), send(rating="down"), send(id="bbbbbbbb-2"), send(id="cccccccc-3"), send(id="cccccccc-3", rating="none")], [200] * 5)
        self.assertEqual([r["rating"] for r in feedback.load()], ["down", "up"])
        self.assertIn("도움됨 1 / 아쉬움 1", feedback.summary(feedback.load()))
        self.assertEqual([send(id="짧음"), send(rating="good"), send(lang="아무 글")], [422] * 3)

    def test_feedback_keeps_no_text(self):
        self.client.post("/api/feedback", json={"id": "aaaaaaaa-1", "rating": "up", "question": "머리가 아파요", "session_id": "s"})
        row = json.loads(self.file.read_text(encoding="utf-8"))
        self.assertEqual(set(row), {"time", "id", "rating", "lang", "intent", "insufficient"})


if __name__ == "__main__":
    unittest.main()
