"""generate.py 로그 마스킹·한도 소진 즉시 실패 테스트 (Gemini 호출 없음):
    python -m unittest tests.test_generate_log_quota -v

- 하루 한도(PerDay)·선결제 잔액 소진이면 재시도 없이 바로 실패
- 분당 한도(PerMinute)·5xx는 지금처럼 재시도
- stdout 로그에 질문·검색어·예외 메시지 원문이 남지 않는다 (#6 원칙: 입력 내용은 저장하지 않는다)
"""

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generate  # noqa: E402

PER_DAY_MSG = (
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: generate_content_free_tier_requests, "
    "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 500"
)
CREDIT_MSG = (
    "429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Your prepayment credits are depleted. "
    "Please go to AI Studio to manage your project and billing.', 'status': 'RESOURCE_EXHAUSTED'}}"
)
PER_MIN_MSG = "429 RESOURCE_EXHAUSTED. quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier"

SECRET = "비밀원문_홍길동_010-1234-5678"  # 출력에 나오면 안 되는 질문 원문


class ClientError(Exception):
    """google.genai.errors.ClientError 흉내 (code 속성)"""

    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def fake_client(*effects):
    """generate_content 가 effects를 차례로 내는 가짜 클라이언트. → (client, mock)"""
    gc = mock.Mock(side_effect=list(effects))
    return SimpleNamespace(models=SimpleNamespace(generate_content=gc)), gc


class QuotaFailFast(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(generate.time, "sleep")
        self.sleep = p.start()
        self.addCleanup(p.stop)

    def run_call(self, *effects, retries=3):
        client, gc = fake_client(*effects)
        with mock.patch.object(generate, "_client", client), contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                result = generate._call("q", "sys", retries=retries)
            except Exception as e:
                result = e
        return result, gc, out.getvalue()

    def test_per_day_fails_without_retry(self):
        err, gc, out = self.run_call(ClientError(429, PER_DAY_MSG), ClientError(429, PER_DAY_MSG))
        self.assertIsInstance(err, ClientError)
        self.assertEqual(gc.call_count, 1)
        self.sleep.assert_not_called()
        self.assertIn("ClientError 429", out)
        self.assertIn("하루 한도", out)

    def test_credit_depleted_fails_without_retry(self):
        err, gc, out = self.run_call(ClientError(429, CREDIT_MSG), ClientError(429, CREDIT_MSG))
        self.assertIsInstance(err, ClientError)
        self.assertEqual(gc.call_count, 1)
        self.sleep.assert_not_called()
        self.assertIn("잔액", out)
        self.assertNotIn("AI Studio", out)  # 예외 메시지 본문은 출력하지 않는다

    def test_per_minute_still_retried(self):
        ok = SimpleNamespace(text=" 답 ")
        result, gc, out = self.run_call(ClientError(429, PER_MIN_MSG), ok)
        self.assertEqual(result, "답")
        self.assertEqual(gc.call_count, 2)
        self.sleep.assert_called_once_with(5)
        self.assertIn("호출 실패 (ClientError 429) → 5초 후 재시도", out)

    def test_server_error_still_retried(self):
        ok = SimpleNamespace(text="답")
        result, gc, _ = self.run_call(ClientError(503, "503 UNAVAILABLE"), ok)
        self.assertEqual(result, "답")
        self.assertEqual(gc.call_count, 2)

    def test_message_without_code_attr_uses_leading_status(self):
        self.assertEqual(generate._err_label(RuntimeError("429 RESOURCE_EXHAUSTED PerDay")), "RuntimeError 429")
        self.assertEqual(generate._err_label(ValueError(f"bad {SECRET}")), "ValueError")

    def test_quota_kind_matches_scripts_rule(self):
        self.assertEqual(generate._quota_kind(Exception(PER_DAY_MSG)), "day")
        self.assertEqual(generate._quota_kind(Exception(CREDIT_MSG)), "credit")
        self.assertEqual(generate._quota_kind(Exception(PER_MIN_MSG)), "minute")
        self.assertEqual(generate._quota_kind(Exception("429 RESOURCE_EXHAUSTED")), "other")
        self.assertIsNone(generate._quota_kind(Exception("503 UNAVAILABLE")))


class NoRawTextInLogs(unittest.TestCase):
    """질문 원문(SECRET)이 예외 메시지·모델 출력에 섞여도 stdout에 나오지 않는다."""

    def setUp(self):
        for p in (mock.patch.object(generate, "_client", object()), mock.patch.object(generate.time, "sleep")):
            p.start()
            self.addCleanup(p.stop)

    def stdout_of(self, fn):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            fn()
        return out.getvalue()

    def test_expand_failure(self):
        with mock.patch.object(generate, "_call", side_effect=ClientError(400, f"400 INVALID_ARGUMENT: {SECRET}")):
            out = self.stdout_of(lambda: self.assertEqual(generate.expand_query(SECRET), [SECRET]))
        self.assertIn("(ClientError 400)", out)
        self.assertNotIn(SECRET, out)

    def test_expand_unusable_output(self):
        with mock.patch.object(generate, "_call", return_value=f"질문: {SECRET}"):
            out = self.stdout_of(lambda: generate.expand_query(SECRET))
        self.assertIn("len=", out)
        self.assertNotIn(SECRET, out)

    def test_refusal_filter(self):
        raw = f"ko: 죄송하지만 {SECRET}에 답할 수 없습니다\nen: headache"
        with mock.patch.object(generate, "_call", return_value=raw):
            out = self.stdout_of(lambda: generate.expand_query(SECRET))
        self.assertIn("거부·설명 문구 제외 (len=", out)
        self.assertNotIn(SECRET, out)

    def test_route_failure_and_unknown_intent(self):
        with mock.patch.object(generate, "_call", side_effect=RuntimeError(f"timeout {SECRET}")):
            out = self.stdout_of(lambda: generate.route(SECRET))
        self.assertIn("(RuntimeError)", out)
        with mock.patch.object(generate, "_call", return_value=f'{{"intent": "{SECRET}"}}'):
            out += self.stdout_of(lambda: generate.route(SECRET))
        self.assertNotIn(SECRET, out)

    def test_retry_log_in_call(self):
        client, _ = fake_client(ClientError(503, f"503 UNAVAILABLE {SECRET}"), SimpleNamespace(text="ok"))
        with mock.patch.object(generate, "_client", client):
            out = self.stdout_of(lambda: generate._call(SECRET, "sys"))
        self.assertIn("ClientError 503", out)
        self.assertNotIn(SECRET, out)


if __name__ == "__main__":
    unittest.main()
