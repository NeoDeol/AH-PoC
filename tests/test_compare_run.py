"""McNemar 검정, 선결제 잔액 소진 처리, 응급 표 모델 비교(--models), 키 미노출 테스트. Gemini·네트워크·실제 키를 쓰지 않는다."""

import contextlib
import importlib.util
import io
import logging
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import eval_answer_models as eam  # noqa: E402
from scripts import gemini_usage as gu  # noqa: E402

_spec = importlib.util.spec_from_file_location("live_count", ROOT / "scripts" / "eval_emergency_live.py")
_live = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_live)
N = len(_live.all_cases())  # 표 문항 수 (문서 6절 + 오탐·미탐 + 이번 요청 + 보류 세트)

CREDIT_MSG = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Your prepayment credits are depleted. "
              "Please go to AI Studio at https://ai.studio/projects to manage your project and billing.', "
              "'status': 'RESOURCE_EXHAUSTED'}}")


def resp(text, tin, tout, thoughts=0):
    return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(
        prompt_token_count=tin, candidates_token_count=tout, thoughts_token_count=thoughts))


class Mcnemar(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(eam.mcnemar_exact(0, 5), 2 / 32)
        self.assertEqual(eam.mcnemar_exact(3, 3), 1.0)
        self.assertEqual(eam.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(eam.mcnemar_exact(1, 9), 2 * 11 / 1024)
        self.assertEqual(eam.mcnemar_exact(2, 8), eam.mcnemar_exact(8, 2))

    def rows(self):
        spec = {"q1": (True, False), "q2": (True, False), "q3": (False, True), "q4": (True, True), "q5": (False, False)}
        out = []
        for q, (a, b) in spec.items():
            out.append({"qa_id": q, "model": "A", "abstained": False, "correct": a, "pred": 1})
            out.append({"qa_id": q, "model": "B", "abstained": False, "correct": b, "pred": 1})
        out.append({"qa_id": "q6", "model": "A", "abstained": True, "correct": False})  # 보류: 제외
        out.append({"qa_id": "q6", "model": "B", "abstained": True, "correct": False})
        out.append({"qa_id": "q7", "model": "A", "abstained": False, "correct": True, "error": "X"})  # 오류: 제외
        out.append({"qa_id": "q7", "model": "B", "abstained": False, "correct": True, "pred": 1})
        return out

    def test_pair_stats_excludes_abstained_and_errors(self):
        n, pa, pb, oa, ob, p = eam.pair_stats(self.rows(), "A", "B")
        self.assertEqual((n, oa, ob), (5, 2, 1))
        self.assertAlmostEqual(pa, 3 / 5)
        self.assertAlmostEqual(pb, 2 / 5)
        self.assertAlmostEqual(p, eam.mcnemar_exact(2, 1))

    def test_summary_shows_pairs_and_no_abstain_rate(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            eam.summarize(self.rows(), ["A", "B"], None)
        out = buf.getvalue()
        self.assertIn("McNemar", out)
        self.assertIn("A만 맞힘", out)
        self.assertIn("p값", out)
        self.assertNotIn("보류 비율", out)


class CreditError(unittest.TestCase):
    def test_kind(self):
        self.assertEqual(gu.quota_kind(Exception(CREDIT_MSG)), "credit")
        self.assertEqual(gu.quota_kind(Exception("429 RESOURCE_EXHAUSTED PerDay")), "day")
        self.assertEqual(gu.quota_kind(Exception("429 PerMinute")), "minute")
        self.assertIsNone(gu.quota_kind(ValueError("x")))

    def test_metered_call_not_retried(self):
        calls = []

        def generate_content(model, contents, config):
            calls.append(model)
            raise RuntimeError(CREDIT_MSG)

        g = SimpleNamespace(MODEL="m", SYS_QUERY="a", SYS_ROUTE="b", SYS_MCQ="객관식", SYS_RAG="c", SYS_LLM="d",
                            _client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), _call=None)
        gu.install(g, gu.Meter(), sleep=lambda s: None)
        with self.assertRaises(RuntimeError):
            g._call("q", "객관식 시스템")
        self.assertEqual(len(calls), 1)


class CompareRun(unittest.TestCase):
    """eval_emergency_live.py --models 를 가짜 Gemini로 끝까지 돌린다."""

    KEY = "AIzaSy-TEST-SECRET-KEY-0123456789"

    def run_live(self, argv, handler):
        import generate

        spec = importlib.util.spec_from_file_location("live_script2", ROOT / "scripts" / "eval_emergency_live.py")
        live = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(live)
        calls = []

        def generate_content(model, contents, config):
            calls.append(model)
            return handler(model, contents)

        def fake_setup(api_key=None, search_fn=None, model=None):
            generate._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
            if model:
                generate.MODEL = model

        out, err, log_stream = io.StringIO(), io.StringIO(), io.StringIO()
        h = logging.StreamHandler(log_stream)
        root_logger = logging.getLogger()
        root_logger.addHandler(h)
        old_level = root_logger.level
        root_logger.setLevel(logging.DEBUG)
        code = None
        try:
            with mock.patch.object(generate, "setup", fake_setup), mock.patch.object(generate, "_call", generate._call), \
                 mock.patch.object(generate, "_client", None), mock.patch.object(generate, "MODEL", generate.MODEL), \
                 mock.patch.object(sys, "argv", ["x", *argv]), mock.patch.dict("os.environ", {"GEMINI_API_KEY": self.KEY}), \
                 contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    live.main()
                except SystemExit as e:
                    code = e.code
        finally:
            root_logger.removeHandler(h)
            root_logger.setLevel(old_level)
        return code, out.getvalue(), err.getvalue() + log_stream.getvalue(), calls

    @staticmethod
    def ok_handler(model, contents):
        ids = '{"ids": []}' if "lite" in model else '{"ids": ["1-나-2"]}'
        return resp(ids, 1200, 12, 0 if "lite" in model else 300)

    def test_two_models_one_table(self):
        code, out, err, calls = self.run_live(
            ["--models", "gemini-3.5-flash-lite,gemini-3.8-flash", "--preflight", "--sleep", "0", "--timeout", "10"], self.ok_handler)
        self.assertIn(f"예상 Gemini 호출: 판정 표 {N}회 × 모델 2개 = {2 * N}회 + preflight 2회", out)
        self.assertIn("예상 비용 약 $", out)
        self.assertIn("preflight 통과 (gemini-3.5-flash-lite", out)
        self.assertIn("3.5-flash-lite Gemini | 3.5-flash-lite 최종", out)
        self.assertIn("3.8-flash Gemini | 3.8-flash 최종", out)
        self.assertIn("모델 간 판정이 다른 문항", out)
        self.assertIn("EMERGENCY_GEMINI_TIMEOUT 제안", out)
        self.assertIn("제안 EMERGENCY_GEMINI_TIMEOUT = ", out)
        for nm in ("gemini-3.5-flash-lite", "gemini-3.8-flash"):
            self.assertIn(f"**{nm}** (문항 {N}개)", out)
        self.assertIn("키워드 미탐", out)
        self.assertIn("토큰 사용량", out)
        self.assertIn("전체 추정 비용 합계", out)
        self.assertEqual(calls.count("gemini-3.5-flash-lite"), N + 1)  # 표 + preflight
        self.assertEqual(calls.count("gemini-3.8-flash"), N + 1)
        self.assertIn(code, (0, 1))
        self.assertNotIn("chat() 전체 응답 시간", out)

    def test_models_differ_listed_only_when_different(self):
        # 두 모델이 같은 답을 하면 "다른 문항"은 비어 있다
        code, out, err, calls = self.run_live(
            ["--models", "gemini-3.5-flash-lite,gemini-3.8-flash", "--sleep", "0", "--timeout", "10"],
            lambda model, contents: resp('{"ids": []}', 1000, 10))
        section = out.split("### 모델 간 판정이 다른 문항")[1].split("### 요약")[0]
        self.assertIn("- 없음", section)

    def test_key_never_printed_even_if_error_message_contains_it(self):
        def bad(model, contents):
            raise RuntimeError(f"401 API key not valid: {self.KEY}")

        code, out, err, _ = self.run_live(["--models", "m1,m2", "--sleep", "0", "--timeout", "10"], bad)
        self.assertNotIn(self.KEY, out + err)
        self.assertNotIn("AIzaSy", out + err)

        code, out, err, _ = self.run_live(
            ["--models", "gemini-3.5-flash-lite,gemini-3.8-flash", "--sleep", "0", "--timeout", "10"], self.ok_handler)
        self.assertNotIn(self.KEY, out + err)

    def test_credit_error_stops_immediately_and_skips_other_models(self):
        def credit(model, contents):
            raise RuntimeError(CREDIT_MSG)

        code, out, err, calls = self.run_live(["--models", "m1,m2", "--sleep", "0", "--timeout", "10"], credit)
        self.assertEqual(code, 1)
        self.assertEqual(calls, ["m1"])  # 첫 1건에서 멈추고 m2는 시작하지 않는다
        self.assertIn("선결제 잔액 소진", out)
        self.assertIn("--start 1", out)

    def test_credit_error_fails_preflight(self):
        def credit(model, contents):
            raise RuntimeError(CREDIT_MSG)

        code, out, err, calls = self.run_live(["--models", "m1,m2", "--preflight", "--sleep", "0"], credit)
        self.assertEqual(code, 2)
        self.assertEqual(calls, ["m1"])
        self.assertIn("preflight 실패 (m1: 선결제 잔액 소진(429))", out)

    def test_single_model_run_also_stops_on_credit(self):
        def credit(model, contents):
            raise RuntimeError(CREDIT_MSG)

        code, out, err, calls = self.run_live(["--sleep", "0", "--timeout", "10"], credit)
        self.assertEqual(len(calls), 1)
        self.assertIn("선결제 잔액 소진", out)

    def test_models_rejects_conflicting_options(self):
        for extra in (["--no-gemini"], ["--chat-timing"], ["--model", "x"]):
            code, *_ = self.run_live(["--models", "a,b", *extra], self.ok_handler)
            self.assertEqual(code, 2)
        code, *_ = self.run_live(["--models", "a,a"], self.ok_handler)
        self.assertEqual(code, 2)

    def test_works_without_dotenv_package(self):
        # 환경변수만으로 동작해야 한다: dotenv import 실패를 흉내 낸다
        with mock.patch.dict(sys.modules, {"dotenv": None}):
            code, out, err, calls = self.run_live(
                ["--models", "gemini-3.5-flash-lite", "--sleep", "0", "--timeout", "10"], self.ok_handler)
        self.assertIn(code, (0, 1))
        self.assertEqual(len(calls), N)

    def test_no_key_printed_in_sources(self):
        # 정적 확인: 스크립트가 키 변수를 print/로그로 내보내는 줄이 없다
        for name in ("eval_emergency_live.py", "eval_answer_models.py", "gemini_usage.py"):
            src = (ROOT / "scripts" / name).read_text(encoding="utf-8")
            for m in re.finditer(r"(print|_log|logging\.\w+)\([^\n]*\bkey\b", src):
                self.assertIn("키", m.group(0), f"{name}: 키 변수를 출력하는 것처럼 보이는 줄 {m.group(0)}")


if __name__ == "__main__":
    unittest.main()
