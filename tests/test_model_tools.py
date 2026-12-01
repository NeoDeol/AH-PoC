"""토큰 집계(scripts/gemini_usage.py)와 답변 모델 비교(scripts/eval_answer_models.py) 오프라인 테스트. Gemini·검색을 쓰지 않는다."""

import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import eval_answer_models as eam  # noqa: E402
from scripts import gemini_usage as gu  # noqa: E402


def fake_generate(responses):
    """responses: 호출마다 돌려줄 값(응답 객체 또는 예외) 목록"""
    calls = []
    it = iter(responses)

    def generate_content(model, contents, config):
        calls.append({"model": model, "contents": contents})
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r

    g = types.SimpleNamespace(
        MODEL="gemini-3.5-flash-lite",
        SYS_QUERY="확장 시스템", SYS_ROUTE="라우터 시스템", SYS_MCQ="객관식 시스템", SYS_RAG="RAG 시스템", SYS_LLM="LLM 시스템",
        _client=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)),
        _call=None,
    )
    return g, calls


def resp(text, tin, tout, thoughts=0):
    return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(
        prompt_token_count=tin, candidates_token_count=tout, thoughts_token_count=thoughts))


class Usage(unittest.TestCase):
    def test_tokens_include_thinking_and_model_split(self):
        g, calls = fake_generate([resp("정답: 3", 1000, 10, 500), resp("확장", 300, 80)])
        meter = gu.Meter()
        gu.install(g, meter, model_for=lambda role: "gemini-3.1-pro" if role == "answer" else None, sleep=lambda s: None)
        self.assertEqual(g._call("문제 원문", "객관식 시스템 규칙"), "정답: 3")
        g._call("질문", "확장 시스템 규칙")
        self.assertEqual([c["model"] for c in calls], ["gemini-3.1-pro", "gemini-3.5-flash-lite"])
        by = meter.by_model()
        self.assertEqual(by["gemini-3.1-pro"]["out"], 510)  # 출력 10 + thinking 500
        self.assertEqual(by["gemini-3.5-flash-lite"]["in"], 300)
        want = 1000 * 2.00 / 1e6 + 510 * 12.00 / 1e6 + 300 * 0.30 / 1e6 + 80 * 2.50 / 1e6
        self.assertAlmostEqual(meter.total_cost(), want, places=9)

    def test_no_text_recorded(self):
        g, _ = fake_generate([resp("비밀 응답 문장", 10, 5)])
        meter = gu.Meter()
        gu.install(g, meter, sleep=lambda s: None)
        g._call("비밀 질문 원문", "객관식 시스템 규칙")
        blob = json.dumps(meter.rows, ensure_ascii=False) + "\n".join(meter.summary_lines(n_items=1))
        self.assertNotIn("비밀", blob)
        self.assertEqual(set(meter.rows[0]), {"model", "role", "in", "out", "dt"})

    def test_missing_usage_counted(self):
        g, _ = fake_generate([SimpleNamespace(text="x", usage_metadata=None)])
        meter = gu.Meter()
        gu.install(g, meter, sleep=lambda s: None)
        g._call("q", "객관식 시스템")
        self.assertEqual((len(meter.rows), meter.missing), (0, 1))

    def test_per_day_not_retried_but_minute_retried(self):
        g, calls = fake_generate([RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProject")])
        gu.install(g, gu.Meter(), sleep=lambda s: None)
        with self.assertRaises(RuntimeError):
            g._call("q", "객관식 시스템")
        self.assertEqual(len(calls), 1)

        g, calls = fake_generate([RuntimeError("429 PerMinute"), resp("ok", 1, 1)])
        gu.install(g, gu.Meter(), sleep=lambda s: None)
        self.assertEqual(g._call("q", "객관식 시스템"), "ok")
        self.assertEqual(len(calls), 2)

    def test_budget_stops_before_calling(self):
        g, calls = fake_generate([resp("a", 1_000_000, 0), resp("b", 1, 1)])
        meter = gu.Meter()
        gu.install(g, meter, sleep=lambda s: None, budget_usd=0.1)
        g._call("q", "객관식 시스템")  # 입력 100만 토큰 = $0.30 → 상한 초과
        with self.assertRaises(gu.BudgetExceeded):
            g._call("q", "객관식 시스템")
        self.assertEqual(len(calls), 1)

    def test_role_of(self):
        g, _ = fake_generate([])
        self.assertEqual(gu.role_of(g, "확장 시스템"), "expand")
        self.assertEqual(gu.role_of(g, "RAG 시스템 + 규칙"), "answer")
        self.assertEqual(gu.role_of(g, "당신은 의학 정보 챗봇의 응급 증상 분류기입니다"), "classify")
        self.assertEqual(gu.role_of(g, "그 밖"), "other")

    def test_unknown_model_has_no_price(self):
        self.assertIsNone(gu.cost_usd("some-new-model", 100, 100))
        self.assertEqual(gu.price_of("models/gemini-3.5-flash-lite"), (0.30, 2.50))

    def test_pace_called_per_attempt(self):
        g, _ = fake_generate([resp("ok", 1, 1)])
        waits = []
        gu.install(g, gu.Meter(), pace=lambda m: 1.5, sleep=waits.append)
        g._call("q", "객관식 시스템")
        self.assertEqual(waits, [1.5])


class AnswerModels(unittest.TestCase):
    def rows(self):
        return [{"q": i, "q_type": "1", "qa_id": f"q{i}", "question": f"문제{i}", "answer": "1"} for i in range(100)] + [
            {"q_type": "2", "qa_id": "essay", "question": "서술", "answer": "x"}]

    def test_sample_fixed_seed_and_mcq_only(self):
        a = eam.sample_questions(self.rows(), 50, 0)
        b = eam.sample_questions(self.rows(), 50, 0)
        self.assertEqual([d["qa_id"] for d in a], [d["qa_id"] for d in b])
        self.assertEqual(len(a), 50)
        self.assertNotIn("essay", [d["qa_id"] for d in a])
        self.assertNotEqual([d["qa_id"] for d in a], [d["qa_id"] for d in eam.sample_questions(self.rows(), 50, 1)])

    def test_sample_does_not_touch_global_random(self):
        import random

        random.seed(123)
        want = random.random()
        random.seed(123)
        eam.sample_questions(self.rows(), 50, 0)
        self.assertEqual(random.random(), want)

    def test_estimate(self):
        calls, cost, parts = eam.estimate(50, list(eam.DEFAULT_MODELS))
        self.assertEqual(calls["gemini-3.5-flash-lite"], 100)  # 확장 50 + 답변 50
        self.assertEqual(calls["gemini-3.8-flash"], 50)
        self.assertEqual(calls["gemini-3.1-pro"], 50)
        self.assertAlmostEqual(cost, sum(parts.values()))
        self.assertLess(cost, 5.0)
        self.assertGreater(parts["gemini-3.1-pro"], parts["gemini-3.8-flash"])

    def test_disagreements(self):
        models = ["a", "b"]
        rows = [
            {"qa_id": "1", "model": "a", "abstained": False, "correct": True},
            {"qa_id": "1", "model": "b", "abstained": False, "correct": False},
            {"qa_id": "2", "model": "a", "abstained": False, "correct": True},
            {"qa_id": "2", "model": "b", "abstained": False, "correct": True},
            {"qa_id": "3", "model": "a", "abstained": True, "correct": False},
            {"qa_id": "3", "model": "b", "abstained": True, "correct": False},
            {"qa_id": "4", "model": "a", "abstained": False, "correct": True},  # b 결과 없음: 제외
        ]
        self.assertEqual(eam.disagreements(rows, models), {"1": {"a": "O", "b": "X"}})

    def run_main(self, *argv):
        with tempfile.TemporaryDirectory() as d:
            qa = Path(d) / "qa.jsonl"
            qa.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in self.rows()), encoding="utf-8")
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", ["x", "--qa", str(qa), *argv]), redirect_stdout(buf):
                try:
                    eam.main()
                    code = 0
                except SystemExit as e:
                    code = e.code
        return code, buf.getvalue()

    def test_dry_run_prints_estimate_and_needs_no_key(self):
        with mock.patch.dict("os.environ", {}, clear=False):
            code, out = self.run_main("--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("예상 Gemini 호출", out)
        self.assertIn("예상 비용", out)
        self.assertIn("합계 $", out)

    def test_refuses_when_estimate_exceeds_max_cost(self):
        code, out = self.run_main("--max-cost", "0.5")
        self.assertEqual(code, 3)
        self.assertIn("실행하지 않습니다", out)

    def test_real_run_requires_data_dir(self):
        code, _ = self.run_main()
        self.assertNotEqual(code, 0)

    def test_summary_has_no_raw_text(self):
        rows = [{"qa_id": "q1", "model": "m", "gold": 1, "pred": 1, "correct": True, "abstained": False,
                 "dt": 1.0, "tin": 10, "tout": 2}]
        buf = io.StringIO()
        with redirect_stdout(buf):
            eam.summarize(rows, ["m"], None)
        self.assertIn("100.0%", buf.getvalue())


class EmergencyScriptSummary(unittest.TestCase):
    def test_summary_lines_with_per_item_average(self):
        m = gu.Meter()
        m.add("gemini-3.5-flash-lite", "classify", 1000, 100, 0.5)
        m.add("gemini-3.5-flash-lite", "classify", 3000, 300, 0.5)
        text = "\n".join(m.summary_lines(n_items=2))
        self.assertIn("호출 2회", text)
        self.assertIn("입력 4,000", text)
        self.assertIn("문항당 평균 입력 2000·출력 200", text)
        self.assertIn("합계 추정 $", text)

    def test_live_script_prints_usage_in_summary(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("live_script", ROOT / "scripts" / "eval_emergency_live.py")
        live = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(live)
        from backend import emergency as em

        live.METER = gu.Meter()
        live.METER.add("gemini-3.5-flash-lite", "classify", 2000, 50, 0.4)
        buf = io.StringIO()
        with redirect_stdout(buf):
            live.run_table(em, SimpleNamespace(no_gemini=True, start=1, sleep=0))
        out = buf.getvalue()
        self.assertIn("토큰 사용량", out)
        self.assertIn("gemini-3.5-flash-lite", out)
        live.METER = None
        buf = io.StringIO()
        with redirect_stdout(buf):
            live.run_table(em, SimpleNamespace(no_gemini=True, start=1, sleep=0))
        self.assertNotIn("토큰 사용량", buf.getvalue())

    def test_empty_meter(self):
        self.assertIn("기록 없음", gu.Meter().summary_lines()[0])


if __name__ == "__main__":
    unittest.main()
