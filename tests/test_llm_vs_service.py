"""LLM 단독 vs 서비스 비교 스크립트 오프라인 테스트. generate.py 는 진짜를 쓰고 Gemini 클라이언트와 검색만 가짜로 바꾼다."""

import csv
import io
import json
import re
import sys
import tempfile
import threading
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import generate  # noqa: E402
from scripts import eval_llm_vs_service as ev  # noqa: E402
from scripts import gemini_usage as gu  # noqa: E402

LITE, STRONG = ev.BASE_MODEL, ev.STRONG_MODEL


def qa_rows():
    mcq = [{"qa_id": i, "ds": "esstl", "q_type": 1, "question": f"객관식문항{i}\n1) 가\n2) 나", "answer": "2) 나"} for i in range(8)]
    text = [{"qa_id": 100 + i, "ds": "prof", "q_type": 2 + i % 2, "question": f"서술문항{i} 치료는?", "answer": f"기준답안{i}"} for i in range(6)]
    return mcq + text


class FakeGemini:
    """단독은 1번(오답), 자료가 있으면 2번(정답). 서술: 단독 답은 '모델단독답', 서비스 답은 근거 번호가 붙은 문장."""

    def __init__(self, fail=None):
        self.calls, self.fail, self.lock = [], fail, threading.Lock()
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, model, contents, config):
        s = config.system_instruction
        with self.lock:
            self.calls.append((model, s, contents))
        if self.fail:
            self.fail(model, s, contents)
        if s.startswith(generate.SYS_QUERY):
            text = "NONE" if "문항3" in contents else "ko: 검색\nen: search"
        elif s == generate.SYS_MCQ:
            text = "정답: 2" if "[자료]" in contents or model == STRONG else "정답: 1"
        elif s == generate.SYS_LLM:
            text = "모델단독답입니다."
        elif s == ev.JUDGE_SYSTEM:
            good = "수술이 표준입니다" in contents
            text = json.dumps({"verdict": "correct" if good else "wrong", "missing": not good, "danger": "서술문항1" in contents and not good})
        else:
            text = "수술이 표준입니다 [1]. 용량은 999mg입니다 [1]."
        return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(
            prompt_token_count=100, candidates_token_count=10, thoughts_token_count=0))

    def judged(self):
        return [c for m, s, c in self.calls if s == ev.JUDGE_SYSTEM]


def search_fn(q, k=5, **kw):
    return [{"text": "수술이 표준 치료다.", "score": 0.9, "cos": 0.9, "c_id": "1", "ds": "esstl", "src": "교과서", "title": "t"}]


def run(gemini, out, *args, rows=None):
    buf, code = io.StringIO(), 0
    with tempfile.TemporaryDirectory() as d:
        qa = Path(d) / "qa.jsonl"
        qa.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows or qa_rows()), encoding="utf-8")
        argv = ["x", args[0], "--qa", str(qa), "--data-dir", d, "--out-dir", str(out), *args[1:]]
        fake_search = types.SimpleNamespace(load=lambda *a, **k: None, search=search_fn)
        with mock.patch.dict(sys.modules, {"search": fake_search, "dotenv": None}), \
                mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k-test-secret"}), \
                mock.patch("google.genai.Client", lambda **k: gemini), mock.patch.object(gu.time, "sleep", lambda s: None), \
                mock.patch.object(sys, "argv", argv), redirect_stdout(buf), redirect_stderr(buf):
            try:
                ev.main()
            except SystemExit as e:
                code = e.code
    return code, buf.getvalue()


class EndToEnd(unittest.TestCase):
    def setUp(self):
        saved = {k: getattr(generate, k) for k in ("_client", "_search_fn", "_search_kind", "MODEL", "_call", "EXPAND_CACHE_TTL")}
        self.addCleanup(lambda: [setattr(generate, k, v) for k, v in saved.items()])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.call = generate._call

    def test_mcq_scores_models_and_abstention(self):
        g = FakeGemini()
        code, text = run(g, self.out, "mcq", "--n", "8")
        self.assertEqual(code, 0, text)
        self.assertIs(generate._call, self.call)  # 원래 함수로 돌려놓는다
        done = ev.load_done(self.out / "mcq.jsonl")
        self.assertEqual(len(done), 24)
        self.assertTrue(done[("esstl:1", f"rag:{LITE}")]["correct"])
        self.assertFalse(done[("esstl:1", f"llm:{LITE}")]["correct"])
        self.assertTrue(done[("esstl:1", f"llm:{STRONG}")]["correct"])
        self.assertEqual(done[("esstl:3", f"rag:{LITE}")]["reason"], "not_answerable")
        # 스레드가 섞여도 모델이 바뀌지 않는다: 자료가 붙은 호출은 모두 Flash-Lite
        self.assertEqual({m for m, s, c in g.calls if "[자료]" in c}, {LITE})
        self.assertEqual(sum(m == STRONG for m, _, _ in g.calls), 8)
        self.assertIn("87.5% (7/8", text)
        self.assertIn("서비스는 보류 0개", text)
        self.assertNotIn("객관식문항", (self.out / "mcq.jsonl").read_text(encoding="utf-8") + (self.out / "report.md").read_text(encoding="utf-8"))

    def test_open_uses_service_answer_and_blind_judge(self):
        g = FakeGemini()
        code, text = run(g, self.out, "open", "--n", "6")
        self.assertEqual(code, 0, text)
        done = ev.load_done(self.out / "open.jsonl")
        rag = done[("prof:100", f"rag:{LITE}")]
        self.assertNotIn("999mg", rag["answer"])  # 원문 대조까지 거친 실제 서비스 답
        self.assertEqual(rag["omitted"], 1)
        self.assertTrue(done[("prof:103", f"rag:{LITE}")]["abstained"])
        self.assertEqual(done[("prof:103", f"rag:{LITE}")]["detail"], "expansion NONE")  # 보류 원인을 남긴다
        self.assertIn("서비스가 보류한 이유: expansion NONE 1개", text)
        self.assertEqual(len(g.judged()), 11)  # 12개 답 중 보류 1개는 심판을 부르지 않는다
        for p in g.judged():
            self.assertIn("기준답안", p)
            self.assertIsNone(re.search(r"\[\d", p))
            self.assertNotIn("표준 치료다", p)  # 검색 자료를 보여 주지 않는다
        self.assertIn("위험한 오류로 채점된 답 1개", text)
        with open(self.out / "review.csv", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        self.assertIn("사람 판정", rows[0])
        self.assertEqual(len(rows), 1 + 12)
        self.assertNotIn("서술문항", (self.out / "report.md").read_text(encoding="utf-8"))

        (self.out / "review.csv").write_text("사람이 적음", encoding="utf-8")
        g2 = FakeGemini()
        code, text = run(g2, self.out, "open", "--n", "6")
        self.assertEqual((code, g2.calls), (0, []))  # 모두 재사용
        self.assertEqual((self.out / "review.csv").read_text(encoding="utf-8"), "사람이 적음")

    def test_resume_only_errors_and_extend(self):
        def fail(m, s, c):
            if m == STRONG and "문항5" in c:
                raise RuntimeError("400 bad: 객관식문항5\n1) 가\n2) 나 k-test-secret")

        code, text = run(FakeGemini(fail), self.out, "mcq", "--n", "8")
        self.assertEqual(code, 0)
        self.assertIn("뺀 문항 1개", text)
        saved = (self.out / "mcq.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("객관식문항5", saved + text)
        self.assertNotIn("k-test-secret", saved + text)
        g = FakeGemini()
        code, text = run(g, self.out, "mcq", "--n", "8")
        self.assertEqual((code, len(g.calls)), (0, 1))

    def test_quota_stops_with_code_4(self):
        def fail(m, s, c):
            raise RuntimeError("429 RESOURCE_EXHAUSTED PerDay")

        g = FakeGemini(fail)
        code, text = run(g, self.out, "open", "--n", "6", "--workers", "1")
        self.assertEqual((code, len(g.calls)), (4, 1))
        self.assertIn("하루 한도", text)
        self.assertIs(generate._call, self.call)

    def test_changed_conditions_refused(self):
        run(FakeGemini(), self.out, "mcq", "--n", "2")
        g = FakeGemini()
        with mock.patch.object(generate, "SYS_MCQ", generate.SYS_MCQ + " 바뀜"):
            code, _ = run(g, self.out, "mcq", "--n", "2")
        self.assertIn("prompt_hash", str(code))
        self.assertEqual(g.calls, [])

    def test_skip_uses_only_new_questions(self):
        run(FakeGemini(), self.out / "a", "open", "--n", "4")
        code, text = run(FakeGemini(), self.out / "b", "open", "--n", "4", "--skip", "4")
        self.assertEqual(code, 0, text)
        a, b = ({k for k, _ in ev.load_done(self.out / d / "open.jsonl")} for d in "ab")
        self.assertEqual((len(a), len(b), a & b), (4, 2, set()))
        g = FakeGemini()
        self.assertIn("skip", str(run(g, self.out / "a", "open", "--n", "4", "--skip", "4")[0]))  # 같은 폴더에 섞지 않는다
        self.assertIn("문항이 없습니다", str(run(g, self.out / "c", "open", "--skip", "6")[0]))
        self.assertEqual(g.calls, [])

    def test_dry_run_budget_and_repo_path(self):
        g = FakeGemini()
        self.assertEqual(run(g, self.out, "mcq", "--dry-run")[0], 0)
        self.assertEqual(run(g, self.out, "mcq", "--max-cost", "0.0001")[0], 3)
        self.assertEqual(run(g, ROOT / "eval" / "out", "mcq")[0], 2)
        self.assertIn("PRICES", str(run(g, self.out, "open", "--judge", "unknown-model")[0]))
        self.assertEqual(g.calls, [])


class Parts(unittest.TestCase):
    def test_pick_prefix_stable_and_excludes(self):
        rows = [{"qa_id": i, "ds": "esstl", "q_type": "1", "question": "q", "answer": "1"} for i in range(50)]
        a, pool = ev.pick(rows, "mcq", 10, 0, {"esstl:7"})
        b, _ = ev.pick(rows[::-1], "mcq", 49, 0, {"esstl:7"})
        self.assertEqual((pool, a), (49, b[:10]))
        self.assertNotIn(7, [r["qa_id"] for r in b])
        bare = [{k: v for k, v in r.items() if k != "ds"} for r in rows]
        self.assertEqual(ev.pick(bare, "mcq", 50, 0, {"esstl:7"})[1], 49)

    def test_real_exclusion_list(self):
        keys = ev.excluded_keys()
        self.assertGreaterEqual(len(keys), 100)
        self.assertIn("prof:622898", keys)

    def test_paired(self):
        s = ev.paired([1] * 5 + [0] * 15 + [1] * 80, [0] * 5 + [1] * 15 + [1] * 80)
        self.assertEqual((s["only_a"], s["only_b"]), (5, 15))
        self.assertAlmostEqual(s["diff"], 0.10)
        self.assertAlmostEqual(s["p"], 0.0414, places=4)
        self.assertAlmostEqual(s["ci"][0], 0.0145, places=3)
        self.assertEqual(ev.reading(s), "서비스가 더 높음")
        self.assertIn("말할 수 없음", ev.reading(ev.paired([1, 0], [0, 1])))

    def test_verdict_format(self):
        self.assertEqual(ev.parse_verdict('```json\n{"verdict":"partial","missing":true,"danger":false}\n```')["verdict"], "partial")
        for bad in ("", "맞음", '{"verdict":"good","missing":true,"danger":false}', '{"verdict":"wrong"}', "[]"):
            with self.assertRaises(ValueError):
                ev.parse_verdict(bad)

    def test_price_change_date(self):
        for day, want in (("2026-12-31", (0.75, 3.75)), ("2027-01-01", (1.50, 7.50))):
            with mock.patch.object(gu.time, "strftime", lambda f: day):
                self.assertEqual(gu.price_of("gemini-3.8-flash"), want)
        self.assertEqual(gu.price_of("gemini-4-carbon"), (4.00, 20.00))


if __name__ == "__main__":
    unittest.main()
