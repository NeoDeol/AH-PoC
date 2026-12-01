"""답변 모델 비교의 이어하기: 이전 기록 재사용 안내, 오류 행 재시도 때 저장된 검색어 확장 재사용. Gemini·검색을 쓰지 않는다."""

import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import eval_answer_models as eam  # noqa: E402


def qa_rows():
    return [{"q": i, "q_type": "1", "qa_id": f"q{i}", "question": f"문제{i}", "answer": "1"} for i in range(20)]


class FakeEnv:
    """generate·search 가짜. 확장은 처음 부를 때만 [원 질문], 그 뒤 새로 부르면 [] (NONE → 보류)를 돌려준다.
    그래서 재시도가 저장된 확장을 쓰지 않고 새로 확장하면 결과가 달라져 드러난다."""

    def __init__(self, fail_call=None):
        self.expand_calls = 0
        self.answer_calls = 0
        self.fail_call = fail_call  # 이 번호(1부터)의 답변 호출은 한 번 504 오류
        self.seen = set()
        g = types.SimpleNamespace()
        g.setup = lambda api_key=None, search_fn=None, model=None: None
        g.parse_choice = lambda a: int(a)

        def expand_query(question):
            self.expand_calls += 1
            if question in self.seen:
                return []
            self.seen.add(question)
            return [question]

        g.expand_query = expand_query

        def answer_mcq(question, mode):
            self.answer_calls += 1
            if self.answer_calls == self.fail_call:
                raise RuntimeError("504 DEADLINE_EXCEEDED")
            queries = g.expand_query(question)  # main이 바꿔 끼운 (저장·캐시하는) 버전
            if not queries:
                return None, "", 0.0, "not_answerable"
            return 1, "1", 0.9, None

        g.answer_mcq = answer_mcq
        self.generate = g
        self.search = types.SimpleNamespace(load=lambda *a, **k: None, search=lambda *a, **k: [])


def run(env, out_dir, *extra):
    with tempfile.TemporaryDirectory() as d:
        qa = Path(d) / "qa.jsonl"
        qa.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in qa_rows()), encoding="utf-8")
        argv = ["x", "--qa", str(qa), "--data-dir", d, "--out-dir", str(out_dir), "--n", "2", "--seed", "0",
                "--models", "m-a,m-b", "--max-cost", "5", *extra]
        buf = io.StringIO()
        mods = {"generate": env.generate, "search": env.search, "dotenv": None}  # dotenv None → ImportError (로컬 .env를 열지 않는다)
        with mock.patch.dict(sys.modules, mods), mock.patch.dict("os.environ", {"GEMINI_API_KEY": "k-test"}), \
                mock.patch.object(sys, "argv", argv), mock.patch.object(eam.gemini_usage, "install", lambda *a, **k: None), \
                redirect_stdout(buf):
            try:
                eam.main()
                code = 0
            except SystemExit as e:
                code = e.code
    return code, buf.getvalue()


class Rerun(unittest.TestCase):
    def test_error_row_retry_reuses_stored_expansion(self):
        with tempfile.TemporaryDirectory() as out:
            env1 = FakeEnv(fail_call=2)  # 첫 문항의 두 번째 모델 호출이 오류
            code, text1 = run(env1, out)
            self.assertEqual(code, 0)
            self.assertIn("이전 기록 없음", text1)
            self.assertEqual(env1.expand_calls, 2)  # 문항당 한 번만 확장 (두 모델이 공유)
            exp = eam.load_expansions(str(Path(out) / eam.EXPANSIONS_FILE))
            self.assertEqual(len(exp), 2)
            self.assertTrue(all(len(v) == 1 for v in exp.values()))  # 둘 다 [원 질문]

            env2 = FakeEnv()
            env2.seen = {q for v in exp.values() for q in v}  # 새로 확장하면 [] 가 나오는 상태 (재확장 여부를 드러냄)
            code, text2 = run(env2, out)
            self.assertEqual(code, 0)
            self.assertIn("이전 기록 3건 재사용", text2)
            self.assertIn("이전 오류 행 재시도 1건", text2)
            self.assertIn("저장된 검색어 확장 2건 재사용", text2)
            self.assertEqual(env2.answer_calls, 1)  # 오류 행 하나만 다시 부른다
            rows = [json.loads(x) for x in (Path(out) / "answer_models.jsonl").read_text(encoding="utf-8").splitlines()]
            last = rows[-1]
            self.assertFalse(last.get("error"))
            self.assertFalse(last["abstained"])  # 새로 확장했다면 NONE → 보류가 됐을 것
            self.assertTrue(last["correct"])
            self.assertEqual(len(exp), len(eam.load_expansions(str(Path(out) / eam.EXPANSIONS_FILE))))  # 확장을 새로 저장하지 않음

    def test_all_reused_says_no_new_calls(self):
        with tempfile.TemporaryDirectory() as out:
            run(FakeEnv(), out)
            code, text = run(FakeEnv(), out)
            self.assertEqual(code, 0)
            self.assertIn("이전 기록 4건 재사용", text)
            self.assertIn("새 Gemini 답변 호출 없음", text)

    def test_expansion_file_has_no_question_text_only_ids(self):
        with tempfile.TemporaryDirectory() as out:
            run(FakeEnv(), out)
            lines = (Path(out) / eam.EXPANSIONS_FILE).read_text(encoding="utf-8").splitlines()
            self.assertEqual({tuple(json.loads(x)) for x in lines}, {("qa_id", "queries")})

    def test_reuse_note_counts(self):
        done = {("q1", "a"): {}, ("q1", "b"): {}}
        wanted = {("q1", "a"), ("q1", "b"), ("q2", "a")}
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "r.jsonl")
            Path(p).write_text(json.dumps({"qa_id": "q2", "model": "a", "error": "ServerError"}) + "\n", encoding="utf-8")
            note = eam.reuse_note(p, done, wanted, ["a", "b"], {"q1": ["x"]}, ["q1", "q2"])
        self.assertIn("이전 기록 2건 재사용", note)
        self.assertIn("a 1, b 1", note)
        self.assertIn("새로 호출할 답변 1건 / 전체 3건", note)
        self.assertIn("재시도 1건", note)
        self.assertIn("검색어 확장 1건", note)


class RecordingQuestions(unittest.TestCase):
    """녹화 질문 반복 판정 (--questions, --repeat)"""

    @classmethod
    def setUpClass(cls):
        from backend import emergency as em
        from scripts import eval_emergency_live as live

        cls.em, cls.live = em, live

    def run_q(self, items, id_seq, repeat=3):
        seq = iter(id_seq)
        args = types.SimpleNamespace(repeat=repeat, no_gemini=False, sleep=0)
        buf = io.StringIO()
        with mock.patch.object(self.em, "gemini_classify", lambda t: next(seq)), redirect_stdout(buf):
            code = self.live.run_questions(self.em, args, items)
        return code, buf.getvalue()

    def test_parse_lines(self):
        items = self.live.parse_question_lines("# 메모\n\n숨이 차요 | E2\n두통이 있어요 | 해당 없음\n죽고 싶어요 | E1-정신\n약 | 먹었어요 | E1*\n")
        self.assertEqual(items, [("숨이 차요", "E2"), ("두통이 있어요", "NONE"), ("죽고 싶어요", "E1_MENTAL"), ("약 | 먹었어요", "E1*")])

    def test_parse_errors_report_line_number_only(self):
        for bad in ("형식 없음\n", "질문 | 모르는등급\n", "\n# x\n | E1\n", "# 주석만\n"):
            with self.assertRaises(ValueError) as cm:
                self.live.parse_question_lines(bad)
            self.assertNotIn("모르는등급", str(cm.exception))
            self.assertNotIn("형식 없음", str(cm.exception))

    def test_stable_all_in_range(self):
        code, out = self.run_q([("두통이 있어요", "NONE")], [[], [], []])
        self.assertEqual(code, 0)
        self.assertIn("1회 최종 | 2회 최종 | 3회 최종", out)
        self.assertIn("| 안정 |", out)

    def test_variation_inside_allowed_range_is_flagged_but_passes(self):
        code, out = self.run_q([("숨을 쉴 수가 없어요", "E1")], [["1-나-2"], ["1-나-2", "2-나"], ["1-나-2"]])
        self.assertEqual(code, 0)
        self.assertIn("허용 범위 안에서 변동", out)
        self.assertIn("회차마다 최종 등급이 달라졌지만 매번 허용 범위 안인 질문 1개", out)

    def test_one_out_of_range_run_fails(self):
        code, out = self.run_q([("두통이 있어요", "NONE")], [[], ["2-나"], []])
        self.assertEqual(code, 1)
        self.assertIn("✗ 기대 밖 1/3회", out)
        self.assertIn("기대 밖이 한 번이라도 있는 질문 1개 (1번)", out)

    def test_cli_rules(self):
        import subprocess

        script = str(ROOT / "scripts" / "eval_emergency_live.py")
        r = subprocess.run([sys.executable, "-X", "utf8", script, "--repeat", "3", "--no-gemini"],
                           capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--repeat", r.stderr)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "q.txt"
            f.write_text("두통이 있어요 | NONE\n죽고 싶어요 | E1-정신\n", encoding="utf-8")
            r = subprocess.run([sys.executable, "-X", "utf8", script, "--questions", str(f), "--repeat", "3", "--no-gemini"],
                               capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("2문항 × 3회", r.stdout)


if __name__ == "__main__":
    unittest.main()
