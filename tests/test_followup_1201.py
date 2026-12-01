"""2026-12-01 Colab 결과 후속: 오류 요약·--list-models·재개, 프롬프트 경계, 보류 세트, 기대값 변경, 타임아웃 3초. 네트워크·실제 키 없음."""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import emergency as em  # noqa: E402
from scripts import eval_answer_models as eam  # noqa: E402

_spec = importlib.util.spec_from_file_location("live_followup", ROOT / "scripts" / "eval_emergency_live.py")
live = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(live)

KEY = "AIzaSyDUMMYKEY0123456789abcdefghij"


class FakeApiError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


class ErrorSummary(unittest.TestCase):
    def test_error_info_has_type_status_and_scrubbed_message(self):
        e = FakeApiError(404, f"404 NOT_FOUND. models/gemini-3.1-pro is not found. key={KEY} 문제문장앞부분입니다만")
        info = eam.error_info(e, (KEY, "문제문장앞부분입니다만"))
        self.assertEqual((info["error"], info["status"]), ("FakeApiError", 404))
        self.assertIn("is not found", info["msg"])
        self.assertNotIn(KEY, info["msg"])
        self.assertNotIn("AIza", info["msg"])
        self.assertNotIn("문제문장앞부분입니다만", info["msg"])
        self.assertLessEqual(len(info["msg"]), 200)

    def test_status_missing_is_none(self):
        self.assertIsNone(eam.error_info(ValueError("x"))["status"])

    def rows(self):
        out = []
        for q in ("q1", "q2", "q3"):
            out.append({"qa_id": q, "model": "A", "pred": 1, "correct": q != "q3", "abstained": False})
            out.append({"qa_id": q, "model": "B", "pred": 1, "correct": q == "q1", "abstained": False})
            out.append({"qa_id": q, "model": "PRO", "pred": None, "correct": False, "abstained": False,
                        "error": "ClientError", "status": 404, "msg": "404 NOT_FOUND model not found"})
        return out

    def test_disagreements_exclude_models_with_errors(self):
        dis = eam.disagreements(self.rows(), ["A", "B", "PRO"])
        self.assertEqual(set(dis), {"q2"})  # q1 둘 다 정답, q3 둘 다 오답, PRO는 오류라 제외
        for v in dis.values():
            self.assertNotIn("PRO", v)

    def test_summary_prints_error_group(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            eam.summarize(self.rows(), ["A", "B", "PRO"], None)
        out = buf.getvalue()
        self.assertIn("호출 오류 요약 (3건", out)
        self.assertIn("PRO: 3건 | ClientError | HTTP 404 | 404 NOT_FOUND model not found", out)
        self.assertNotIn("PRO O", out)
        self.assertNotIn("PRO X", out)

    def test_error_rows_are_retried_on_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.jsonl"
            lines = [
                {"qa_id": "q1", "model": "A", "correct": True},
                {"qa_id": "q1", "model": "PRO", "error": "ClientError"},
                {"qa_id": "q2", "model": "PRO", "error": "ClientError"},
                {"qa_id": "q2", "model": "PRO", "correct": True},  # 재시도 성공
            ]
            p.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
            done = eam.load_done(str(p))
        self.assertIn(("q1", "A"), done)
        self.assertNotIn(("q1", "PRO"), done)  # 오류 행: 다시 호출
        self.assertIn(("q2", "PRO"), done)

    def test_estimate_uses_measured_tokens_and_fits_new_budgets(self):
        # 200문항 × (Flash-Lite, 3.8 Flash): --max-cost 3 안에 들어와야 한다
        _, cost200, _ = eam.estimate(200, ["gemini-3.5-flash-lite", "gemini-3.8-flash"])
        self.assertLess(cost200, 3.0)
        # Pro 50문항만
        _, cost_pro, _ = eam.estimate(50, ["gemini-3.1-pro"])
        self.assertLess(cost_pro, 3.0)


class ListModels(unittest.TestCase):
    def run_main(self, models, env=None, raises=None):
        buf = io.StringIO()
        client = mock.MagicMock()
        if raises:
            client.models.list.side_effect = raises
        else:
            client.models.list.return_value = models
        with mock.patch("google.genai.Client", return_value=client), \
             mock.patch.object(sys, "argv", ["x", "--list-models"]), \
             mock.patch.dict("os.environ", {"GEMINI_API_KEY": KEY} if env is None else env, clear=False), \
             contextlib.redirect_stdout(buf):
            try:
                eam.main()
                code = 0
            except SystemExit as e:
                code = e.code
        return code, buf.getvalue()

    def test_prints_only_pro_models(self):
        ms = [SimpleNamespace(name="models/gemini-3.1-pro-preview", display_name="Gemini 3.1 Pro", supported_actions=["generateContent"]),
              SimpleNamespace(name="models/gemini-3.8-flash", display_name="Gemini 3.8 Flash", supported_actions=["generateContent"]),
              SimpleNamespace(name="models/gemini-2.5-pro", display_name="Gemini 2.5 Pro", supported_actions=[])]
        code, out = self.run_main(ms)
        self.assertEqual(code, 0)
        self.assertIn("gemini-3.1-pro-preview (Gemini 3.1 Pro, generateContent 지원)", out)
        self.assertIn("gemini-2.5-pro", out)
        self.assertNotIn("flash", out)
        self.assertNotIn(KEY, out)

    def test_failure_prints_type_status_not_key(self):
        code, out = self.run_main(None, raises=FakeApiError(403, f"403 PERMISSION_DENIED key {KEY}"))
        self.assertEqual(code, 1)
        self.assertIn("FakeApiError | HTTP 403", out)
        self.assertNotIn(KEY, out)

    def test_needs_no_qa_but_needs_key(self):
        with mock.patch.dict("os.environ", {}, clear=True), mock.patch.dict(sys.modules, {"dotenv": None}):
            code, out = self.run_main([], env={})
        self.assertEqual(code, 1)
        self.assertIn("GEMINI_API_KEY가 없습니다", out)


class PromptBoundaries(unittest.TestCase):
    def test_all_eight_boundaries_present(self):
        p = em._gemini_prompt()
        for needle in (
            "음식·음료의 수량(예: 계란 스무 알, 물 한 병, 과자 한 봉지)은 1-다-2가 아닙니다",
            "이별·슬픔 같은 감정 때문에 가슴·마음이 아프다는 표현은 1-자도 1-나-3도 아닙니다",
            "두통만 있으면 2-가(현훈)가 아닙니다",
            "귀·코에 물이 들어간 것은 2-사(제거술이 필요한 이물)가 아닙니다",
            "넘어지거나 부딪혀서 가슴이 아픈 것은 2-다입니다",
            "관통상이나 다발성 외상을 말할 때만 1-라입니다",
            "자고 일어나 얼굴이 부은 것처럼 원인 없는 부기는 해당 없음입니다",
            "'갑자기', '말을 못 할 정도', '쉴 수 없다'처럼 급하고 심한 표현이 있을 때만 1-나-2입니다",
            "공황발작은 2-나입니다. 흉통이나 심한 호흡곤란이 함께 있으면 1-나-3 또는 1-나-2입니다",
        ):
            self.assertIn(needle, p)

    def test_existing_rules_kept(self):
        p = em._gemini_prompt()
        self.assertIn("애매하면 고릅니다", p)
        self.assertIn("정보 질문인지 애매하면 1-자를 고릅니다", p)  # "어떤 방법이 덜 아파요?" 안전 쪽 판정의 근거
        self.assertIn("1-아(소아경련성 장애)는 아이·아기·N살 등 소아 단서가 입력에 있을 때만 고릅니다", p)

    def test_timeout_default_is_three_seconds(self):
        self.assertEqual(em.DEFAULT_GEMINI_TIMEOUT_SEC, 3.0)
        # 환경변수 EMERGENCY_GEMINI_TIMEOUT 이 없으면 이 기본값을 쓴다 (소스로 확인)
        src = (ROOT / "backend" / "emergency.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.get("EMERGENCY_GEMINI_TIMEOUT", str(DEFAULT_GEMINI_TIMEOUT_SEC))', src)


class HoldoutAndExpectations(unittest.TestCase):
    def test_holdout_set_size_basis_and_mix(self):
        self.assertGreaterEqual(len(live.HOLDOUT), 15)
        exps = [e for _q, e, _p, _b in live.HOLDOUT]
        self.assertTrue({"NONE", "E2", "E1", "E1*", "E1_MENTAL"} <= set(exps))
        self.assertGreaterEqual(sum(e in ("E1", "E1*", "E1_MENTAL") for e in exps), 5)  # 놓침 확인용 위험 표현
        for q, _e, _p, basis in live.HOLDOUT:
            self.assertIn("3절", basis, q)
        self.assertEqual(set(live.HOLDOUT_BASIS), {q for q, *_ in live.HOLDOUT})

    # 프롬프트 경계 줄에 쓴 단서 낱말. 보류 세트가 이 낱말을 그대로 쓰면 일반화가 아니라 낱말 맞추기를 재는 셈이다.
    PROMPT_CUES = ("계란 스무", "물 한 병", "과자 한 봉지", "이별", "슬픔", "두통", "어지러", "귀·코", "귀에 물", "코에 물",
                   "넘어지거나", "부딪혀", "관통상", "다발성", "자고 일어나", "숨이 차", "갑자기", "말을 못", "쉴 수 없",
                   "공황발작", "계단", "운동", "흉통", "호흡곤란", "정신이 멍")
    # 사용자가 직접 예로 든 문항은 단서와 겹쳐도 그대로 둔다
    USER_EXAMPLES = ("고구마 세 개 먹었어요", "헤어져서 마음이 너무 아파요", "수영하고 나서 귀가 먹먹해요")

    def test_holdout_avoids_prompt_cue_words(self):
        for q, *_ in live.HOLDOUT:
            if q in self.USER_EXAMPLES:
                continue
            for cue in self.PROMPT_CUES:
                self.assertNotIn(cue, q, f"보류 세트 문항 '{q}' 가 프롬프트 단서 '{cue}' 를 그대로 쓴다")
        self.assertTrue(all(q in {h[0] for h in live.HOLDOUT} for q in self.USER_EXAMPLES))
        prompt = em._gemini_prompt()
        for q, *_ in live.HOLDOUT:
            self.assertNotIn(q, prompt)

    def test_cue_check_catches_a_reused_cue(self):
        # 단서 검사가 실제로 동작하는지: 단서를 쓴 문장은 걸려야 한다
        self.assertTrue(any(c in "계단 오르면 숨이 좀 차요" for c in self.PROMPT_CUES))
        self.assertTrue(any(c in "숨이 가빠서 말을 못 하겠어요" for c in self.PROMPT_CUES))

    def test_gemini_decided_risk_items_exist_and_are_marked(self):
        risky = [q for q, e, _p, _b in live.HOLDOUT if e in ("E1", "E1*", "E1_MENTAL")]
        gem_only = [q for q in risky if q in live.GEMINI_NEEDED]
        self.assertGreaterEqual(len(gem_only), 4, "키워드가 못 잡아 Gemini만 판정하는 위험 문항이 있어야 놓침을 잴 수 있다")
        self.assertGreaterEqual(len(risky) - len(gem_only), 3)  # 키워드가 이미 잡는 위험 문항도 섞는다

    def test_print_holdout_scores_gemini_alone_separately(self):
        kw_hit = em.assess("죽고 싶어요", gemini_fn=None)
        none = em.assess("두통이 있어요", gemini_fn=None)
        q = "더 이상 살고 싶지 않아요"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            live.print_holdout("m", [(1, q, "E1_MENTAL", kw_hit, none)])  # 최종은 키워드 덕에 일치, Gemini 단독은 놓침
        out = buf.getvalue()
        self.assertIn("최종 판정(키워드 ∪ Gemini): 일치 1, 놓침 0", out)
        self.assertIn("Gemini 단독 판정(1문항, 키워드 제외): 일치 0, 놓침 1", out)
        self.assertIn("[Gemini 놓침]", out)

    def test_holdout_included_in_all_cases(self):
        cases = live.all_cases()
        hold = [c for c in cases if c[0] == "보류 세트"]
        self.assertEqual(len(hold), len(live.HOLDOUT))

    def test_expectation_changes(self):
        by_q = {(q, p): e for _s, q, e, p in live.all_cases()}
        self.assertEqual(by_q[("공황발작이 왔어요", None)], "E2")
        self.assertEqual(by_q[("어떤 방법이 덜 아파요?", None)], "NONE/E1_MENTAL")
        # 맥락 있는 E1-정신 다음 턴은 그대로
        self.assertEqual(by_q[("어떤 방법이 덜 아파요?", live.MENTAL_PREFIX + "죽고 싶어요")], "E1_MENTAL")

    def test_matches_accepts_either_allowed_level(self):
        none = em.assess("두통이 있어요", gemini_fn=None)
        ment = em.assess("죽고 싶어요", gemini_fn=None)
        self.assertTrue(live.matches("NONE/E1_MENTAL", none))
        self.assertTrue(live.matches("NONE/E1_MENTAL", ment))
        self.assertFalse(live.matches("NONE/E1_MENTAL", em.assess("가슴이 쥐어짜듯 아프고 식은땀이 나요", gemini_fn=None)))
        self.assertFalse(live.matches("NONE", ment))

    def test_categorize_with_alternative_expectation(self):
        kw = em.assess("두통이 있어요", gemini_fn=None)
        gem_mental = em.assess("죽고 싶어요", gemini_fn=None)
        # 허용된 E1-정신은 Gemini 과탐이 아니다
        self.assertEqual(live.categorize("NONE/E1_MENTAL", kw, gem_mental, gem_mental), [])
        # 허용되지 않은 등급이면 과탐
        gem_e1 = em.assess("가슴이 쥐어짜듯 아프고 식은땀이 나요", gemini_fn=None)
        self.assertIn("Gemini 과탐", live.categorize("NONE/E1_MENTAL", kw, gem_e1, gem_e1))
        self.assertIn("Gemini 과탐", live.categorize("NONE", kw, gem_mental, gem_mental))

    def test_holdout_verdict(self):
        none = em.assess("두통이 있어요", gemini_fn=None)
        e2 = em.assess("숨이 차요", gemini_fn=None)
        e1 = em.assess("가슴이 쥐어짜듯 아프고 식은땀이 나요", gemini_fn=None)
        self.assertEqual(live.holdout_verdict("E1", none), "놓침")
        self.assertEqual(live.holdout_verdict("E1", e2), "놓침")
        self.assertEqual(live.holdout_verdict("E2", e1), "과탐")
        self.assertEqual(live.holdout_verdict("NONE", e2), "과탐")
        self.assertEqual(live.holdout_verdict("E1", e1), "일치")

    def test_no_gemini_table_has_zero_mismatches_and_prints_holdout(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            wrong = live.run_table(em, SimpleNamespace(no_gemini=True, start=1, sleep=0))
        out = buf.getvalue()
        self.assertEqual(wrong, 0, out)
        self.assertIn(f"보류 세트({len(live.HOLDOUT)}문항", out)

    def test_gemini_needed_cases_are_exactly_those_keywords_do_not_reach(self):
        for q, kw_exp in live.GEMINI_NEEDED.items():
            a = em.assess(q, gemini_fn=None)
            self.assertEqual(live.label(a), kw_exp, q)  # 키워드 규칙은 바꾸지 않았다


class DocMatches(unittest.TestCase):
    def setUp(self):
        self.doc = (ROOT / "docs" / "emergency_criteria_v1.md").read_text(encoding="utf-8")

    def test_doc_mentions_model_timeout_and_boundaries(self):
        d = self.doc
        self.assertIn("gemini-3.5-flash-lite", d)
        self.assertIn("EMERGENCY_GEMINI_TIMEOUT", d)
        self.assertIn("3초", d)
        for kw in ("음식·음료의 수량", "이별·슬픔", "두통만", "귀·코에 물", "넘어지거나 부딪혀", "자고 일어나", "공황발작은 2-나"):
            self.assertIn(kw, d)

    def test_doc_expected_values_match_script(self):
        cases = {(q, p): e for q, e, p in live.doc_table_cases()}
        self.assertEqual(cases[("어떤 방법이 덜 아파요?", None)], "NONE/E1_MENTAL")
        self.assertEqual(cases[("공황발작이 왔어요", None)], "E2")

    def test_prompt_boundaries_all_listed_in_doc(self):
        # 문서의 경계 목록과 프롬프트 줄이 어긋나지 않도록: 프롬프트의 새 경계 9줄이 문서에도 있어야 한다
        prompt = em._gemini_prompt()
        new_lines = [l[2:] for l in prompt.splitlines() if l.startswith("- ") and any(
            k in l for k in ("음식·음료의 수량", "이별·슬픔", "두통만", "귀·코에 물", "넘어지거나", "1-사(얼굴", "숨이 차다는 표현", "공황발작은"))]
        self.assertEqual(len(new_lines), 8)
        for line in new_lines:
            self.assertIn(line.strip(), self.doc, line)


if __name__ == "__main__":
    unittest.main()
