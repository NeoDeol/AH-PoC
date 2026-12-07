"""scripts/eval_faithfulness.py: 분할, 판정 요청 인자, 오류 처리, 집계, 검수 파일, 일치도. Gemini·Claude를 호출하지 않는다."""

import csv
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import eval_faithfulness as ef  # noqa: E402

SOURCES = [
    {"num": 1, "src": "medlineplus", "text": "Fever above 38 degrees with cough may indicate influenza."},
    {"num": 2, "src": "nedrug", "text": "해열제는 4시간 간격으로 복용한다."},
]


def answers():
    return [
        {"qid": "q1", "question": "열이 나고 기침이 나요", "mode": "rag",
         "answer": "독감일 수 있습니다 [1]. 자세한 내용은 [2] 참고하세요. 병원에 가 보세요.",
         "insufficient": False, "reason": None, "top_score": 0.7, "sources": SOURCES},
        {"qid": "q1", "question": "열이 나고 기침이 나요", "mode": "llm", "answer": "감기일 수 있습니다. 하루 3회 약을 드세요.",
         "insufficient": False, "reason": None, "top_score": None, "sources": []},
        {"qid": "q2", "question": "진료비 얼마예요", "mode": "rag", "answer": "x", "insufficient": True,
         "reason": "not_answerable", "top_score": None, "sources": []},
        {"qid": "q2", "question": "진료비 얼마예요", "mode": "llm", "answer": "병원마다 다릅니다. 문의하세요.",
         "insufficient": False, "reason": None, "top_score": None, "sources": []},
    ]


def judge_json(labels):
    return json.dumps({"sentences": [
        {"i": i, "label": lab, "support_ids": [1] if lab == "supported" else [], "unsupported_terms": [], "note": "n"}
        for i, lab in enumerate(labels, 1)]})


class FakeErr(Exception):
    def __init__(self, msg=""):
        super().__init__(msg)
        self.message = msg


def fake_anthropic(create):
    """anthropic 모듈 대역. 오류 클래스 계층은 SDK와 같게 (APIError가 부모)."""
    api = type("APIError", (FakeErr,), {})
    return types.SimpleNamespace(
        Anthropic=lambda **kw: types.SimpleNamespace(messages=types.SimpleNamespace(create=create)),
        APIError=api,
        BadRequestError=type("BadRequestError", (api,), {}),
        AuthenticationError=type("AuthenticationError", (api,), {}),
        PermissionDeniedError=type("PermissionDeniedError", (api,), {}),
        NotFoundError=type("NotFoundError", (api,), {}),
        RateLimitError=type("RateLimitError", (api,), {}),
    )


def reply(text, stop="end_turn"):
    return types.SimpleNamespace(
        content=[types.SimpleNamespace(type="thinking", thinking="..."), types.SimpleNamespace(type="text", text=text)],
        usage=types.SimpleNamespace(input_tokens=10, output_tokens=5), stop_reason=stop, model="claude-sonnet-5-5")


def judge_args(d, **kw):
    base = dict(out_dir=d, model=None, effort="high", dry_run=False, max_cost=5.0,
                price_in=2.0, price_out=10.0, overwrite_review=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


def write_answers(d, rows=None):
    with open(os.path.join(d, ef.ANSWERS), "w", encoding="utf-8") as f:
        for r in rows or answers():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def n_sentences(kw):
    return kw["messages"][0]["content"].split("[ANSWER SENTENCES]\n")[1].count("\n") + 1


ENV = {"ANTHROPIC_API_KEY": "k", "CLAUDE_JUDGE_MODEL": ""}


class Split(unittest.TestCase):
    def test_citation_stays_with_sentence(self):
        s = ef.split_sentences("독감일 수 있습니다. [1] 쉬세요.\n- **열이 38도** 이상이면 [1, 2] 병원에 가세요.")
        self.assertEqual(s, ["독감일 수 있습니다. [1]", "쉬세요.", "열이 38도 이상이면 [1, 2] 병원에 가세요."])

    def test_inline_citation_before_period(self):
        self.assertEqual(ef.split_sentences("A입니다 [1]. B입니다 [2]."), ["A입니다 [1].", "B입니다 [2]."])

    def test_drops_headers_and_empty(self):
        self.assertEqual(ef.split_sentences("## 요약\n\n1. 첫째입니다."), ["첫째입니다."])

    def test_strip_and_cited_and_numbers(self):
        self.assertEqual(ef.strip_citations("A입니다 [1, 2]. 그리고 [3]"), "A입니다. 그리고")
        self.assertEqual(ef.cited_ids("x [2, 3] y [1]"), [1, 2, 3])
        self.assertEqual(ef.numbers_missing("38도, 3회, 5일 [1]", "above 38 degrees, 35 days"), ["3", "5"])


class Parse(unittest.TestCase):
    def test_ok_with_wrapping_text(self):
        items = ef.parse_judgment("결과:\n" + judge_json(["supported", "no_claim"]), 2)
        self.assertEqual([x["label"] for x in items], ["supported", "no_claim"])

    def test_missing_sentence_or_bad_label_raises(self):
        with self.assertRaises(ValueError):
            ef.parse_judgment(judge_json(["supported"]), 2)
        with self.assertRaises(ValueError):
            ef.parse_judgment(judge_json(["maybe"]), 1)


class Questions(unittest.TestCase):
    def test_default_stability_set(self):
        q = ef.load_questions(n=30, seed=0)
        self.assertEqual(len(q), 30)
        self.assertEqual(len({x["qid"] for x in q}), 30)
        self.assertEqual(q, ef.load_questions(n=30, seed=0))
        self.assertTrue(all(x["qid"].startswith("stab") and x["question"] for x in q))


class Targets(unittest.TestCase):
    def test_abstained_rag_question_excluded_and_llm_uses_rag_sources(self):
        t = ef.judge_targets(answers())
        self.assertEqual([(r["qid"], r["mode"]) for r, _ in t], [("q1", "rag"), ("q1", "llm")])
        self.assertIs(t[1][1], SOURCES)


class Judge(unittest.TestCase):
    def test_request_args_and_no_citations_sent(self):
        calls = []

        def create(**kw):
            calls.append(kw)
            return reply(judge_json(["supported"] * n_sentences(kw)))

        with tempfile.TemporaryDirectory() as d:
            write_answers(d)
            with mock.patch.dict(os.environ, ENV), mock.patch("builtins.print"):
                ef.cmd_judge(judge_args(d), anthropic=fake_anthropic(create))
        self.assertEqual(len(calls), 2)
        for kw in calls:
            self.assertNotIn("temperature", kw)  # Sonnet 5.5: 기본값이 아닌 temperature는 400
            self.assertNotIn("top_p", kw)
            self.assertGreaterEqual(kw["max_tokens"], 16000)  # thinking 토큰이 포함됨
            self.assertEqual(kw["model"], "claude-sonnet-5-5")
            self.assertEqual(kw["output_config"], {"effort": "high"})
            sent = kw["messages"][0]["content"].split("[ANSWER SENTENCES]")[1]
            self.assertNotRegex(sent, r"\[\d")  # 심판에게 인용 번호를 보내지 않음

    def test_bad_request_stops_immediately(self):
        calls = []
        fa = None

        def create(**kw):
            calls.append(1)
            raise fa.BadRequestError("temperature not supported")

        fa = fake_anthropic(create)
        with tempfile.TemporaryDirectory() as d:
            write_answers(d)
            with mock.patch.dict(os.environ, ENV), mock.patch("builtins.print"), \
                    self.assertRaises(SystemExit) as cm:
                ef.cmd_judge(judge_args(d), anthropic=fa)
            self.assertEqual(cm.exception.code, 5)
            self.assertEqual(len(calls), 1)
            self.assertEqual(ef.read_jsonl(os.path.join(d, ef.judgments_file("claude-sonnet-5-5"))), [])

    def test_rate_limit_skips_one_and_retries_next_run(self):
        fa = None
        state = {"fail": True}

        def create(**kw):
            if state["fail"]:
                state["fail"] = False
                raise fa.RateLimitError("429")
            return reply(judge_json(["supported"] * n_sentences(kw)))

        fa = fake_anthropic(create)
        with tempfile.TemporaryDirectory() as d:
            write_answers(d)
            path = os.path.join(d, ef.judgments_file("claude-sonnet-5-5"))
            with mock.patch.dict(os.environ, ENV), mock.patch("builtins.print"):
                ef.cmd_judge(judge_args(d), anthropic=fa)
                self.assertEqual(len(ef.read_jsonl(path)), 1)
                ef.cmd_judge(judge_args(d), anthropic=fa)
            self.assertEqual(len(ef.read_jsonl(path)), 2)

    def test_parse_retry_then_success(self):
        seq = ["not json", None]

        def create(**kw):
            t = seq.pop(0)
            if t is None:
                t = judge_json(["supported"] * n_sentences(kw))
            return reply(t)

        items, meta = ef.judge_one(types.SimpleNamespace(messages=types.SimpleNamespace(create=create)),
                                   fake_anthropic(create), "m", "high", "q", SOURCES, ["a입니다.", "b입니다."])
        self.assertEqual(len(items), 2)
        self.assertEqual(meta["in"], 20)

    def test_max_tokens_and_refusal(self):
        for stop in ("max_tokens", "refusal"):
            create = lambda **kw: reply("{", stop=stop)  # noqa: E731
            items, meta = ef.judge_one(types.SimpleNamespace(messages=types.SimpleNamespace(create=create)),
                                       fake_anthropic(create), "m", "high", "q", SOURCES, ["a입니다."])
            self.assertIsNone(items)
            self.assertEqual(meta["error"], stop)

    def test_refusal_recorded_and_reported(self):
        calls = []

        def create(**kw):
            calls.append(1)
            return reply("", stop="refusal")

        with tempfile.TemporaryDirectory() as d:
            write_answers(d)
            with mock.patch.dict(os.environ, ENV), mock.patch("builtins.print"):
                ef.cmd_judge(judge_args(d), anthropic=fake_anthropic(create))
                rows = ef.read_jsonl(os.path.join(d, ef.judgments_file("claude-sonnet-5-5")))
                self.assertEqual([r["error"] for r in rows], ["refusal", "refusal"])
                ef.cmd_report(judge_args(d))
                ef.cmd_judge(judge_args(d), anthropic=fake_anthropic(create))  # refusal은 재시도하지 않는다
            self.assertEqual(len(calls), 2)
            report = open(os.path.join(d, ef.report_file("claude-sonnet-5-5")), encoding="utf-8").read()
            self.assertIn("심판 거부(refusal) 2건", report)
            # refusal은 '미완료'가 아니다: 재실행해도 채워지지 않으므로 재실행 안내를 붙이지 않는다
            self.assertIn("판정 대상 2건 중 0건 완료, 심판 거부 2건(기록만 하고 재시도하지 않음)", report)
            self.assertNotIn("미완료", report)
            self.assertNotIn("다시 실행", report)

    def test_env_model_read_after_dotenv_and_separate_files(self):
        with tempfile.TemporaryDirectory() as d:
            write_answers(d)
            seen = []

            def create(**kw):
                seen.append(kw["model"])
                return reply(judge_json(["supported"] * n_sentences(kw)))

            with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k", "CLAUDE_JUDGE_MODEL": "claude-x"}), \
                    mock.patch("builtins.print"):
                ef.cmd_judge(judge_args(d), anthropic=fake_anthropic(create))
            self.assertEqual(set(seen), {"claude-x"})
            self.assertTrue(os.path.exists(os.path.join(d, ef.judgments_file("claude-x"))))

    def test_cost_cap_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            write_answers(d)
            with mock.patch.dict(os.environ, ENV), mock.patch("builtins.print"), self.assertRaises(SystemExit):
                ef.cmd_judge(judge_args(d, max_cost=0.0001), anthropic=fake_anthropic(lambda **kw: None))


class Gen(unittest.TestCase):
    def test_day_quota_stops(self):
        class Quota(Exception):
            pass

        calls = []

        def answer(q, mode="rag"):
            calls.append(mode)
            raise Quota("429 PerDay")

        gen = types.SimpleNamespace(MODEL="g", setup=lambda **kw: None, answer=answer,
                                    _err_label=lambda e: "429", _quota_kind=lambda e: "day")
        srch = types.SimpleNamespace(load=lambda *a, **k: None, search=None)
        args = types.SimpleNamespace(out_dir=None, questions=None, n=3, seed=0, data_dir="x", bm25_cache=None, sleep=0)
        with tempfile.TemporaryDirectory() as d:
            args.out_dir = d
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), mock.patch("builtins.print"), \
                    self.assertRaises(SystemExit) as cm:
                ef.cmd_gen(args, generate=gen, search=srch)
            self.assertEqual(cm.exception.code, 4)
            self.assertEqual(len(calls), 1)
            self.assertEqual(ef.read_jsonl(os.path.join(d, ef.ANSWERS))[0]["error"], "429")

    def test_saves_answers_and_resumes(self):
        n = {"calls": 0}

        def answer(q, mode="rag"):
            n["calls"] += 1
            return {"answer": "a입니다 [1].", "insufficient": False, "reason": None, "top_score": 0.7,
                    "sources": [dict(SOURCES[0], c_id="c", cited=True)] if mode == "rag" else []}

        gen = types.SimpleNamespace(MODEL="g", setup=lambda **kw: None, answer=answer,
                                    _err_label=str, _quota_kind=lambda e: None)
        srch = types.SimpleNamespace(load=lambda *a, **k: None, search=None)
        with tempfile.TemporaryDirectory() as d:
            args = types.SimpleNamespace(out_dir=d, questions=None, n=2, seed=0, data_dir="x", bm25_cache=None, sleep=0)
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), mock.patch("builtins.print"):
                ef.cmd_gen(args, generate=gen, search=srch)
                ef.cmd_gen(args, generate=gen, search=srch)
            rows = ef.read_jsonl(os.path.join(d, ef.ANSWERS))
        self.assertEqual(n["calls"], 4)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["sources"][0]["text"], SOURCES[0]["text"])


class GenReuse(unittest.TestCase):
    """서버 노트북처럼 search·generate가 이미 올라가 있을 때 다시 올리지 않는다 (6GB를 또 올리면 RAM 초과)."""

    def modules(self, loaded=True, kind="real"):
        def boom(*a, **k):
            raise AssertionError("이미 올라가 있으면 호출하면 안 된다")

        def answer(q, mode="rag"):
            return {"answer": "a입니다 [1].", "insufficient": False, "reason": None, "top_score": 0.7,
                    "sources": [dict(SOURCES[0], c_id="c")] if mode == "rag" else []}

        gen = types.SimpleNamespace(MODEL="g", setup=boom, answer=answer, _err_label=str, _quota_kind=lambda e: None,
                                    _client=object() if loaded else None, _search_kind=kind)
        srch = types.SimpleNamespace(load=boom, search=None, _index=object() if loaded else None)
        return gen, srch

    def args(self, d):
        return types.SimpleNamespace(out_dir=d, questions=None, n=2, seed=0, data_dir=None, bm25_cache=None,
                                     sleep=0, reuse_loaded=True)

    def test_reuse_skips_load_and_setup(self):
        gen, srch = self.modules()
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), mock.patch("builtins.print"):
                ef.cmd_gen(self.args(d), generate=gen, search=srch)
            self.assertEqual(len(ef.read_jsonl(os.path.join(d, ef.ANSWERS))), 4)

    def test_reuse_requires_loaded_real_search(self):
        for kw in ({"loaded": False}, {"kind": "fake"}):
            gen, srch = self.modules(**kw)
            with tempfile.TemporaryDirectory() as d:
                with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), mock.patch("builtins.print"), \
                        self.assertRaises(SystemExit):
                    ef.cmd_gen(self.args(d), generate=gen, search=srch)

    def test_without_reuse_needs_data_dir(self):
        gen, srch = self.modules()
        args = self.args(None)
        args.reuse_loaded = False
        with tempfile.TemporaryDirectory() as d:
            args.out_dir = d
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), mock.patch("builtins.print"), \
                    self.assertRaises(SystemExit):
                ef.cmd_gen(args, generate=gen, search=srch)


class ReportAndAgree(unittest.TestCase):
    def run_pipeline(self, d):
        write_answers(d)
        replies = {"독감일": ["supported", "no_claim", "no_claim"], "감기일": ["unsupported", "contradicted"]}

        def create(**kw):
            content = kw["messages"][0]["content"]
            return reply(judge_json(next(v for k, v in replies.items() if k in content)))

        with mock.patch.dict(os.environ, ENV), mock.patch("builtins.print"):
            ef.cmd_judge(judge_args(d), anthropic=fake_anthropic(create))
            ef.cmd_report(judge_args(d))

    def test_report_contents(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_pipeline(d)
            report = open(os.path.join(d, ef.report_file("claude-sonnet-5-5")), encoding="utf-8").read()
        self.assertIn("RAG 보류 1개", report)
        self.assertIn("LLM 단독은 1개 모두 답했음 (문장 2개)", report)
        self.assertIn("| 지지됨 | 0 (0%) | 1 (100%) |", report)
        self.assertIn("| 자료와 모순 | 1 (50%) | 0 (0%) |", report)
        # "[2] 참고하세요"는 no_claim이라 인용 정확도 분모에서 빠진다
        self.assertIn("인용 번호가 붙은 주장 문장 1개 중", report)
        self.assertIn("| 자료에 없는 숫자 (문자열 대조, 보조) | 1 | 0 |", report)  # "3회"
        self.assertIn("결정적이지 않다", report)
        self.assertNotIn("답변 생성 오류", report)  # 오류 행이 없으면 줄을 만들지 않는다

    def test_review_files_blind_and_agree(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_pipeline(d)
            review = ef.read_csv(os.path.join(d, ef.REVIEW))
            self.assertEqual(len(review), 5)  # 층화: no_claim 포함 모든 문장
            self.assertNotIn("judge_label", review[0])
            self.assertIn("[1] (출처: medlineplus)", review[0]["sources"])
            self.assertFalse(any("[1]" in r["sentence"] or "[2]" in r["sentence"] for r in review))
            key = {r["sid"]: r["judge_label"] for r in ef.read_csv(os.path.join(d, ef.JUDGE_KEY))}

            out = []
            with mock.patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(map(str, a)))), \
                    self.assertRaises(SystemExit):
                ef.cmd_agree(types.SimpleNamespace(out_dir=d))  # 아무것도 안 채움
            self.assertIn("human 채운 것 0개", out[0])

            for r in review:
                r["human"] = key[r["sid"]]
            with open(os.path.join(d, ef.REVIEW), "w", encoding="cp949", newline="") as f:  # 엑셀 기본 저장
                w = csv.DictWriter(f, fieldnames=list(review[0]))
                w.writeheader()
                w.writerows(review)
            out.clear()
            with mock.patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(map(str, a)))):
                ef.cmd_agree(types.SimpleNamespace(out_dir=d))
            self.assertIn("5값 일치 5/5 (100%)", out[1])

    def test_review_sample_stratified(self):
        rows = [{"mode": m, "label": lab, "sid": f"{m}{lab}{i}"}
                for m in ("llm", "rag") for lab in ("supported",) for i in range(40)]
        rows += [{"mode": "rag", "label": "contradicted", "sid": "c1"}, {"mode": "llm", "label": "no_claim", "sid": "n1"}]
        pick = ef.review_sample(rows, n=10)
        self.assertEqual(len(pick), 10)
        self.assertTrue({"c1", "n1"} <= {r["sid"] for r in pick})


class Kappa(unittest.TestCase):
    def test_values(self):
        self.assertEqual(ef.cohen_kappa(["a", "b"], ["a", "b"]), 1.0)
        self.assertAlmostEqual(ef.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]), 0.0)


class SecondReview(unittest.TestCase):
    """2차 리뷰: 미완료 표시·비교 집합, effort 분리, human 라벨 정규화, 구버전 SDK."""

    def two_questions(self):
        rows = answers()
        rows += [dict(r, qid="q3", question="머리가 아파요") for r in rows[:2]]
        return rows

    def test_partial_judgment_shown_and_excluded_from_comparison(self):
        fa = None

        def create(**kw):
            if "머리가" in kw["messages"][0]["content"] and "감기일" in kw["messages"][0]["content"]:
                raise fa.RateLimitError("429")  # q3의 llm만 실패
            return reply(judge_json(["supported"] * n_sentences(kw)))

        fa = fake_anthropic(create)
        with tempfile.TemporaryDirectory() as d:
            write_answers(d, self.two_questions())
            with mock.patch.dict(os.environ, ENV), mock.patch("builtins.print"):
                ef.cmd_judge(judge_args(d), anthropic=fa)
                ef.cmd_report(judge_args(d))
            report = open(os.path.join(d, ef.report_file("claude-sonnet-5-5")), encoding="utf-8").read()
        self.assertIn("판정 대상 4건 중 3건 완료 (미완료: q3/llm)", report)
        self.assertIn("한쪽 모드만 판정된 질문 1개는 비교에서 뺌: q3", report)
        self.assertIn("비교한 질문 1개", report)
        self.assertIn("| 전체 문장 | 2 | 3 |", report)  # q1만 (q3 rag 문장은 빠짐)
        self.assertIn("다시 실행", report)  # 미완료가 있으면 재실행 안내

    def test_effort_separates_files(self):
        def create(**kw):
            return reply(judge_json(["supported"] * n_sentences(kw)))

        with tempfile.TemporaryDirectory() as d:
            write_answers(d)
            with mock.patch.dict(os.environ, ENV), mock.patch("builtins.print"):
                ef.cmd_judge(judge_args(d, effort="high"), anthropic=fake_anthropic(create))
                ef.cmd_judge(judge_args(d, effort="medium"), anthropic=fake_anthropic(create))
                for e in ("high", "medium"):
                    rows = ef.read_jsonl(os.path.join(d, ef.judgments_file("claude-sonnet-5-5", e)))
                    self.assertEqual(len(rows), 2)
                    self.assertEqual({r["effort"] for r in rows}, {e})
                # 판정 없는 effort. cmd_report의 _env()가 진짜 .env를 프로세스 환경에 남기지 않도록 patch.dict 안에서 호출
                with self.assertRaises(SystemExit):
                    ef.cmd_report(judge_args(d, effort="low"))

    def test_human_label_normalization(self):
        for v, want in [(" Supported ", "supported"), ("지지됨", "supported"), ("일부지지", "partial"),
                        ("일부 지지", "partial"), ("자료와 모순", "contradicted"), ("NO_CLAIM", "no_claim"),
                        ("맞음", None), ("", None)]:
            self.assertEqual(ef.norm_label(v), want, v)

    def test_agree_accepts_korean_labels(self):
        with tempfile.TemporaryDirectory() as d:
            ReportAndAgree().run_pipeline(d)
            review = ef.read_csv(os.path.join(d, ef.REVIEW))
            key = {r["sid"]: r["judge_label"] for r in ef.read_csv(os.path.join(d, ef.JUDGE_KEY))}
            for r in review:
                r["human"] = ef.LABEL_KO[key[r["sid"]]]
            with open(os.path.join(d, ef.REVIEW), "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(review[0]))
                w.writeheader()
                w.writerows(review)
            out = []
            with mock.patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(map(str, a)))):
                ef.cmd_agree(types.SimpleNamespace(out_dir=d))
        self.assertIn("5값 일치 5/5", out[1])
        self.assertTrue(any("추정치가 아니다" in x for x in out))

    def test_old_sdk_type_error_stops_with_hint(self):
        def create(**kw):
            raise TypeError("create() got an unexpected keyword argument 'output_config'")

        with tempfile.TemporaryDirectory() as d:
            write_answers(d)
            out = []
            with mock.patch.dict(os.environ, ENV), \
                    mock.patch("builtins.print", side_effect=lambda *a, **k: out.append(" ".join(map(str, a)))), \
                    self.assertRaises(SystemExit) as cm:
                ef.cmd_judge(judge_args(d), anthropic=fake_anthropic(create))
        self.assertEqual(cm.exception.code, 5)
        self.assertTrue(any("pip install -U anthropic" in x for x in out))


class ThirdReview(unittest.TestCase):
    """3차 리뷰: 답변 생성 오류 표시. (refusal은 미완료가 아님 → Judge.test_refusal_recorded_and_reported,
    cmd_report의 _env()가 진짜 .env를 환경에 남기지 않게 → 모든 cmd_* 호출을 patch.dict(os.environ) 안에서 한다)"""

    def test_gen_gaps(self):
        err = {"model": "g", "error": "ClientError 429"}
        rows = [dict(err, qid="q1", mode="llm", question="a")] + answers() \
            + [dict(err, qid="q4", mode="rag", question="b"), dict(err, qid="q4", mode="llm", question="b")]
        # q1/llm은 오류 행 뒤에 성공 행이 있으므로 빠진다
        self.assertEqual(ef.gen_gaps(rows), [("q4", "llm"), ("q4", "rag")])
        self.assertEqual(ef.gen_gaps(answers()), [])

    def test_workspace_header_only_when_set(self):
        def create(**kw):
            return reply(judge_json(["supported"] * n_sentences(kw)))

        for env, want in [({}, None), ({"ANTHROPIC_WORKSPACE_ID": "wrkspc_x"}, {"anthropic-workspace-id": "wrkspc_x"})]:
            fa = fake_anthropic(create)
            seen = []
            make = fa.Anthropic
            fa.Anthropic = lambda **kw: (seen.append(kw), make(**kw))[1]
            with tempfile.TemporaryDirectory() as d:
                write_answers(d)
                # _env()를 막는다: 진짜 .env에 ANTHROPIC_WORKSPACE_ID가 있으면 "없을 때" 경우가 깨진다
                with mock.patch.dict(os.environ, dict(ENV, **env)), mock.patch.object(ef, "_env"), \
                        mock.patch("builtins.print"):
                    os.environ.pop("ANTHROPIC_WORKSPACE_ID", None) if not env else None
                    ef.cmd_judge(judge_args(d), anthropic=fa)
            self.assertEqual(seen[0].get("default_headers"), want)

    def test_generation_gaps_shown_in_report(self):
        def create(**kw):
            return reply(judge_json(["supported"] * n_sentences(kw)))

        err = {"model": "g", "error": "ClientError 429", "question": "배가 아파요"}
        rows = [dict(err, qid="q1", mode="llm")] + answers() + [dict(err, qid="q4", mode="rag"), dict(err, qid="q4", mode="llm")]
        with tempfile.TemporaryDirectory() as d:
            write_answers(d, rows)
            with mock.patch.dict(os.environ, ENV), mock.patch("builtins.print"):
                ef.cmd_judge(judge_args(d), anthropic=fake_anthropic(create))
                ef.cmd_report(judge_args(d))
            report = open(os.path.join(d, ef.report_file("claude-sonnet-5-5")), encoding="utf-8").read()
        self.assertIn("답변 생성 오류로 아직 없는 (질문, 모드) 2건: q4/llm, q4/rag", report)
        self.assertNotIn("q1/llm", report)  # 오류 뒤에 성공한 건은 빠진다
        self.assertIn("판정 대상 2건 중 2건 완료", report)  # 오류 행은 판정 대상에 들어가지 않는다


if __name__ == "__main__":
    unittest.main()
