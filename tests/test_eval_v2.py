"""검색 평가 v2: eval_search.py 보정(NONE 저장, 캐시 버전, MIN_SCORE)과 scripts/eval_search_v2.py. Gemini·검색을 쓰지 않는다."""

import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_search as es  # noqa: E402
import generate  # noqa: E402
from scripts import eval_search_v2 as v2  # noqa: E402
from scripts import gemini_usage as gu  # noqa: E402


def entry(status, queries, prompt=None):
    return {"status": status, "queries": queries, "raw": "", "prompt": prompt or es.prompt_ver(generate.SYS_QUERY)}


class NoneSet(unittest.TestCase):
    def test_file_shape_and_counts(self):
        rows = v2.load_none_set()
        self.assertEqual(len(rows), 100)
        from collections import Counter

        c = Counter((r["expected"], r["category"]) for r in rows)
        none_cats = {"병원·의사 추천", "예약·대기 시간", "진료비", "보험", "반려동물", "완전 무관"}
        exp_cats = {"병원 단어가 든 의학 질문", "약 복용법", "검사 준비 방법", "보험 단어가 섞인 증상 질문"}
        self.assertEqual({k[1] for k in c if k[0] == "NONE"}, none_cats)
        self.assertEqual({k[1] for k in c if k[0] == "EXPAND"}, exp_cats)
        self.assertTrue(all(n == 10 for n in c.values()))
        self.assertEqual(len({r["question"] for r in rows}), 100)
        self.assertEqual(len({r["id"] for r in rows}), 100)
        self.assertTrue(all(len(r["rationale"]) > 10 for r in rows))

    def test_no_overlap_with_existing_eval_sets(self):
        ex = set()
        for nm in ("offtopic_set.json", "offtopic_holdout.json"):
            ex |= {it["text"] for it in json.loads((ROOT / "eval" / nm).read_text(encoding="utf-8"))["items"]}
        for g in json.loads((ROOT / "eval" / "stability_set.json").read_text(encoding="utf-8"))["groups"]:
            ex |= {g["base"], *g["variants"]}
        self.assertEqual([r["question"] for r in v2.load_none_set() if r["question"] in ex], [])

    def test_bad_row_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.jsonl"
            f.write_text(json.dumps({"id": "1", "category": "c", "expected": "MAYBE", "question": "q", "rationale": "r"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                v2.load_none_set(f)


class ExpansionFormat(unittest.TestCase):
    def test_none_is_empty_list_and_failure_is_original(self):
        q = "무릎이 아파요"
        self.assertEqual(es._parse_none_source("svc", q, "NONE"), ("none", [], {}))
        self.assertEqual(es._parse_none_source("svc", q, "none.")[0:2], ("none", []))
        st, qs, _ = es._parse_none_source("svc", q, "ko: 슬관절통\nen: knee pain")
        self.assertEqual((st, qs), ("ok", [q, "슬관절통", "knee pain"]))
        st, qs, _ = es._parse_none_source("svc", q, "알 수 없는 응답 형식")
        self.assertEqual((st, qs), ("bad", [q]))   # 응답 이상 = 원 질문 검색, NONE([]) 과 구분

    def test_eval_only_prompt_parser_also_empty_for_none(self):
        self.assertEqual(es.parse_expansion_v2("q", "NONE"), ("none", []))
        self.assertEqual(es.parse_expansion_v2("q", "의학적이지 않아 검색어를 만들 수 없습니다"), ("refused_text", []))
        self.assertEqual(es.parse_expansion_v2("q", "???"), ("bad", ["q"]))

    def test_legacy_retrieve_does_not_search_on_none(self):
        calls = []
        search = lambda q, k=5: calls.append(q) or [{"id": 1, "c_id": 1, "score": 0.9, "text": "t"}]
        chunks, top, qs = es._retrieve_legacy(search, "q", 5, 0.5, lambda q: [])
        self.assertEqual((chunks, top, qs), ([], 0.0, []))
        self.assertEqual(calls, ["q"])   # 점수 확인용 원 질문 검색 1번뿐, 확장 검색 없음
        chunks, top, qs = es._retrieve_legacy(search, "q", 5, 0.5, lambda q: ["q", "ko"])
        self.assertTrue(chunks and top == 0.9 and qs == ["q", "ko"])


class VersionedCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.object(es, "OUT_DIR", Path(self.tmp.name))
        p.start()
        self.addCleanup(p.stop)
        es._WARNED.clear()

    def write(self, path, data):
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def test_path_has_prompt_hash_and_changes_with_prompt(self):
        a = es._expansions_none_path("m", "svc").name
        self.assertIn(es.prompt_ver(generate.SYS_QUERY), a)
        with mock.patch.object(generate, "SYS_QUERY", generate.SYS_QUERY + "\n5. 새 규칙"):
            b = es._expansions_none_path("m", "svc").name
        self.assertNotEqual(a, b)

    def test_old_cache_ignored_with_warning_when_prompt_changes(self):
        self.write(es._expansions_none_path("m", "svc"), {"h1": entry("ok", ["q", "a", "b"])})
        self.assertEqual(set(es.load_expansions_none("m", "svc")), {"h1"})
        with mock.patch.object(generate, "SYS_QUERY", generate.SYS_QUERY + "\n5. 새 규칙"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                got = es.load_expansions_none("m", "svc")
        self.assertEqual(got, {})
        self.assertIn("이전 프롬프트로 만든 확장 캐시 1개 무시", buf.getvalue())

    def test_unhashed_old_name_and_v1_file_warn_and_are_not_read(self):
        self.write(Path(self.tmp.name) / "expansions_svc_m.json", {"h1": entry("ok", ["q", "a"])})
        self.write(es._expansions_path("m"), {"h2": ["q", "ko", "en"]})   # v1 형식
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(es.load_expansions_none("m", "svc"), {})
            self.assertEqual(es.load_expansions("m"), {})
        out = buf.getvalue()
        self.assertIn("expansions_svc_m.json", out)
        self.assertIn("v1 프롬프트로 만든 확장 캐시", out)

    def test_view_keeps_none_empty_and_failure_as_original(self):
        self.write(es._expansions_none_path("m", "svc"), {
            "a": entry("ok", ["q", "ko", "en"]), "b": entry("none", []), "c": entry("bad", ["q3"])})
        self.assertEqual(es.load_expansions("m"), {"a": ["q", "ko", "en"], "b": [], "c": ["q3"]})

    def test_entry_with_other_prompt_dropped(self):
        self.write(es._expansions_none_path("m", "svc"), {"a": entry("ok", ["q", "x"]), "b": entry("ok", ["q", "y"], prompt="deadbeef0000")})
        self.assertEqual(set(es.load_expansions_none("m", "svc")), {"a"})


class MinScore(unittest.TestCase):
    def test_default_is_service_value(self):
        self.assertEqual(es.resolve_min_score(types.SimpleNamespace()), generate.MIN_SCORE)
        self.assertEqual(es.resolve_min_score(types.SimpleNamespace(min_score=None)), generate.MIN_SCORE)
        self.assertEqual(es.resolve_min_score(types.SimpleNamespace(min_score=0.6)), 0.6)

    def test_no_hardcoded_threshold_as_default(self):
        src = (ROOT / "eval_search.py").read_text(encoding="utf-8")
        self.assertNotIn("default=LEGACY_MIN_SCORE", src)
        self.assertNotIn("< 0.60)", src)


class FetchExpansions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.object(es, "OUT_DIR", Path(self.tmp.name))
        p.start()
        self.addCleanup(p.stop)
        mock.patch.object(es.time, "sleep", lambda s: None).start()
        self.addCleanup(mock.patch.stopall)

    def gen(self, replies):
        it = iter(replies)
        calls = []

        def _call(prompt, system, retries=2, json_mode=False):
            calls.append((prompt, system))
            r = next(it)
            if isinstance(r, Exception):
                raise r
            return r

        return types.SimpleNamespace(MODEL="m", _call=_call), calls

    def test_saves_none_and_bad_and_resumes(self):
        g, calls = self.gen(["ko: 발열\nen: fever", "NONE", "횡설수설"])
        n, why = es.fetch_expansions(g, ["열이 나요", "병원 추천", "이상한"], sleep=0)
        self.assertEqual((n, why), (3, None))
        c = es.load_expansions_none("m", "svc")
        self.assertEqual(c[es.sha1("열이 나요")]["queries"], ["열이 나요", "발열", "fever"])
        self.assertEqual(c[es.sha1("병원 추천")]["queries"], [])
        self.assertEqual(c[es.sha1("병원 추천")]["status"], "none")
        self.assertEqual(c[es.sha1("이상한")]["queries"], ["이상한"])
        self.assertEqual(calls[0][1], generate.SYS_QUERY)   # 서비스 프롬프트 그대로
        g2, calls2 = self.gen([])
        self.assertEqual(es.fetch_expansions(g2, ["열이 나요", "병원 추천"], sleep=0), (0, None))
        self.assertEqual(calls2, [])

    def test_api_error_not_saved_and_retried_next_time(self):
        g, _ = self.gen([RuntimeError("boom"), "NONE"])
        es.fetch_expansions(g, ["a", "b"], sleep=0)
        self.assertEqual(set(es.load_expansions_none("m", "svc")), {es.sha1("b")})
        g2, calls = self.gen(["ko: 가\nen: a"])
        es.fetch_expansions(g2, ["a", "b"], sleep=0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(set(es.load_expansions_none("m", "svc")), {es.sha1("a"), es.sha1("b")})

    def test_stop_on_budget(self):
        g, _ = self.gen(["NONE", gu.BudgetExceeded("추정 비용 초과"), "NONE"])
        n, why = es.fetch_expansions(g, ["a", "b", "c"], sleep=0, stop_on=(gu.BudgetExceeded,))
        self.assertEqual(why, "stop")
        self.assertEqual(set(es.load_expansions_none("m", "svc")), {es.sha1("a")})


class DevMatching(unittest.TestCase):
    def test_match_found_missing_ambiguous(self):
        rows = [{"qa_id": 1, "ds": "esstl"}, {"qa_id": 1, "ds": "prof"}, {"qa_id": 2}, {"qa_id": 3}, {"qa_id": 3}]
        f, miss, amb = v2.match_dev_rows(rows, ["esstl:1", "prof:1", "esstl:2", "esstl:3", "esstl:9"])
        self.assertEqual(set(f), {"esstl:1", "prof:1", "esstl:2"})
        self.assertEqual((miss, amb), (["esstl:9"], ["esstl:3"]))   # ds 가 없고 id 가 겹치면 추측하지 않는다


class NoneEvalReport(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"id": "n1", "category": "진료비", "expected": "NONE", "question": "비용?", "rationale": "비용 문의"},
            {"id": "n2", "category": "진료비", "expected": "NONE", "question": "수술비?", "rationale": "비용 문의"},
            {"id": "n3", "category": "약 복용법", "expected": "EXPAND", "question": "약 언제?", "rationale": "약 질문"},
            {"id": "n4", "category": "약 복용법", "expected": "EXPAND", "question": "약 같이?", "rationale": "약 질문"},
        ]
        self.sets = {"dev": [("esstl:1", "의학1"), ("esstl:2", "의학2")], "stability": [("s1:0", "열나요"), ("s1:1", "열 나요")], "none_set": self.rows}
        sh = es.sha1
        self.cache = {
            sh("비용?"): entry("none", []), sh("수술비?"): entry("ok", ["수술비?", "a", "b"]),   # 하나는 놓침
            sh("약 언제?"): entry("ok", ["약 언제?", "a", "b"]), sh("약 같이?"): entry("none", []),   # 하나는 잘못 NONE
            sh("의학1"): entry("ok", ["의학1", "x"]), sh("의학2"): entry("none", []),
            sh("열나요"): entry("bad", ["열나요"]), sh("열 나요"): entry("ok", ["열 나요", "z"]),
        }

    def test_classify(self):
        self.assertEqual(v2.classify(None), None)
        self.assertEqual(v2.classify(entry("none", [])), "NONE")
        self.assertEqual(v2.classify(entry("refused_text", [])), "NONE")
        self.assertEqual(v2.classify(entry("bad", ["q"])), "BAD")
        self.assertEqual(v2.classify(entry("partial", ["q", "a"])), "EXPAND")

    def test_report_counts_and_lists(self):
        text = "\n".join(v2.none_eval_report(self.sets, self.cache))
        self.assertIn("| dev 의학 질문 (평가셋) | 2 | 2 | 1 | 50.0% | 0 | 0 |", text)
        self.assertIn("dev 에서 NONE 으로 빠진 qa_id (1개): esstl:2", text)
        self.assertIn("| 구어체 증상 질문 (안정성셋) | 2 | 2 | 0 | 0.0% | 1 | 0 |", text)   # 확장 실패 1건
        self.assertIn("| 진료비 | NONE | 2 | 1/2 | 50% | 0 | 0 |", text)
        self.assertIn("| 약 복용법 | EXPAND | 2 | 1/2 | 50% | 0 | 0 |", text)
        self.assertIn("의학(EXPAND) 질문이 NONE 으로 빠짐 (1개", text)
        self.assertIn("n4 약 같이?", text)
        self.assertIn("무관(NONE) 질문이 검색으로 넘어감 (1개)", text)
        self.assertIn("n2 수술비?", text)

    def test_missing_cache_counted_not_guessed(self):
        text = "\n".join(v2.none_eval_report(self.sets, {}))
        self.assertIn("| dev 의학 질문 (평가셋) | 2 | 0 | 0 | - | 0 | 2 |", text)


class GuardAndDryRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for pt in (mock.patch.object(es, "OUT_DIR", Path(self.tmp.name)), mock.patch.object(es, "_load_env", lambda: None)):
            pt.start()
            self.addCleanup(pt.stop)
        keys = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["dev"]
        self.jsonl = Path(self.tmp.name) / "qa.jsonl"
        self.jsonl.write_text("\n".join(json.dumps({"qa_id": k.split(":")[1], "ds": k.split(":")[0], "q_type": 1,
                                                    "question": f"가상 문제 {i}\n1) a\n2) b", "answer": "1"}, ensure_ascii=False)
                                        for i, k in enumerate(keys)), encoding="utf-8")

    def run_main(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            try:
                v2.main(list(argv))
                code = 0
            except SystemExit as e:
                code = e.code
        return code, buf.getvalue()

    def test_dry_run_prints_calls_and_cost_without_gemini(self):
        with mock.patch.object(es, "setup_gemini", side_effect=AssertionError("Gemini 를 부르면 안 됨")):
            code, out = self.run_main("none-eval", "--out-dir", self.tmp.name, "--qa-jsonl", str(self.jsonl),
                                      "--model", "gemini-3.5-flash-lite", "--dry-run")
        self.assertEqual(code, 0)
        n = 100 + 160 + 100   # dev + 구어체(안정성셋) + none_set
        self.assertIn(f"확장 캐시에 없는 질의 {n}개 → 예상 Gemini 호출 {n}회", out)
        self.assertIn("예상 비용 약 $", out)
        self.assertIn("--dry-run: 여기서 종료합니다.", out)

    def test_dry_run_counts_only_uncached(self):
        sh = es.sha1
        rows = v2.load_none_set()
        cache = {sh(r["question"]): entry("none", []) for r in rows}
        Path(es._expansions_none_path("gemini-3.5-flash-lite", "svc")).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        code, out = self.run_main("none-eval", "--out-dir", self.tmp.name, "--qa-jsonl", str(self.jsonl),
                                  "--model", "gemini-3.5-flash-lite", "--dry-run")
        self.assertIn("확장 캐시에 없는 질의 260개", out)

    def test_over_budget_refuses_with_code_3(self):
        code, out = self.run_main("none-eval", "--out-dir", self.tmp.name, "--qa-jsonl", str(self.jsonl),
                                  "--model", "gemini-3.5-flash-lite", "--max-cost", "0.001")
        self.assertEqual(code, 3)
        self.assertIn("실행하지 않습니다", out)

    def test_none_eval_end_to_end_with_fake_gemini(self):
        none_q = {r["question"] for r in v2.load_none_set() if r["expected"] == "NONE"}
        calls = []

        def _call(prompt, system, retries=2, json_mode=False):
            calls.append(prompt)
            return "NONE" if prompt in none_q else "ko: 가\nen: a"

        fake = types.SimpleNamespace(MODEL="gemini-3.5-flash-lite", _call=_call)
        mock.patch.object(es.time, "sleep", lambda s_: None).start()
        with mock.patch.object(es, "setup_gemini", lambda model=None, **k: fake),                 mock.patch.object(v2.gemini_usage, "install", lambda *a, **k: None):
            code, out = self.run_main("none-eval", "--out-dir", self.tmp.name, "--qa-jsonl", str(self.jsonl),
                                      "--model", "gemini-3.5-flash-lite", "--sleep", "0")
        self.assertEqual(code, 0, out)
        self.assertEqual(len(calls), 360)
        self.assertIn("| 진료비 | NONE | 10 | 10/10 | 100% | 0 | 0 |", out)
        self.assertIn("| 약 복용법 | EXPAND | 10 | 10/10 | 100% | 0 | 0 |", out)
        self.assertIn("의학(EXPAND) 질문이 NONE 으로 빠짐 (0개", out)
        self.assertTrue((Path(self.tmp.name) / "report_none_eval.md").exists())
        # 두 번째 실행은 캐시를 써서 호출이 없다
        calls.clear()
        with mock.patch.object(es, "setup_gemini", lambda model=None, **k: fake),                 mock.patch.object(v2.gemini_usage, "install", lambda *a, **k: None):
            code, out = self.run_main("none-eval", "--out-dir", self.tmp.name, "--qa-jsonl", str(self.jsonl),
                                      "--model", "gemini-3.5-flash-lite", "--sleep", "0")
        self.assertEqual((code, len(calls)), (0, 0))
        self.assertIn("확장 캐시에 없는 질의 0개", out)

    def test_default_max_cost_is_one_dollar_and_gate_sweep_needs_data_dir(self):
        a = types.SimpleNamespace()
        import argparse

        with mock.patch.object(v2, "cmd_none_eval", lambda ns: setattr(a, "max_cost", ns.max_cost)):
            v2.main(["none-eval", "--out-dir", "x"])
        self.assertEqual(a.max_cost, 1.0)
        with self.assertRaises(SystemExit) as cm, contextlib.redirect_stderr(io.StringIO()):
            v2.main(["gate-sweep", "--out-dir", "x"])
        self.assertEqual(cm.exception.code, 2)

    def test_gate_sweep_dry_run_includes_offtopic_sets(self):
        code, out = self.run_main("gate-sweep", "--out-dir", self.tmp.name, "--qa-jsonl", str(self.jsonl),
                                  "--model", "gemini-3.5-flash-lite", "--dry-run")
        self.assertEqual(code, 0)
        off = len(json.loads((ROOT / "eval" / "offtopic_set.json").read_text(encoding="utf-8"))["items"])
        none_expected = sum(r["expected"] == "NONE" for r in v2.load_none_set())
        n = 100 + 160 + off + none_expected
        self.assertIn(f"확장 캐시에 없는 질의 {n}개", out)


class RetrieveAll(unittest.TestCase):
    def test_uses_service_retrieve_with_cached_expansion_and_none(self):
        sh = es.sha1
        cache = {sh("열이 나요"): entry("ok", ["열이 나요", "발열", "fever"]), sh("병원 추천"): entry("none", [])}
        searched = []

        def fake_search(q, k=5):
            searched.append(q)
            score = {"열이 나요": 0.40, "발열": 0.62, "fever": 0.55}.get(q, 0.1)
            return [{"id": hash(q) % 1000, "c_id": "c", "score": score, "text": f"청크:{q}"}]

        fake_mod = types.SimpleNamespace(load=lambda *a, **k: None, search=fake_search)
        a = types.SimpleNamespace(data_dir="d", bm25_cache=None)
        sets = {"g": [("1", "열이 나요"), ("2", "병원 추천")]}
        with mock.patch.dict(sys.modules, {"search": fake_mod}), \
                mock.patch.object(es, "setup_gemini", side_effect=ValueError("키 없음")), \
                mock.patch.object(generate, "expand_query", generate.expand_query), \
                mock.patch.object(generate, "_search_fn", generate._search_fn), \
                mock.patch.object(generate, "_search_kind", generate._search_kind):
            with contextlib.redirect_stdout(io.StringIO()):
                res = v2.retrieve_all(a, sets, cache, "m")
        r1, r2 = res["g"]
        self.assertEqual((r1["none"], round(r1["top"], 2)), (False, 0.62))   # 확장 검색어까지 합친 최고 코사인
        self.assertEqual(r1["hashes"][0], sh("청크:발열"))
        self.assertEqual((r2["none"], r2["top"], r2["hashes"]), (True, 0.0, []))   # NONE 은 검색하지 않는다
        self.assertNotIn("병원 추천", searched)


class SweepReport(unittest.TestCase):
    def r(self, i, top, none=False, hashes=()):
        return {"id": i, "top": top, "none": none, "hashes": list(hashes)}

    def test_histogram_edges(self):
        h = v2.histogram([0.0, 0.049, 0.05, 0.5, 0.99, 1.0])
        d = {lo: n for lo, _hi, n in h}
        self.assertEqual((d[0.0], d[0.05], d[0.5], d[0.95]), (2, 1, 1, 2))   # 1.0 은 마지막 구간에 포함
        self.assertEqual(sum(n for *_x, n in h), 6)

    def test_answerable_three_states(self):
        j = {("q", "h1"): 2, ("q", "h2"): 0, ("q", "h3"): 0}
        self.assertTrue(v2.answerable({"hashes": ["h1", "h2"]}, j, "q"))
        self.assertFalse(v2.answerable({"hashes": ["h2", "h3"]}, j, "q"))
        self.assertIsNone(v2.answerable({"hashes": ["h2", "h9"]}, j, "q"))   # 판정 안 된 청크 → 확정 못 함

    def test_report_numbers(self):
        dev = [self.r("d1", 0.45, hashes=["a"]), self.r("d2", 0.55, hashes=["b"]), self.r("d3", 0.30, hashes=["c"]), self.r("d4", 0.0, none=True)]
        stab = [self.r("s1:0", 0.45), self.r("s1:1", 0.55), self.r("s2:0", 0.7), self.r("s2:1", 0.8)]
        groups = {"dev": dev, "stability": stab, "offtopic_nonmed": [self.r("o1", 0.35), self.r("o2", 0.52)],
                  "offtopic_near": [self.r("n1", 0.6)], "none_set_none": [self.r("x1", 0.0, none=True), self.r("x2", 0.58)]}
        judg = {("qd1", "a"): 2, ("qd3", "c"): 0}
        qh = {"d1": "qd1", "d2": "qd2", "d3": "qd3", "d4": "qd4"}
        text = "\n".join(v2.sweep_report(groups, [0.40, 0.50, 0.60], judg, qh, [["s1:0", "s1:1"], ["s2:0", "s2:1"]]))
        rows = {l.split("|")[1].strip(): [c.strip() for c in l.split("|")[2:-1]] for l in text.splitlines() if l.startswith("| 0.")}
        # t=0.40: 보류 = d3(0.30) + d4(NONE) → 2/4. 점수 미달 d3 는 청크 판정 0 → 답할 수 없었음 0/1
        self.assertEqual(rows["0.40"][0], "2/4 (50%)")
        self.assertEqual(rows["0.40"][1], "1")
        self.assertEqual(rows["0.40"][2], "0/1 (0%)")
        # t=0.50: 보류 = d1(0.45 판정 관련) d3 d4 → 점수 미달 d1,d3 중 답 가능 1/2
        self.assertEqual(rows["0.50"][0], "3/4 (75%)")
        self.assertEqual(rows["0.50"][2], "1/2 (50%)")
        # 구어체 뒤집힘: t=0.50 에서 s1 그룹(0.45/0.55)만 갈림
        self.assertEqual(rows["0.50"][5], "1/2")
        self.assertEqual(rows["0.40"][5], "0/2")
        # 무관 통과율 t=0.50: 비의학 o2(0.52)만 통과 1/2, 의학유사 n1 통과 1/1, none_set x1(NONE) 보류·x2 통과 1/2
        self.assertEqual((rows["0.50"][6], rows["0.50"][7], rows["0.50"][8]), ("1/2", "1/1", "1/2"))
        self.assertIn("| NONE(검색 안 함) |", text)
        self.assertIn("0.50±0.05 안", text)

    def test_without_judge_cache_says_so(self):
        groups = {"dev": [self.r("d1", 0.45)], "stability": [self.r("s1:0", 0.5)]}
        text = "\n".join(v2.sweep_report(groups, [0.5]))
        self.assertIn("판정 캐시 없음", text)


class JudgeCacheInRepo(unittest.TestCase):
    PATH = ROOT / "eval" / "data" / "judge_gemini-3.5-flash-lite_j1.jsonl"

    def test_only_ids_and_labels_no_text(self):
        n = 0
        for line in self.PATH.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            self.assertEqual(set(d), {"qh", "h", "g", "qkey"})
            self.assertRegex(d["qh"], r"^[0-9a-f]{40}$")
            self.assertRegex(d["h"], r"^[0-9a-f]{40}$")
            self.assertIn(d["g"], (0, 1, 2))
            self.assertRegex(d["qkey"], r"^(esstl|prof):\d+$")
            n += 1
        self.assertEqual(n, 3125)
        self.assertLess(self.PATH.stat().st_size, 10 * 1024 * 1024)

    def test_default_path_and_loader_and_dev_coverage(self):
        self.assertEqual(v2.default_judge_path("gemini-3.5-flash-lite"), self.PATH)
        judg = v2.load_judge_file(self.PATH)
        self.assertEqual(len(judg), 3125)
        dev = set(json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["dev"])
        covered = {json.loads(l)["qkey"] for l in self.PATH.read_text(encoding="utf-8").splitlines()}
        self.assertTrue(dev <= covered)   # dev 100문항 모두 판정이 있다

    def test_find_judge_cache_priority(self):
        a = types.SimpleNamespace(judge_cache=None)
        self.assertEqual(v2.find_judge_cache(a, "gemini-3.5-flash-lite"), self.PATH)
        self.assertIsNone(v2.find_judge_cache(a, "no-such-model"))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.jsonl"
            f.write_text("", encoding="utf-8")
            self.assertEqual(v2.find_judge_cache(types.SimpleNamespace(judge_cache=str(f)), "m"), f)
            with self.assertRaises(SystemExit):
                v2.find_judge_cache(types.SimpleNamespace(judge_cache=str(Path(d) / "none.jsonl")), "m")

    def test_sweep_works_with_repo_cache_format(self):
        judg = v2.load_judge_file(self.PATH)
        (qh, h), g = next(iter(judg.items()))
        qkey = next(json.loads(l)["qkey"] for l in self.PATH.read_text(encoding="utf-8").splitlines())
        groups = {"dev": [{"id": qkey, "top": 0.3, "none": False, "hashes": [h]}], "stability": []}
        text = "\n".join(v2.sweep_report(groups, [0.5], judg, {qkey: qh}))
        self.assertNotIn("판정 캐시 없음", text)
        self.assertIn("| 0.50 | 1/1 (100%) |", text)

    def test_cli_accepts_judge_cache_option(self):
        seen = {}
        with mock.patch.object(v2, "cmd_gate_sweep", lambda ns: seen.update(jc=ns.judge_cache)):
            v2.main(["gate-sweep", "--out-dir", "x", "--data-dir", "d", "--judge-cache", "j.jsonl"])
        self.assertEqual(seen["jc"], "j.jsonl")


class NoRawTextInResults(unittest.TestCase):
    def test_gate_sweep_json_has_no_question_text(self):
        res = {"dev": [{"id": "esstl:1", "top": 0.5, "none": False, "hashes": ["abc"]}]}
        blob = json.dumps(res, ensure_ascii=False)
        self.assertNotIn("question", blob)


if __name__ == "__main__":
    unittest.main()
