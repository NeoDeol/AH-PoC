"""응급 판정 자체 점검 테스트 (Gemini 호출 없음):  python -m unittest tests.test_hardening -v

- 세션 기록·E1_MENTAL 표시 만료 정리, 스레드 안전성
- Gemini 응답이 깨졌을 때 키워드 결과로 대체
- 입력 경계(빈 문자열·이모지·매우 긴 입력)
- 로그·표준 출력·예외 메시지에 사용자 원문이 없음
- 문서(docs/emergency_criteria_v1.md)와 코드의 항목 ID·응답 문구 일치
- 실서버 스크립트(scripts/eval_emergency_live.py)의 한도 초과 처리·preflight·원인 분류
"""

import contextlib
import importlib.util
import io
import logging
import re
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate  # noqa: E402
from backend import app as app_mod  # noqa: E402
from backend import emergency as em  # noqa: E402
from tests.test_chat_emergency import BODY, ChatBase  # noqa: E402

DOC = (ROOT / "docs" / "emergency_criteria_v1.md").read_text(encoding="utf-8")

_spec = importlib.util.spec_from_file_location("eval_emergency_live", ROOT / "scripts" / "eval_emergency_live.py")
live = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(live)

KST_NOW = datetime(2026, 12, 2, 12, 0, tzinfo=em.KST)  # 수요일 낮 (2-마의 야간 조건 아님)


# ---------------------------------------------------------------------------
# 1. 만료 정리 / 스레드 안전성
# ---------------------------------------------------------------------------
class Expiry(unittest.TestCase):
    def setUp(self):
        app_mod._histories.clear()
        app_mod._mental_at.clear()
        self.addCleanup(app_mod._histories.clear)
        self.addCleanup(app_mod._mental_at.clear)

    def at(self, t):
        return mock.patch.object(app_mod.time, "monotonic", return_value=float(t))

    def test_expired_history_is_swept_even_if_key_never_returns(self):
        with self.at(0):
            app_mod._remember("sid:a", "원문A", "답A")
        with self.at(100):
            app_mod._remember("sid:b", "원문B")
        with self.at(app_mod.HISTORY_TTL + 1):
            app_mod._remember("sid:c", "원문C")  # a와 무관한 키의 요청이 a를 지운다
            self.assertNotIn("sid:a", app_mod._histories)
            self.assertIn("sid:b", app_mod._histories)  # 아직 30분이 안 지났다
        with self.at(app_mod.HISTORY_TTL + 101):
            self.assertEqual(app_mod._history_for("sid:zzz"), [])  # 조회만 해도 정리된다
            self.assertNotIn("sid:b", app_mod._histories)
            self.assertIn("sid:c", app_mod._histories)

    def test_history_not_returned_after_ttl(self):
        with self.at(0):
            app_mod._remember("sid:a", "원문")
        with self.at(app_mod.HISTORY_TTL - 1):
            self.assertEqual(len(app_mod._history_for("sid:a")), 1)
        with self.at(app_mod.HISTORY_TTL + 1):
            self.assertEqual(app_mod._history_for("sid:a"), [])
            self.assertNotIn("sid:a", app_mod._histories)

    def test_last_mental_at_swept_and_not_recent_after_ttl(self):
        with self.at(0):
            app_mod._mark_mental("sid:a")
            self.assertTrue(app_mod._mental_recent("sid:a"))
        with self.at(50):
            app_mod._mark_mental("sid:b")
        with self.at(app_mod.HISTORY_TTL + 1):
            app_mod._mark_mental("sid:c")  # a는 다시 조회되지 않아도 지워진다
            self.assertNotIn("sid:a", app_mod._mental_at)
            self.assertFalse(app_mod._mental_recent("sid:a"))
            self.assertTrue(app_mod._mental_recent("sid:b"))
        with self.at(app_mod.HISTORY_TTL + 51):
            self.assertFalse(app_mod._mental_recent("sid:b"))
            self.assertEqual(set(app_mod._mental_at), {"sid:c"})

    def test_size_caps_hold(self):
        with mock.patch.object(app_mod, "HISTORY_MAX_CLIENTS", 20):
            for i in range(100):
                app_mod._remember(f"sid:{i}", "x")
                app_mod._mark_mental(f"sid:{i}")
            self.assertLessEqual(len(app_mod._histories), 20)
            self.assertLessEqual(len(app_mod._mental_at), 20)

    def test_history_keeps_only_last_turns(self):
        for i in range(50):
            app_mod._remember("sid:a", f"q{i}", f"a{i}")
        self.assertEqual(len(app_mod._history_for("sid:a")), app_mod.HISTORY_KEEP)


class ThreadSafety(ChatBase):
    def test_store_helpers_under_contention(self):
        errors = []

        def work(n):
            try:
                for i in range(300):
                    k = f"sid:{(n * 7 + i) % 80}"
                    app_mod._remember(k, "x", "y")
                    app_mod._history_for(k)
                    app_mod._mark_mental(k)
                    app_mod._mental_recent(k)
            except Exception as e:  # noqa: BLE001
                errors.append(type(e).__name__)

        with mock.patch.object(app_mod, "HISTORY_MAX_CLIENTS", 30):
            ts = [threading.Thread(target=work, args=(n,)) for n in range(16)]
            [t.start() for t in ts]
            [t.join(30) for t in ts]
            self.assertEqual(errors, [])
            self.assertFalse(any(t.is_alive() for t in ts))
            self.assertLessEqual(len(app_mod._histories), 30)
            self.assertLessEqual(len(app_mod._mental_at), 30)

    def test_concurrent_chat_requests(self):
        self.set_normal_pipeline()
        msgs = ["숨을 쉴 수가 없어요", "죽고 싶어요", "감기 기운이 있어요", "양수가 터진 것 같아요"]

        def one(i):
            r = self.client.post("/api/chat", json={"message": msgs[i % 4], "session_id": f"conc-{i % 6}"})
            return r.status_code, r.json()["intent"], (r.json()["emergency"] or {}).get("level")

        with ThreadPoolExecutor(12) as ex:
            res = list(ex.map(one, range(48)))
        self.assertTrue(all(s == 200 for s, _, _ in res))
        for i, (_, intent, level) in enumerate(res):  # 세션이 섞여도 각 요청의 판정은 자기 입력을 따른다
            if i % 4 == 1:
                self.assertEqual((intent, level), ("emergency", "E1_MENTAL"))
            if i % 4 == 0:
                self.assertEqual(level, "E1")


# ---------------------------------------------------------------------------
# 2. Gemini 응답이 깨졌을 때
# ---------------------------------------------------------------------------
class BrokenGemini(unittest.TestCase):
    """generate._call(실제 Gemini 호출 지점)을 mock해서 gemini_classify의 파싱까지 거친다."""

    GARBAGE = {
        "JSON 아님": "죄송합니다. 분류할 수 없습니다.",
        "빈 응답": "",
        "공백": "   \n ",
        "빈 객체": "{}",
        "ids가 null": '{"ids": null}',
        "ids가 숫자": '{"ids": 5}',
        "ids 항목이 숫자·객체": '{"ids": [1, 2, {"a": 1}, null]}',
        "목록에 없는 ID": '{"ids": ["9-9-9", "해당 없음", "1-가", "E1"]}',
        "중괄호 없는 배열": '["1-나-2"]',
        "잘린 JSON": '{"ids": ["1-나-2"',
        "아주 긴 응답": "x" * 300_000,
        "아주 긴 ids": '{"ids": [' + ",".join(['"9-9-9"'] * 20000) + "]}",
    }

    def run_with(self, text, raw=None, exc=None):
        def fake_call(prompt, system, retries=3, json_mode=False):
            if exc:
                raise exc
            return raw

        with mock.patch.object(generate, "_client", object()), mock.patch.object(generate, "_call", fake_call):
            return em.assess(text, now=KST_NOW, timeout=5)

    def test_garbage_falls_back_to_keyword_result(self):
        for text in ("숨이 막혀요", "죽고 싶어요", "감기 기운이 있고 목이 칼칼해요", "양수가 터진 것 같아요"):
            kw = em.assess(text, gemini_fn=None, now=KST_NOW)
            for name, raw in self.GARBAGE.items():
                with self.subTest(text=text, case=name):
                    a = self.run_with(text, raw)
                    self.assertEqual((a.level, a.flags, a.items, a.mental_info), (kw.level, kw.flags, kw.items, kw.mental_info))
                    self.assertNotIn("gemini", a.paths)

    def test_client_exception_falls_back(self):
        kw = em.assess("숨이 막혀요", gemini_fn=None, now=KST_NOW)
        for exc in (RuntimeError("429 RESOURCE_EXHAUSTED PerDay"), ValueError("x"), TimeoutError("timed out"), KeyError("k")):
            with self.subTest(exc=type(exc).__name__):
                a = self.run_with("숨이 막혀요", exc=exc)
                self.assertEqual((a.level, a.items), (kw.level, kw.items))
                # TimeoutError는 concurrent.futures.TimeoutError와 같은 클래스라 "timeout"으로 기록된다. 어느 쪽이든 키워드 결과로 대체된다.
                self.assertTrue({"gemini_error", "timeout"} & set(a.paths))

    def test_valid_but_unlisted_ids_are_dropped_and_listed_kept(self):
        a = self.run_with("감기 기운이 있어요", '{"ids": ["9-9-9", "1-가-1"]}')
        self.assertEqual(a.items, ("1-가-1",))  # 목록에 있는 ID만 남는다
        self.assertEqual(a.level, "E1")

    def test_string_ids_accepted_as_single(self):
        self.assertEqual(self.run_with("감기 기운이 있어요", '{"ids": "1-가-1"}').items, ("1-가-1",))

    def test_timeout_returns_keyword_result_and_cancels_queued_call(self):
        """대기열에서 기다리던 Gemini 호출은 시간 초과 때 취소돼, 나중에 실행되며 한도를 쓰지 않는다."""
        release = threading.Event()
        blockers = [em._pool.submit(release.wait, 10) for _ in range(4)]  # 작업자 4개를 모두 점유
        calls = []
        try:
            a = em.assess("숨이 막혀요", gemini_fn=lambda t: calls.append(1) or [], now=KST_NOW, timeout=0.05)
            self.assertIn("timeout", a.paths)
            self.assertEqual(a.items, ("1-나-2",))
        finally:
            release.set()
            for b in blockers:
                b.result(5)
        time.sleep(0.2)
        self.assertEqual(calls, [])


# ---------------------------------------------------------------------------
# 3. 입력 경계
# ---------------------------------------------------------------------------
class InputEdges(ChatBase):
    LONG = [
        "가" * 5000,
        "숨이 막혀요 " * 800,
        "가슴 " * 2500,
        "머리 " * 2500 + "토",
        "피" * 5000,
        "죽" * 5000,
        "약 " * 2500,
        "아이 " * 1500 + "열 38도",
        "( " * 2500,
        "😀" * 5000,
    ]

    def test_assess_long_empty_emoji_no_exception_and_fast(self):
        for text in self.LONG + ["", " ", "\n\t", "😀", "😀😀😀", "🙂‍↕️", "​", "!!!???", None]:
            with self.subTest(text=(text or "")[:10]):
                t0 = time.perf_counter()
                a = em.assess(text, gemini_fn=None, now=KST_NOW)
                self.assertLess(time.perf_counter() - t0, 3.0)
                self.assertIn(a.level, ("NONE", "E1", "E1_MENTAL", "E2"))

    def test_empty_and_emoji_are_none(self):
        for text in ("", "   ", "😀", "😀😀😀", "👍🏻"):
            a = em.assess(text, gemini_fn=None, now=KST_NOW)
            self.assertEqual((a.level, a.items, a.mental_info), ("NONE", (), False))

    def test_long_with_emergency_phrase_still_detected(self):
        a = em.assess("가" * 1500 + " 숨을 쉴 수가 없어요", gemini_fn=None, now=KST_NOW)
        self.assertEqual(a.level, "E1")

    def test_chat_rejects_empty_and_too_long_with_422_not_500(self):
        for msg in ("", "   ", "\n", "가" * 2001, "가" * 5000):
            with self.subTest(n=len(msg)):
                r = self.client.post("/api/chat", json={"message": msg, "session_id": self.sid})
                self.assertEqual(r.status_code, 422)

    def test_chat_emoji_and_max_length_ok(self):
        self.set_normal_pipeline()
        for msg in ("😀", "😀" * 2000, "가" * 2000, "숨이 막혀요 " * 150):
            with self.subTest(n=len(msg)):
                t0 = time.perf_counter()
                r = self.client.post("/api/chat", json={"message": msg, "session_id": self.sid})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertLess(time.perf_counter() - t0, 5.0)

    def test_chat_long_previous_message_joined(self):
        """직전 메시지(최대 500자로 자른 것)와 이어 붙은 입력도 예외 없이 처리"""
        self.set_normal_pipeline()
        self.post("가" * 1900)
        self.assertEqual(self.post("😀")["answer"].count(em.NOTICE_E1), 0)

    def test_chat_explicit_long_history_ok(self):
        self.set_normal_pipeline()
        hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": "가" * 8000} for i in range(50)]
        r = self.client.post("/api/chat", json={"message": "감기 기운이 있어요", "history": hist})
        self.assertEqual(r.status_code, 200, r.text)


# ---------------------------------------------------------------------------
# 4. 로그·출력·예외 메시지에 원문이 없다
# ---------------------------------------------------------------------------
class NoRawTextAnywhere(ChatBase):
    SECRET = "ZQX비밀원문KJW"

    def run_scenarios(self):
        s = self.SECRET
        self.set_normal_pipeline()
        self.post(f"{s} 감기 기운이 있어요")
        self.post(f"{s} 숨을 쉴 수가 없어요")
        self.post(f"{s} 죽고 싶어요")
        self.post(f"{s} 어떤 방법이 덜 아파요")  # 직전 E1_MENTAL 이후
        self.post(f"{s} 양수가 터진 것 같아요")
        self.post(f"{s} 자살 예방법 알려줘")
        # 하위 호출이 입력을 담은 예외를 던지는 경우
        self.route.side_effect = RuntimeError(s)
        self.answer.side_effect = ValueError(s)
        self.dept.side_effect = KeyError(s)
        self.post(f"{s} 감기 기운이 있어요")
        self.post(f"{s} 숨이 막혀요")
        # Gemini 분류기가 입력을 담은 예외를 던지는 경우
        with mock.patch.object(em, "gemini_classify", side_effect=RuntimeError(s)):
            self.post(f"{s} 두통이 있어요")
        # 응급 단정 표현 제거 경로
        self.route.side_effect = self.answer.side_effect = self.dept.side_effect = None
        self.set_normal_pipeline(f"{s} 해열제를 드세요 [1]. 응급 상황은 아닙니다.")
        self.post(f"{s} 감기 기운이 있어요")

    def test_no_secret_in_any_log_level_or_stdout(self):
        out, err = io.StringIO(), io.StringIO()
        root = logging.getLogger()
        old_level = root.level
        root.setLevel(logging.DEBUG)
        try:
            with self.assertLogs(None, level="DEBUG") as logs, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                self.run_scenarios()
        finally:
            root.setLevel(old_level)
        text = "\n".join(logs.output)
        self.assertNotIn(self.SECRET, text)
        self.assertNotIn(self.SECRET, out.getvalue())
        self.assertNotIn(self.SECRET, err.getvalue())
        self.assertNotIn("Traceback", text)
        for rec_text in logs.output:
            for frag in ("숨을 쉴", "죽고 싶", "감기 기운", "양수가"):
                self.assertNotIn(frag, rec_text)

    def test_secret_not_stored_beyond_history_and_not_for_mental_turns(self):
        self.post(f"{self.SECRET} 죽고 싶어요")
        self.assertNotIn(self.SECRET, repr(app_mod._histories))  # E1_MENTAL 턴은 기록하지 않는다
        self.assertNotIn(self.SECRET, repr(app_mod._mental_at))

    def test_assess_never_logs(self):
        with self.assertLogs(None, level="DEBUG") as logs:
            logging.getLogger("probe").info("probe")  # assertLogs는 로그가 최소 1건 있어야 한다
            em.assess(f"{self.SECRET} 숨이 막혀요", gemini_fn=lambda t: (_ for _ in ()).throw(RuntimeError(t)), now=KST_NOW)
        self.assertNotIn(self.SECRET, "\n".join(logs.output))


# ---------------------------------------------------------------------------
# 5. 문서와 코드 일치
# ---------------------------------------------------------------------------
def _section(title_prefix, next_prefix):
    i = DOC.index(title_prefix)
    j = DOC.index(next_prefix, i + 1)
    return DOC[i:j]


def _doc_ids(section):
    rows = re.findall(r"^\|\s*(\d-[^\s|]+)\s*\|\s*([^|]*?)\s*\|", section, re.M)
    return rows


class DocMatchesCode(unittest.TestCase):
    def test_item_ids_match_exactly(self):
        sec3 = _section("## 3.", "## 4.")
        e1 = _doc_ids(_section("### E1:", "### E2:") if "### E1:" in sec3 else sec3)
        e2 = _doc_ids(sec3[sec3.index("### E2:") :])
        doc_ids = [i for i, _ in e1] + [i for i, _ in e2]
        self.assertEqual(len(doc_ids), len(set(doc_ids)), "문서에 중복 ID")
        self.assertEqual(set(doc_ids), set(em.ALL_IDS), f"문서에만: {set(doc_ids) - set(em.ALL_IDS)} / 코드에만: {set(em.ALL_IDS) - set(doc_ids)}")
        self.assertEqual(doc_ids, list(em.ALL_IDS), "ID 순서가 다름")
        self.assertTrue(all(i.startswith("1-") for i, _ in e1))
        self.assertTrue(all(i.startswith("2-") for i, _ in e2))
        self.assertEqual(set(em.KEYWORDS), set(em.ALL_IDS))

    def test_item_names_match_bylaw_text_column(self):
        sec3 = _section("## 3.", "## 4.")
        for i, name in _doc_ids(sec3):
            with self.subTest(id=i):
                # 문서의 "(→ E1-정신)" 같은 등급 표시 주석은 별표 원문이 아니므로 뗀다
                self.assertEqual(em.ITEMS[i], re.sub(r"\s*\(→[^)]*\)\s*$", "", name))

    def test_grades_follow_id_prefix(self):
        for i in em.ALL_IDS:
            self.assertEqual(em.grade_of(i), em.E1_MENTAL if i == "1-자" else em.E1 if i.startswith("1-") else em.E2)

    def _quotes(self):
        sec = _section("## 4.", "## 5.")
        out, cur, head = {}, [], None
        for line in sec.splitlines():
            m = re.match(r"^\*\*([^*]+)\*\*", line)
            if m and not line.startswith(">"):
                head = m.group(1)
                continue
            if line.startswith(">"):
                cur.append(re.sub(r"^>\s?", "", line))
            else:
                if cur and head:
                    out[head] = "\n".join(cur)
                cur = []
        if cur and head:
            out[head] = "\n".join(cur)
        return out

    def test_notice_texts_identical_to_doc(self):
        q = self._quotes()
        expected = {
            "E1": em.NOTICE_E1,
            "E2": em.NOTICE_E2,
            "E1-정신": em.NOTICE_E1_MENTAL,
            "MENTAL_INFO": em.NOTICE_MENTAL_INFO,
        }
        for head, code_text in expected.items():
            with self.subTest(head=head):
                self.assertIn(head, q, "문서 4절에서 문구를 찾지 못함")
                self.assertEqual(q[head], code_text)  # 글자 단위 비교

    def test_notices_used_in_responses_come_from_constants(self):
        a = em.assess("숨이 막혀요", gemini_fn=None, now=KST_NOW)
        self.assertEqual(a.notices[0]["text"], self._quotes()["E1"])


# ---------------------------------------------------------------------------
# 6. 실서버 스크립트
# ---------------------------------------------------------------------------
DAY_MSG = (
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: generate_content_free_tier_requests, "
    "quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 500"
)
MIN_MSG = "429 RESOURCE_EXHAUSTED. quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier"


def args(**kw):
    base = dict(no_gemini=False, start=1, sleep=0.0, timeout=None, chat_timing=False, repeat=1, data_dir=None, preflight=False, model=None)
    base.update(kw)
    return SimpleNamespace(**base)


class LiveScript(unittest.TestCase):
    def run_table(self, **kw):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = live.run_table(em, args(**kw))
        return rc, out.getvalue()

    def test_quota_kind(self):
        self.assertEqual(live.quota_kind(Exception(DAY_MSG)), "day")
        self.assertEqual(live.quota_kind(Exception(MIN_MSG)), "minute")
        self.assertEqual(live.quota_kind(Exception("429 RESOURCE_EXHAUSTED")), "other")
        self.assertIsNone(live.quota_kind(ValueError("그냥 오류")))
        self.assertIsNone(live.quota_kind(Exception("503 UNAVAILABLE")))

    def test_per_day_stops_on_first_call(self):
        m = mock.Mock(side_effect=Exception(DAY_MSG))
        with mock.patch.object(em, "gemini_classify", m):
            rc, out = self.run_table()
        self.assertEqual(m.call_count, 1)
        self.assertEqual(rc, -1)
        self.assertIn("--start 1", out)
        self.assertIn("PerDay", out)
        self.assertNotIn("quotaId", out)  # 예외 메시지 원문은 출력하지 않는다

    def test_per_day_after_some_ok_resumes_from_failed_case(self):
        calls = []

        def fake(t):
            calls.append(t)
            if len(calls) == 4:
                raise Exception(DAY_MSG)
            return []

        with mock.patch.object(em, "gemini_classify", fake):
            rc, out = self.run_table()
        self.assertEqual(len(calls), 4)
        self.assertEqual(rc, -1)
        self.assertIn("--start 4", out)

    def test_per_minute_keeps_three_in_a_row_rule(self):
        m = mock.Mock(side_effect=Exception(MIN_MSG))
        with mock.patch.object(em, "gemini_classify", m):
            rc, out = self.run_table()
        self.assertEqual(m.call_count, 3)
        self.assertEqual(rc, -1)
        self.assertIn("--start 1", out)

    def test_other_429_keeps_three_in_a_row_rule(self):
        m = mock.Mock(side_effect=Exception("429 RESOURCE_EXHAUSTED"))
        with mock.patch.object(em, "gemini_classify", m):
            self.run_table()
        self.assertEqual(m.call_count, 3)

    def test_preflight_makes_exactly_one_call(self):
        ok = mock.Mock(return_value=[])
        with mock.patch.object(em, "gemini_classify", ok):
            self.assertTrue(live.preflight(em)[0])
        self.assertEqual(ok.call_count, 1)
        bad = mock.Mock(side_effect=Exception(DAY_MSG))
        with mock.patch.object(em, "gemini_classify", bad):
            okflag, why = live.preflight(em)
        self.assertEqual((okflag, why, bad.call_count), (False, "한도초과(일일)", 1))
        other = mock.Mock(side_effect=ValueError("secret"))
        with mock.patch.object(em, "gemini_classify", other):
            self.assertEqual(live.preflight(em), (False, "ValueError"))

    def _main(self, argv, preflight_result):
        run_table = mock.Mock(return_value=0)
        with mock.patch.object(sys, "argv", ["x"] + argv), mock.patch.dict("os.environ", {"GEMINI_API_KEY": "dummy"}), \
                mock.patch.object(generate, "setup"), mock.patch.object(live, "preflight", return_value=preflight_result), \
                mock.patch.object(live, "run_table", run_table), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                live.main()
        return cm.exception.code, run_table

    def test_preflight_failure_skips_main_run_and_exits_nonzero(self):
        code, run_table = self._main(["--preflight"], (False, "한도초과(일일)"))
        self.assertEqual(code, 2)
        run_table.assert_not_called()

    def test_preflight_success_runs_table(self):
        code, run_table = self._main(["--preflight"], (True, "0.5초"))
        self.assertEqual(code, 0)
        run_table.assert_called_once()

    def test_preflight_with_no_gemini_is_rejected(self):
        with mock.patch.object(sys, "argv", ["x", "--preflight", "--no-gemini"]), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                live.main()
        self.assertEqual(cm.exception.code, 2)

    def test_categorize(self):
        def A(*ids, mi=False):
            return em._combine(list(ids), (), mi)

        none = A()
        e1 = A("1-나-2")
        c = live.categorize
        # 키워드 미탐: 키워드 NONE, Gemini가 잡음 (최종은 맞음)
        self.assertEqual(c("E1", none, e1, e1), ["키워드 미탐"])
        # Gemini 과탐: 기대 NONE, 키워드 NONE, Gemini가 등급을 냄 → 최종도 불일치
        self.assertEqual(c("NONE", none, e1, e1), ["Gemini 과탐", "최종 불일치"])
        # Gemini 미탐: 키워드가 잡았고 Gemini는 해당 없음, 최종은 맞음
        self.assertEqual(c("E1", e1, none, e1), ["Gemini 미탐"])
        # 최종 불일치: 둘 다 놓침
        self.assertEqual(c("E1", none, none, none), ["최종 불일치"])
        # 일치하고 이상 없음
        self.assertEqual(c("E1", e1, e1, e1), [])
        # Gemini 판정이 없으면(시간 초과·오류) Gemini 원인으로 분류하지 않는다
        self.assertEqual(c("E1", none, None, none), ["최종 불일치"])
        self.assertEqual(c("NONE", none, None, none), [])

    def test_summary_prints_cause_sections(self):
        def fake(t):
            return ["1-가-1"] if "두통이 있어요" == t else []

        with mock.patch.object(em, "gemini_classify", fake):
            rc, out = self.run_table()
        for c in live.CAUSES:
            self.assertIn(c, out)
        self.assertIn("Gemini 과탐: 1건", out)  # "두통이 있어요"는 기대 NONE인데 Gemini가 1-가-1을 냄


if __name__ == "__main__":
    unittest.main()
