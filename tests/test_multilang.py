"""다국어 기능 단위 테스트 (Gemini·검색은 모두 mock, 데이터 폴더 불필요):  python -m pytest tests/test_multilang.py -q

- multilang.detect: 한자만 있는 짧은 일본어, 한영 혼합, 라틴만, 글자 없음
- multilang/messages.json: 4개 언어 모두 있음, ko 값은 코드의 기존 상수와 글자 하나까지 같음, 전화번호 보존
- generate: 한국어 프롬프트·흐름 불변, 다른 언어는 답변 언어 규칙·현지화된 보류 문구, 번역(확장) 실패 시 원 질문으로 계속,
  중국어·일본어 원 질문은 dense 전용, 확장 캐시
- app.chat: 한국어 응답 모양 불변, 다른 언어는 lang 필드·현지화 안내, 하위 함수에 lang 전달
"""

import json
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import multilang  # noqa: E402
import generate  # noqa: E402
from backend import app as app_mod  # noqa: E402
from backend import emergency as em  # noqa: E402


# ---------------------------------------------------------------------------
# 언어 설정·감지
# ---------------------------------------------------------------------------
class LanguageConfig(unittest.TestCase):
    def test_supported_languages(self):
        self.assertEqual(multilang.SUPPORTED, ("ko", "en", "zh", "ja"))
        self.assertEqual(multilang.DEFAULT, "ko")
        # 원천 문서는 한국어·영어뿐 → BM25도 두 언어만
        self.assertEqual(set(multilang.DOC_LANGS), {"ko", "en"})
        self.assertEqual(set(multilang.BM25_LANGS), {"ko", "en"})

    def test_normalize(self):
        for raw, want in [("ko-KR", "ko"), ("en-US", "en"), ("zh-CN", "zh"), ("zh-TW", "zh"), ("ja", "ja"),
                          ("JA-jp", "ja"), ("fr", None), ("", None), (None, None)]:
            with self.subTest(raw=raw):
                self.assertEqual(multilang.normalize(raw), want)

    def test_frontend_has_resource_for_every_language(self):
        # 언어 목록은 multilang/languages.json 한 곳 (프론트 i18n/index.js도 이 파일을 읽는다)
        i18n = ROOT / "frontend" / "src" / "i18n"
        for code in multilang.SUPPORTED:
            with self.subTest(code=code):
                self.assertTrue((i18n / f"{code}.json").exists())
        emergency_langs = set(__import__("backend.emergency_i18n", fromlist=["KEYWORDS"]).KEYWORDS)
        self.assertEqual(emergency_langs, set(multilang.SUPPORTED) - {multilang.DEFAULT})

    def test_char_sets_do_not_overlap(self):
        sets = {"ZH_ONLY": multilang.ZH_ONLY, "JA_ONLY": multilang.JA_ONLY,
                "TRAD_JA_SHARED": multilang.TRAD_JA_SHARED, "TRAD_ONLY": multilang.TRAD_ONLY}
        names = list(sets)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                with self.subTest(a=a, b=b):
                    self.assertFalse(sets[a] & sets[b], sets[a] & sets[b])


class Detect(unittest.TestCase):
    CASES = [
        # (문장, 화면 언어 hint, 기대 언어)
        ("머리가 아파요", None, "ko"),
        ("ㅋㅋ", None, "ko"),
        ("What is metformin?", None, "en"),
        ("Hi", None, "en"),
        ("我头疼得厉害", None, "zh"),
        ("血压高怎么办", None, "zh"),
        ("头痛", None, "zh"),
        ("药", None, "zh"),
        ("經常頭痛", None, "zh"),          # 번체 → zh
        ("頭が痛いです", None, "ja"),       # 가나 → ja
        ("発熱", None, "ja"),              # 한자 2글자, 일본 신자체
        ("発熱", "zh", "ja"),              # 화면 언어보다 글자 단서가 우선
        ("高血圧", None, "ja"),
        ("薬", None, "ja"),
        ("頭痛", None, "ja"),              # 번체·일본 공용 글자(頭) → 간체 사용자는 头痛으로 쓴다
        ("頭痛", "ja", "ja"),
        ("胃痛", "ja", "ja"),              # 단서 없는 한자 → 화면 언어
        ("胃痛", "zh", "zh"),
        ("胃痛", None, "zh"),              # 단서·화면 언어 모두 없으면 zh
        ("糖尿病", "ko", "zh"),            # 화면 언어가 한국어여도 한자만 쓴 문장은 zh/ja 중에서 고른다
        # 한영 혼합: 한국어 사용자의 영어 용어
        ("MRI 검사 비용이 궁금해요", None, "ko"),
        ("COVID-19 vaccine 부작용", None, "ko"),
        ("metformin 500mg twice a day 먹어도 되나요?", None, "ko"),
        ("What does 감기 mean in English?", None, "en"),
        ("is 감기 contagious", "en", "en"),
        # 글자 없음 → 화면 언어, 없으면 기본(ko)
        ("123", None, "ko"),
        ("123", "en", "en"),
        ("", "ja", "ja"),
    ]

    def test_cases(self):
        for text, hint, want in self.CASES:
            with self.subTest(text=text, hint=hint):
                self.assertEqual(multilang.detect(text, hint).lang, want, multilang.detect(text, hint))

    def test_unsupported_hint_is_ignored(self):
        self.assertEqual(multilang.detect("", "fr").lang, "ko")


# ---------------------------------------------------------------------------
# 고정 문구
# ---------------------------------------------------------------------------
class Messages(unittest.TestCase):
    KO_CONSTANTS = {
        "answer.not_answerable": generate.MSG_NOT_ANSWERABLE,
        "answer.no_evidence": generate.MSG_NO_EVIDENCE,
        "route.off_topic": generate.MSG_OFF_TOPIC,
        "route.smalltalk": generate.MSG_SMALLTALK,
        "app.not_loaded": app_mod.MSG_NOT_LOADED,
        "app.answer_failed": app_mod.MSG_ANSWER_FAILED,
        "app.answer_timeout": app_mod.MSG_ANSWER_TIMEOUT,
        "smalltalk.after_mental": app_mod.MSG_AFTER_MENTAL,
        "app.hospital_failed": "병원 정보를 가져오지 못했습니다. 잠시 후 다시 시도해 주세요.",
        "translate.none": app_mod.MSG_TRANSLATE_NONE,
        "translate.failed": app_mod.MSG_TRANSLATE_FAILED,
        "emergency.E1": em.NOTICE_E1,
        "emergency.E2": em.NOTICE_E2,
        "emergency.E1_MENTAL": em.NOTICE_E1_MENTAL,
        "emergency.MENTAL_INFO": em.NOTICE_MENTAL_INFO,
    }

    def test_every_key_has_every_language(self):
        for key, v in multilang.MESSAGES.items():
            if key.startswith("_"):
                continue
            with self.subTest(key=key):
                self.assertEqual(set(v), set(multilang.SUPPORTED))
                self.assertTrue(all(isinstance(x, str) and x.strip() for x in v.values()))

    def test_korean_values_equal_existing_constants(self):
        for key, ko in self.KO_CONSTANTS.items():
            with self.subTest(key=key):
                self.assertEqual(multilang.msg(key, "ko"), ko)
        for ko, key in app_mod._HOSPITAL_MESSAGES.items():
            with self.subTest(key=key):
                self.assertEqual(multilang.msg(key, "ko"), ko)

    def test_app_hospital_failed_text_matches(self):
        src = (ROOT / "backend" / "app.py").read_text(encoding="utf-8")
        self.assertIn(self.KO_CONSTANTS["app.hospital_failed"], src)

    def test_phone_numbers_preserved(self):
        for key, v in multilang.MESSAGES.items():
            if key.startswith("_"):
                continue
            nums = set(re.findall(r"\d[\d-]*\d", v["ko"]))
            for lang in multilang.SUPPORTED:
                with self.subTest(key=key, lang=lang):
                    self.assertEqual(set(re.findall(r"\d[\d-]*\d", v[lang])), nums)
                    self.assertNotIn("1339", v[lang])

    def test_unknown_language_falls_back_to_korean(self):
        self.assertEqual(multilang.msg("route.off_topic", "fr"), generate.MSG_OFF_TOPIC)
        self.assertEqual(multilang.msg("route.off_topic", None), generate.MSG_OFF_TOPIC)


# ---------------------------------------------------------------------------
# generate: 답변 언어·검색·확장(=질의 번역)
# ---------------------------------------------------------------------------
def _chunk(cid, score, lang="ko"):
    return {"id": cid, "c_id": cid, "score": score, "lang": lang, "text": "t", "ds": "x", "src": "s"}


class GenerateBase(unittest.TestCase):
    def setUp(self):
        self.calls = []  # (prompt, system)
        self.replies = []  # _call이 순서대로 돌려줄 값 (Exception이면 raise)
        self.search_calls = []  # (q, mode)

        def fake_call(prompt, system, retries=3, json_mode=False):
            self.calls.append((prompt, system))
            r = self.replies.pop(0) if self.replies else "답변 [1]"
            if isinstance(r, Exception):
                raise r
            return r

        def fake_search(q, k=5, mode="hybrid"):
            self.search_calls.append((q, mode))
            return [_chunk(f"{q}-{i}", 0.8 - i * 0.01) for i in range(k)]

        for p in [
            mock.patch.object(generate, "_client", object()),
            mock.patch.object(generate, "_call", fake_call),
            mock.patch.object(generate, "_search_fn", fake_search),
            mock.patch.object(generate, "EXPAND_QUERY", True),
            mock.patch.object(generate, "EXPAND_CACHE_TTL", 0),
            mock.patch.object(generate, "_expand_cache", {}),
        ]:
            p.start()
            self.addCleanup(p.stop)


class GenerateLanguage(GenerateBase):
    def test_korean_prompt_unchanged(self):
        # 한국어 질문: SYS_RAG + 증례 규칙(2026-12-12 최종 수정 1단계, 의도한 변경) + 검사 수치 규칙만. 언어 규칙은 붙지 않는다
        self.replies = ["ko: 두통 원인\nen: headache causes", "두통은 [1]"]
        out = generate.answer("머리가 아파요")
        self.assertFalse(out["insufficient"])
        rag_system = self.calls[-1][1]
        self.assertEqual(rag_system, generate.SYS_RAG + generate.SYS_CASE_RULE + generate.SYS_LAB_RULE)
        with mock.patch.object(generate, "CASE_AWARE", False):  # 끄면 예전 프롬프트 그대로
            self.replies = ["ko: 두통 원인\nen: headache causes", "두통은 [1]"]
            generate.answer("머리가 아파요")
            self.assertEqual(self.calls[-1][1], generate.SYS_RAG + generate.SYS_LAB_RULE)

    def test_other_language_adds_rule(self):
        for lang in ("en", "zh", "ja"):
            with self.subTest(lang=lang):
                self.calls.clear()
                self.replies = ["ko: 두통 원인\nen: headache causes", "answer [1]"]
                generate.answer("头痛的原因", lang=lang)
                system = self.calls[-1][1]
                self.assertTrue(system.startswith(generate.SYS_RAG))
                self.assertIn(multilang.prompt_name(lang), system)
                self.assertIn(generate.INSUFFICIENT, system)  # 보류 문구는 한국어 그대로 내라고 지시

    def test_emergency_rule_kept_with_language_rule(self):
        self.replies = ["ko: 흉통\nen: chest pain", "answer [1]"]
        generate.answer("chest pain", emergency=True, lang="en")
        system = self.calls[-1][1]
        self.assertIn(generate.SYS_EMERGENCY_RULE, system)
        self.assertTrue(system.endswith(generate.SYS_LANG_RULE.format(
            lang_name=multilang.prompt_name("en"), insufficient=generate.INSUFFICIENT)))

    def test_abstain_messages_localized(self):
        cases = [
            ("NONE", None, "answer.not_answerable"),  # 확장 NONE
            ("ko: 두통\nen: headache", generate.INSUFFICIENT, "answer.no_evidence"),  # Gemini 보류(한국어 문구)
        ]
        for expansion, reply, key in cases:
            for lang in multilang.SUPPORTED:
                with self.subTest(key=key, lang=lang):
                    self.replies = [expansion] + ([reply] if reply else [])
                    out = generate.answer("q-" + lang + key, lang=lang)
                    self.assertTrue(out["insufficient"])
                    self.assertEqual(out["answer"], multilang.msg(key, lang))

    def test_low_score_abstain_localized_and_min_score_unchanged(self):
        self.assertEqual(generate.MIN_SCORE, 0.50)
        with mock.patch.object(generate, "_search_fn", lambda q, k=5, mode="hybrid": [_chunk("a", 0.3)]):
            self.replies = ["ko: 두통\nen: headache"]
            out = generate.answer("头痛", lang="zh")
        self.assertEqual(out["reason"], "low_score")
        self.assertEqual(out["answer"], multilang.msg("answer.no_evidence", "zh"))

    def test_translated_insufficient_is_detected(self):
        self.assertTrue(generate.is_insufficient("This cannot be confirmed from the provided materials."))
        self.assertTrue(generate.is_insufficient("提供された資料からは確認できません。"))
        self.assertTrue(generate.is_insufficient("无法从所提供的资料中确认。"))
        # 인용이 있거나 다른 말이 섞이면 보류가 아니다
        # 인용 번호가 붙어도 답변 전체가 이 문구뿐이면 보류 (2027-01-03 숨은 보류 수정)
        self.assertTrue(generate.is_insufficient("This cannot be confirmed from the provided materials [1]."))
        self.assertFalse(generate.is_insufficient("Fever is common. This cannot be confirmed from the provided materials."))

    def test_route_smalltalk_and_off_topic_localized(self):
        self.replies = ['{"intent": "off_topic", "query": "", "reply": "x"}']
        r = generate.route("今天天气怎么样", lang="zh")
        self.assertEqual(r["reply"], multilang.msg("route.off_topic", "zh"))
        self.assertIn(multilang.prompt_name("zh"), self.calls[-1][1])
        self.replies = ['{"intent": "smalltalk", "query": "", "reply": ""}']
        r = generate.route("こんにちは", lang="ja")
        self.assertEqual(r["reply"], multilang.msg("route.smalltalk", "ja"))

    def test_route_korean_unchanged(self):
        self.replies = ['{"intent": "off_topic", "query": "", "reply": "x"}']
        r = generate.route("오늘 날씨 어때")
        self.assertEqual(r["reply"], generate.MSG_OFF_TOPIC)
        self.assertEqual(self.calls[-1][1], generate.SYS_ROUTE)


class TranslationFailure(GenerateBase):
    """번역(= 검색어 확장)이 실패하면 원 질문으로 계속한다."""

    def test_api_error_continues_with_original(self):
        self.replies = [RuntimeError("quota"), "回答 [1]"]
        out = generate.answer("头痛的原因是什么", lang="zh")
        self.assertFalse(out["insufficient"])
        self.assertEqual(out["queries"], ["头痛的原因是什么"])
        self.assertEqual([q for q, _ in self.search_calls], ["头痛的原因是什么"])

    def test_bad_format_continues_with_original(self):
        self.replies = ["申し訳ありませんが", "回答 [1]"]
        out = generate.answer("頭痛の原因は？", lang="ja")
        self.assertEqual(out["queries"], ["頭痛の原因は？"])
        self.assertFalse(out["insufficient"])

    def test_failure_is_not_cached(self):
        with mock.patch.object(generate, "EXPAND_CACHE_TTL", 60):
            self.replies = [RuntimeError("x")]
            self.assertEqual(generate.expand_query("头痛"), ["头痛"])
            self.replies = ["ko: 두통\nen: headache"]
            self.assertEqual(generate.expand_query("头痛"), ["头痛", "두통", "headache"])


class SearchMode(GenerateBase):
    def test_zh_ja_original_is_dense_only(self):
        for q in ("头痛的原因", "頭が痛い"):
            with self.subTest(q=q):
                self.search_calls.clear()
                self.replies = ["ko: 두통 원인\nen: headache causes", "x [1]"]
                generate.answer(q, lang="en")  # 답변 언어와 관계없이 질문 문장 언어로 정한다
                modes = dict(self.search_calls)
                self.assertEqual(modes[q], "dense")
                self.assertEqual(modes["두통 원인"], "hybrid")
                self.assertEqual(modes["headache causes"], "hybrid")

    def test_ko_en_original_is_hybrid(self):
        for q in ("머리가 아파요", "Why do I have a headache?"):
            with self.subTest(q=q):
                self.search_calls.clear()
                self.replies = ["ko: 두통 원인\nen: headache causes", "x [1]"]
                generate.answer(q, lang="zh")  # 후속 질문을 한국어로 다시 쓴 경우 등
                self.assertEqual(dict(self.search_calls)[q], "hybrid")

    def test_search_fn_without_mode_falls_back(self):
        calls = []
        with mock.patch.object(generate, "_search_fn", lambda q, k=5: calls.append(q) or [_chunk(q, 0.9)]):
            self.replies = [RuntimeError("x"), "x [1]"]
            generate.answer("头痛", lang="zh")
        self.assertEqual(calls, ["头痛"])


class ExpansionCache(GenerateBase):
    def test_disabled_by_default(self):
        self.assertEqual(generate.EXPAND_CACHE_TTL, 0)
        self.replies = ["ko: 두통\nen: headache", "ko: 두통\nen: headache"]
        generate.expand_query("头痛")
        generate.expand_query("头痛")
        self.assertEqual(len(self.calls), 2)

    def test_hit_skips_call_and_stores_no_question_text(self):
        with mock.patch.object(generate, "EXPAND_CACHE_TTL", 60):
            self.replies = ["ko: 두통\nen: headache"]
            a = generate.expand_query("头痛")
            b = generate.expand_query("头痛")
            self.assertEqual(a, b)
            self.assertEqual(len(self.calls), 1)
            stored = json.dumps(generate._expand_cache, ensure_ascii=False)
            self.assertNotIn("头痛", stored)  # 키는 해시, 값은 확장 검색어뿐

    def test_none_is_cached(self):
        with mock.patch.object(generate, "EXPAND_CACHE_TTL", 60):
            self.replies = ["NONE"]
            self.assertEqual(generate.expand_query("预约"), [])
            self.assertEqual(generate.expand_query("预约"), [])
            self.assertEqual(len(self.calls), 1)

    def test_max_size(self):
        with mock.patch.object(generate, "EXPAND_CACHE_TTL", 60), mock.patch.object(generate, "EXPAND_CACHE_MAX", 3):
            for i in range(5):
                self.replies = [f"ko: q{i}\nen: e{i}"]
                generate.expand_query(f"question {i}")
            self.assertEqual(len(generate._expand_cache), 3)


# ---------------------------------------------------------------------------
# app.chat / hospitals
# ---------------------------------------------------------------------------
class ChatLanguage(unittest.TestCase):
    BODY = "body [1]"

    def setUp(self):
        from fastapi.testclient import TestClient

        self.client = TestClient(app_mod.app)
        self.sid = "ml-" + self.id().rsplit(".", 1)[-1][:60]
        self.route = mock.Mock(return_value={"intent": "medical", "query": "q", "reply": ""})
        self.answer = mock.Mock(return_value={"answer": self.BODY, "insufficient": False, "sources": [], "reason": None})
        self.dept = mock.Mock(return_value={"department": "내과", "dept_code": "D001", "reason": "r",
                                            "needs_emergency": False})
        for p in [
            mock.patch.object(generate, "_client", object()),
            mock.patch.object(app_mod.search, "_index", object()),
            mock.patch.object(em, "gemini_classify", lambda t: []),
            mock.patch.object(app_mod, "attach_evidence", lambda s: s),
            mock.patch.object(app_mod, "EMERGENCY_NOTICE_IN_ANSWER", True),
            mock.patch.object(generate, "route", self.route),
            mock.patch.object(generate, "answer", self.answer),
            mock.patch.object(app_mod, "_dept_part", self.dept),
        ]:
            p.start()
            self.addCleanup(p.stop)
        app_mod._histories.clear()
        app_mod._mental_at.clear()

    def post(self, msg, lang=None):
        body = {"message": msg, "session_id": self.sid}
        if lang is not None:
            body["lang"] = lang
        r = self.client.post("/api/chat", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_korean_response_shape_and_calls_unchanged(self):
        d = self.post("머리가 아파요", lang="ko")
        self.assertNotIn("lang", d)
        self.assertNotIn("lang", self.route.call_args.kwargs)
        self.assertNotIn("lang", self.answer.call_args.kwargs)
        self.assertNotIn("lang", self.dept.call_args.kwargs)

    def test_detected_language_passed_down(self):
        for msg, want in [("I have a headache", "en"), ("我头疼", "zh"), ("頭が痛い", "ja")]:
            with self.subTest(msg=msg):
                d = self.post(msg)
                self.assertEqual(d["lang"], want)
                self.assertEqual(self.route.call_args.args[2] if len(self.route.call_args.args) > 2
                                 else self.route.call_args.kwargs.get("lang"), want)
                self.assertEqual(self.answer.call_args.kwargs.get("lang"), want)
                self.assertEqual(self.dept.call_args.kwargs.get("lang"), want)

    def test_message_language_beats_ui_language(self):
        d = self.post("머리가 아파요", lang="en")  # 화면은 영어, 질문은 한국어 → 한국어로 답한다
        self.assertNotIn("lang", d)
        d = self.post("I have a headache", lang="ko")
        self.assertEqual(d["lang"], "en")

    def test_ui_language_breaks_han_tie(self):
        self.assertEqual(self.post("胃痛", lang="ja")["lang"], "ja")
        self.assertEqual(self.post("胃痛", lang="zh")["lang"], "zh")

    def test_emergency_notice_localized(self):
        for msg, lang in [("I can't breathe", "en"), ("我喘不过气来", "zh"), ("息ができません", "ja")]:
            with self.subTest(msg=msg):
                d = self.post(msg)
                self.assertEqual(d["emergency"]["level"], "E1")
                note = multilang.msg("emergency.E1", lang)
                self.assertTrue(d["answer"].startswith(note))
                self.assertNotIn(em.NOTICE_E1, d["answer"])
                self.assertIn("119", d["answer"])
                self.assertEqual(d["hospital"]["department"], "응급의학과")  # 진료과는 한국어 코드값 그대로
                self.assertEqual(d["hospital"]["reason"], note)

    def test_off_topic_reply_passes_through(self):
        self.route.return_value = {"intent": "off_topic", "query": "", "reply": "only medical"}
        d = self.post("What's the weather?")
        self.assertEqual(d["answer"], "only medical")
        self.assertEqual(d["lang"], "en")

    def test_not_loaded_message_localized(self):
        with mock.patch.object(app_mod.search, "_index", None):
            d = self.post("I have a headache")
        self.assertEqual(d["answer"], multilang.msg("app.not_loaded", "en"))
        with mock.patch.object(app_mod.search, "_index", None):
            d = self.post("머리가 아파요")
        self.assertEqual(d["answer"], app_mod.MSG_NOT_LOADED)

    def test_answer_failure_localized(self):
        self.answer.side_effect = RuntimeError("boom")
        d = self.post("頭が痛い")
        self.assertEqual(d["answer"], multilang.msg("app.answer_failed", "ja"))
        self.assertTrue(d["insufficient"])


class HospitalsLanguage(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient

        self.client = TestClient(app_mod.app)

    def _post(self, lang, result=None, exc=None):
        fake = mock.Mock(return_value=result, side_effect=exc)
        from backend import recommend_hospital

        with mock.patch.object(recommend_hospital, "find_nearby", fake):
            body = {"department": "내과", "lat": 37.5, "lon": 127.0}
            if lang is not None:
                body["lang"] = lang
            return self.client.post("/api/hospitals", json=body), fake

    def test_message_localized_but_hospital_data_untouched(self):
        ko_msg = "근처에서 해당 진료과 병원을 찾지 못했습니다."
        res = {"hospitals": [{"name": "서울대학교병원", "addr": "서울특별시 종로구"}], "message": ko_msg}
        r, fake = self._post("zh", res)
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["message"], multilang.msg("hospital.none_found", "zh"))
        self.assertEqual(d["hospitals"], res["hospitals"])  # 병원 이름·주소는 번역하지 않는다
        self.assertEqual(fake.call_args.args[0]["department"], "내과")  # 진료과는 한국어 코드값 그대로 API로

    def test_korean_unchanged(self):
        res = {"hospitals": [], "message": "근처에서 해당 진료과 병원을 찾지 못했습니다."}
        for lang in (None, "ko"):
            with self.subTest(lang=lang):
                r, _ = self._post(lang, res)
                self.assertEqual(r.json(), res)

    def test_unknown_message_passes_through(self):
        res = {"hospitals": [], "message": "다른 문구"}
        self.assertEqual(self._post("en", res)[0].json()["message"], "다른 문구")

    def test_failure_detail_localized(self):
        r, _ = self._post("ja", exc=RuntimeError("api down"))
        self.assertEqual(r.status_code, 502)
        self.assertEqual(r.json()["detail"], multilang.msg("app.hospital_failed", "ja"))
        r, _ = self._post(None, exc=RuntimeError("api down"))
        self.assertEqual(r.json()["detail"], "병원 정보를 가져오지 못했습니다. 잠시 후 다시 시도해 주세요.")


if __name__ == "__main__":
    unittest.main()
