"""응급 판정 다국어 테스트 (Gemini 호출 없음 / mock):  python -m pytest tests/test_emergency_multilang.py

- 6절 표의 같은 뜻 문장 4개 언어 → 키워드 판정 등급이 한국어와 같은가 (언어 간 일치)
- 영어·중국어·일본어 키워드 사전의 키가 별표 1 항목 ID 와 같은가 (기준에 없는 항목 금지)
- 안내 문구가 사용자 언어로 나오고 전화번호는 그대로인가, 한국어 문구는 기존과 글자 그대로인가
- Gemini 가 고른 1-아 를 외국어 소아 단서로도 유지하는가, E1_MENTAL 다음 턴·"응급 아님" 단정 제거의 외국어 처리
"""

import sys
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend import emergency as em  # noqa: E402
from backend import emergency_i18n as ei  # noqa: E402
from emergency_multilang_cases import CASES, EXTRA, FOLLOWUPS  # noqa: E402

DAY = datetime(2026, 12, 2, 14, 0)  # 평일 낮: 2-마(소아 고열)는 시각 조건 때문에 걸리지 않는다
NIGHT = datetime(2026, 12, 2, 20, 0)
LANGS = ("en", "zh", "ja")


def kw(text, now=DAY):
    return em.assess(text, gemini_fn=None, now=now)


class TestParityWithKorean(unittest.TestCase):
    def test_same_level_as_korean(self):
        for n, texts, key in CASES:
            ko = kw(texts["ko"])
            for lang in LANGS:
                with self.subTest(row=n, lang=lang):
                    a = kw(texts[lang])
                    self.assertEqual(a.level, ko.level, f"#{n} {lang}: {texts[lang]!r} → {a.level} {a.items} (ko {ko.level} {ko.items})")
                    self.assertEqual(a.mental_info, ko.mental_info, f"#{n} {lang} MENTAL_INFO")
                    if key:
                        self.assertIn(key, a.items, f"#{n} {lang}: {a.items}")

    def test_child_fever_at_night(self):
        """6절 3번 (아이 발열 + 경기): 야간에는 2-마도 함께 (E1 이 있으면 등급은 E1)."""
        texts = CASES[2][1]
        for lang in ("ko",) + LANGS:
            with self.subTest(lang=lang):
                self.assertIn("1-아", kw(texts[lang], NIGHT).items)

    def test_child_fever_only_night(self):
        cases = {"en": "My 3 year old has a fever of 39 degrees", "zh": "我3岁的孩子发烧39度", "ja": "3歳の子どもが39度の熱があります"}
        for lang, t in cases.items():
            with self.subTest(lang=lang):
                self.assertEqual(kw(t, NIGHT).level, em.E2)
                self.assertIn("2-마", kw(t, NIGHT).items)
                self.assertNotIn("2-마", kw(t, DAY).items)
        self.assertNotIn("2-마", kw("My 12 year old has a fever of 39 degrees", NIGHT).items)  # 8세 초과
        self.assertNotIn("2-마", kw("My child has a temperature of 37.5 degrees", NIGHT).items)  # 38℃ 미만
        self.assertIn("2-마", kw("My baby has a fever of 102 F", NIGHT).items)  # 화씨 → 38.9℃

    def test_extra(self):
        for lang, text, level, item in EXTRA:
            with self.subTest(text=text):
                a = kw(text)
                self.assertEqual(a.level, level, f"{text!r} → {a.items}")
                if item:
                    self.assertIn(item, a.items)


class TestDictionaryShape(unittest.TestCase):
    def test_keys_are_criteria_ids(self):
        for lang, table in ei.KEYWORDS.items():
            with self.subTest(lang=lang):
                self.assertEqual(set(table), set(em.ALL_IDS))

    def test_languages_cover_config(self):
        import multilang

        # 지원 언어 중 한국어 외 언어는 모두 키워드 사전이 있어야 한다 (언어를 추가할 때 사전도 함께 만들게)
        self.assertEqual(set(ei.KEYWORDS), set(multilang.SUPPORTED) - {"ko"})

    def test_union_regardless_of_detected_language(self):
        """언어 감지가 틀려도 응급 판정은 빠지지 않는다: 한 문장에 여러 언어가 섞여도 모두 본다."""
        a = kw("머리가 아파요 and I can't breathe")
        self.assertEqual(a.level, em.E1)
        self.assertIn("1-나-2", a.items)
        a = kw("胸が痛い 我想死")  # 일본어 + 중국어
        self.assertEqual(a.level, em.E1_MENTAL)


class TestNotices(unittest.TestCase):
    def test_korean_notices_unchanged(self):
        a = kw("숨을 쉴 수가 없어요")
        self.assertEqual(a.notices, [{"type": "E1", "text": em.NOTICE_E1}])
        self.assertEqual(a.notices_for("ko"), a.notices)
        self.assertEqual(a.notices_for(None), a.notices)
        self.assertEqual(a.notices_for("fr"), a.notices)  # 지원하지 않는 언어 → 한국어
        self.assertEqual(em.notice_text(em.E1_MENTAL, "ko"), em.NOTICE_E1_MENTAL)
        self.assertEqual(em.notice_text(em.MENTAL_INFO, "ko"), em.NOTICE_MENTAL_INFO)

    def test_localized_notices_keep_numbers(self):
        for lang in LANGS:
            for kind in (em.E1, em.E2, em.E1_MENTAL, em.MENTAL_INFO):
                with self.subTest(lang=lang, kind=kind):
                    text = em.notice_text(kind, lang)
                    self.assertNotEqual(text, em.notice_text(kind, "ko"))
                    self.assertIn("119", text) if kind != em.MENTAL_INFO else None
                    if kind in (em.E1_MENTAL, em.MENTAL_INFO):
                        for num in ("109", "1588-9191", "1388", "1577-0199"):
                            self.assertIn(num, text)
                    self.assertNotIn("1339", text)  # 공식 근거를 확인하지 못한 번호는 넣지 않는다

    def test_notices_for_order(self):
        a = kw("수면제를 한꺼번에 먹었어요 죽고 싶어요")
        self.assertEqual([n["type"] for n in a.notices_for("ja")], [n["type"] for n in a.notices])

    def test_fixed_hospital_localized_reason(self):
        h = em.fixed_emergency_hospital("en")
        self.assertEqual(h["department"], "응급의학과")  # 공공 API 코드값은 한국어 그대로
        self.assertEqual(h["reason"], em.notice_text(em.E1, "en"))
        self.assertEqual(em.fixed_emergency_hospital()["reason"], em.NOTICE_E1)


class TestGeminiFilterAndFollowups(unittest.TestCase):
    def test_gemini_child_seizure_kept_for_foreign_child_cue(self):
        for t in ("My son is having a seizure", "我儿子在抽搐", "息子がけいれんしています"):
            with self.subTest(t=t):
                a = em.assess(t, gemini_fn=lambda _t: ["1-아"], now=DAY)
                self.assertIn("1-아", a.items)
        a = em.assess("I am having a seizure", gemini_fn=lambda _t: ["1-아"], now=DAY)
        self.assertNotIn("1-아", a.items)  # 소아 단서가 없으면 Gemini 의 1-아는 버린다 (한국어와 같은 규칙)

    def test_after_mental_followups(self):
        for n, texts, expect_mental in FOLLOWUPS:
            for lang in ("ko",) + LANGS:
                with self.subTest(row=n, lang=lang):
                    a, up = em.after_mental(kw(texts[lang]), texts[lang])
                    self.assertEqual(up, expect_mental)
                    self.assertEqual(a.level == em.E1_MENTAL, expect_mental)
                    if not expect_mental:
                        self.assertTrue(a.mental_info)

    def test_remove_not_emergency_claims_foreign(self):
        cases = [
            ("Rest at home. This is not an emergency. See a doctor if it persists.", 1),
            ("You don't need to go to the ER for this.", 1),
            ("请多休息。这不是紧急情况。如果持续请就医。", 1),
            ("安静にしてください。緊急ではありません。続く場合は受診してください。", 1),
            ("Seek care if symptoms continue.", 0),
        ]
        for text, n in cases:
            with self.subTest(text=text):
                cleaned, removed = em.remove_not_emergency_claims(text)
                self.assertEqual(removed, n)
                if n:
                    self.assertNotRegex(cleaned, r"not an emergency|ER for this|不是紧急|緊急ではありません")

    def test_korean_remove_unchanged(self):
        text = "응급 상황은 아닙니다. 물을 충분히 드세요."
        cleaned, n = em.remove_not_emergency_claims(text)
        self.assertEqual(n, 1)
        self.assertEqual(cleaned, "물을 충분히 드세요.")


class TestLatency(unittest.TestCase):
    def test_keyword_union_fast(self):
        """키워드 판정은 4개 언어 사전을 다 돌려도 3초 제한에 비해 무시할 수준이어야 한다."""
        import time

        texts = [t for _, d, _ in CASES for t in d.values()]
        t0 = time.perf_counter()
        for t in texts:
            em.keyword_items(t, DAY)
        per = (time.perf_counter() - t0) / len(texts)
        self.assertLess(per, 0.05, f"건당 {per * 1000:.1f}ms")


if __name__ == "__main__":
    unittest.main()
