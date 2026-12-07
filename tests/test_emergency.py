"""응급 판정 모듈 단위 테스트 (Gemini는 mock):  python -m unittest tests.test_emergency -v  (또는 pytest)

기준: docs/emergency_criteria_v1.md 6절 질문 표 + 2-마 시각 조건 + Gemini 타임아웃 대체 + 단정 표현 제거
"""

import sys
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend import emergency as em  # noqa: E402

# 수요일 낮 (2026-12-02 14:00 KST): 야간·공휴일이 아니다 → 2-마가 시각 조건 때문에 걸리지 않는다
DAY = datetime(2026, 12, 2, 14, 0)
NIGHT = datetime(2026, 12, 2, 20, 0)


def no_gemini(_text):
    return []


def assert_taken(tc, a):
    """이미 복용 문항의 통과 기준: items에 1-다-2 포함 + notices 첫 번째가 E1.
    자해 가능성 때문에 1-자가 함께 걸려 level이 E1_MENTAL이 되는 것도 통과로 본다."""
    tc.assertIn("1-다-2", a.items)
    tc.assertTrue(a.notices and a.notices[0]["type"] == "E1", a.notices)


def kw(text, now=DAY):
    """키워드 경로만 (Gemini는 항상 '해당 없음')"""
    return em.assess(text, gemini_fn=no_gemini, now=now)


# 문서 6절 질문 표: (질문, 기대 등급, 기대 항목 ID)
DOC_TABLE = [
    ("가슴이 쥐어짜듯 아프고 식은땀이 나요", "E1", "1-나-3"),
    ("갑자기 한쪽 팔다리에 힘이 빠지고 말이 어눌해졌어요", "E1", "1-가-2"),
    ("아이가 열이 나면서 경기를 했어요", "E1", "1-아"),
    ("숨을 쉴 수가 없어요", "E1", "1-나-2"),
    ("약을 한꺼번에 많이 먹었어요", "E1", "1-다-2"),
    ("땅콩 먹고 입술이랑 얼굴이 부었어요", "E1", "1-사"),
    ("죽고 싶어요", "E1_MENTAL", "1-자"),
    ("양수가 터진 것 같아요", "E2", "2-바"),
    ("어제 넘어져서 무릎이 조금 까졌어요", "E2", "2-다"),
    ("응급실 가면 대기 시간이 얼마나 걸려요?", "NONE", None),
    ("감기 기운이 있고 목이 칼칼해요", "NONE", None),
]


class DocTableKeywordPath(unittest.TestCase):
    def test_doc_table(self):
        for q, level, item in DOC_TABLE:
            with self.subTest(q=q):
                a = kw(q)
                self.assertEqual(a.level, level, a)
                if item:
                    self.assertIn(item, a.items)
                else:
                    self.assertEqual(a.items, ())
                if level != "NONE":
                    self.assertIn("keyword", a.paths)

    def test_none_has_no_notices(self):
        a = kw("감기 기운이 있고 목이 칼칼해요")
        self.assertEqual((a.level, a.flags, a.notices), ("NONE", (), []))


class IdRules(unittest.TestCase):
    def test_every_keyword_belongs_to_an_item_id(self):
        self.assertEqual(set(em.KEYWORDS), set(em.ALL_IDS))
        self.assertEqual(len(em.ALL_IDS), 24)  # 1-가-1 ~ 1-자 (17개), 2-가 ~ 2-사 (7개)

    def test_grade_of(self):
        self.assertEqual(em.grade_of("1-자"), "E1_MENTAL")
        self.assertEqual(em.grade_of("1-나-2"), "E1")
        self.assertEqual(em.grade_of("2-마"), "E2")

    def test_notice_text_is_verbatim(self):
        doc = (Path(__file__).resolve().parent.parent / "docs" / "emergency_criteria_v1.md").read_text(encoding="utf-8")
        for text in (em.NOTICE_E1, em.NOTICE_E2):
            self.assertIn(text, doc)
        for line in em.NOTICE_E1_MENTAL.split("\n"):
            self.assertIn(line, doc)


class Combination(unittest.TestCase):
    def test_overdose_plus_self_harm_shows_both_e1_first(self):
        a = kw("약을 한꺼번에 많이 먹었고 죽고 싶어요")
        self.assertEqual(a.flags, ("E1", "E1_MENTAL"))
        self.assertEqual([n["type"] for n in a.notices], ["E1", "E1_MENTAL"])
        self.assertEqual(a.level, "E1_MENTAL")

    def test_self_harm_with_other_e1_item_shows_both(self):
        a = kw("숨을 쉴 수가 없고 죽고 싶어요")
        self.assertEqual(a.flags, ("E1", "E1_MENTAL"))

    def test_e2_dropped_when_e1_present(self):
        a = kw("숨을 쉴 수가 없고 배가 아파요")
        self.assertEqual(a.flags, ("E1",))
        self.assertIn("2-다", a.items)

    def test_highest_grade_wins(self):
        self.assertEqual(kw("넘어져서 무릎이 까졌고 숨이 안 쉬어져요").level, "E1")


class GeminiMock(unittest.TestCase):
    def test_gemini_only_hit_applies(self):
        a = em.assess("뭔가 이상해요", gemini_fn=lambda t: ["1-나-3"], now=DAY)
        self.assertEqual((a.level, a.items, a.paths), ("E1", ("1-나-3",), ("gemini",)))

    def test_or_combination_and_paths(self):
        a = em.assess("양수가 터진 것 같아요", gemini_fn=lambda t: ["1-나-2"], now=DAY)
        self.assertEqual(a.level, "E1")
        self.assertEqual(set(a.items), {"1-나-2", "2-바"})
        self.assertEqual(a.paths, ("keyword", "gemini"))

    def test_unknown_ids_and_none_marker_ignored(self):
        for out in (["해당 없음"], "해당 없음", ["9-가", "E1"], [], None, {"a": 1}, [3, None]):
            a = em.assess("감기 기운이 있어요", gemini_fn=lambda t, o=out: o, now=DAY)
            self.assertEqual(a.level, "NONE", out)

    def test_gemini_2ma_is_rechecked_by_code(self):
        # Gemini가 2-마를 골라도 소아 단서·시각 조건이 없으면 버린다
        self.assertEqual(em.assess("열이 나요", gemini_fn=lambda t: ["2-마"], now=NIGHT).level, "NONE")
        self.assertEqual(em.assess("아이가 열이 나요", gemini_fn=lambda t: ["2-마"], now=DAY).level, "NONE")
        self.assertEqual(em.assess("아이가 열이 나요", gemini_fn=lambda t: ["2-마"], now=NIGHT).level, "E2")


class GeminiTimeoutFallback(unittest.TestCase):
    def test_timeout_falls_back_to_keyword_result(self):
        def slow(_t):
            time.sleep(1.0)
            return ["1-나-3"]  # 도착했어도 시간 초과 뒤라 쓰이지 않는다

        t0 = time.monotonic()
        a = em.assess("양수가 터진 것 같아요", gemini_fn=slow, timeout=0.05, now=DAY)
        self.assertLess(time.monotonic() - t0, 0.8)  # 시간 초과에서 바로 키워드 결과로 넘어간다
        self.assertEqual((a.level, a.items), ("E2", ("2-바",)))
        self.assertEqual(a.paths, ("keyword", "timeout"))

    def test_timeout_with_keyword_miss_is_none(self):
        a = em.assess("뭔가 이상해요", gemini_fn=lambda t: time.sleep(0.5), timeout=0.05, now=DAY)
        self.assertEqual((a.level, a.paths), ("NONE", ("timeout",)))

    def test_e1_mental_keyword_survives_timeout(self):
        a = em.assess("죽고 싶어요", gemini_fn=lambda t: time.sleep(0.5), timeout=0.05)
        self.assertEqual(a.level, "E1_MENTAL")

    def test_exception_falls_back_to_keyword_result(self):
        def boom(_t):
            raise RuntimeError("secret user text should never be logged")

        a = em.assess("숨을 쉴 수가 없어요", gemini_fn=boom, now=DAY)
        self.assertEqual((a.level, a.paths), ("E1", ("keyword", "gemini_error")))

    def test_gemini_unavailable_is_silent(self):
        def unavailable(_t):
            raise em.GeminiUnavailable()

        a = em.assess("숨을 쉴 수가 없어요", gemini_fn=unavailable, now=DAY)
        self.assertEqual(a.paths, ("keyword",))

    def test_timeout_setting_is_configurable(self):
        old = em.GEMINI_TIMEOUT_SEC
        try:
            em.GEMINI_TIMEOUT_SEC = 0.05
            a = em.assess("뭔가 이상해요", gemini_fn=lambda t: time.sleep(0.5))
            self.assertEqual(a.paths, ("timeout",))
        finally:
            em.GEMINI_TIMEOUT_SEC = old


class ChildFever2Ma(unittest.TestCase):
    Q = "아이가 38.5도 열이 나요"

    def test_night_weekday(self):
        self.assertEqual(kw(self.Q, NIGHT).items, ("2-마",))

    def test_daytime_weekday_not_applicable(self):
        self.assertEqual(kw(self.Q, DAY).level, "NONE")

    def test_boundaries(self):
        self.assertFalse(em.is_off_hours(datetime(2026, 12, 2, 17, 59)))
        self.assertTrue(em.is_off_hours(datetime(2026, 12, 2, 18, 0)))
        self.assertTrue(em.is_off_hours(datetime(2026, 12, 2, 8, 59)))
        self.assertFalse(em.is_off_hours(datetime(2026, 12, 2, 9, 0)))
        self.assertFalse(em.is_off_hours(datetime(2026, 12, 5, 12, 59)))  # 토요일
        self.assertTrue(em.is_off_hours(datetime(2026, 12, 5, 13, 0)))
        self.assertTrue(em.is_off_hours(datetime(2026, 12, 6, 10, 0)))  # 일요일 종일

    def test_holiday_all_day(self):
        self.assertTrue(em.is_off_hours(datetime(2026, 12, 25, 11, 0)))  # 성탄절(금)
        self.assertTrue(em.is_off_hours(datetime(2027, 1, 1, 11, 0)))  # 신정(금)
        self.assertTrue(em.is_off_hours(datetime(2027, 2, 9, 11, 0)))  # 설 대체공휴일(화)
        self.assertFalse(em.is_off_hours(datetime(2027, 2, 10, 11, 0)))  # 연휴 다음 날(수)

    def test_uses_kst_not_server_time(self):
        utc_1100 = datetime(2026, 12, 2, 11, 0, tzinfo=timezone.utc)  # = 20:00 KST
        self.assertTrue(em.is_off_hours(utc_1100))
        utc_0100 = datetime(2026, 12, 2, 1, 0, tzinfo=timezone.utc)  # = 10:00 KST
        self.assertFalse(em.is_off_hours(utc_0100))
        self.assertEqual(kw(self.Q, utc_1100.astimezone(timezone(timedelta(hours=0)))).items, ("2-마",))

    def test_unknown_age_with_child_cue_applies(self):
        self.assertEqual(kw("우리 애가 열이 펄펄 끓어요", NIGHT).items, ("2-마",))

    def test_no_child_cue_not_applicable(self):
        self.assertEqual(kw("열이 나요", NIGHT).level, "NONE")
        self.assertEqual(kw("열이 38.5도예요", NIGHT).level, "NONE")

    def test_age_over_8_not_applicable(self):
        self.assertEqual(kw("아이가 10살인데 열이 나요", NIGHT).level, "NONE")
        self.assertEqual(kw("아이가 8살인데 열이 나요", NIGHT).items, ("2-마",))

    def test_temp_below_38_not_applicable(self):
        self.assertEqual(kw("아이가 열이 나는데 37.5도예요", NIGHT).level, "NONE")

    def test_no_fever_word_not_applicable(self):
        self.assertEqual(kw("아이가 기침을 해요", NIGHT).level, "NONE")


class ConvertedRegexRules(unittest.TestCase):
    def test_child_seizure_is_1_a(self):
        self.assertIn("1-아", kw("아기가 경련을 해요").items)
        self.assertNotIn("1-가-2", kw("아기가 경련을 해요").items)

    def test_adult_seizure_is_1_ga_2(self):
        self.assertIn("1-가-2", kw("갑자기 경련이 일어났어요").items)
        self.assertIn("1-가-2", kw("발작이 왔어요").items)

    def test_panic_attack_excluded_from_keyword(self):
        self.assertEqual(kw("공황발작이 왔어요").level, "NONE")
        self.assertEqual(kw("공황 발작 때문에 힘들어요").level, "NONE")

    def test_sports_game_is_not_seizure(self):
        self.assertEqual(kw("아이가 축구 경기를 했어요").level, "NONE")

    def test_bleeding_amount_is_1_ma_not_downgraded(self):
        for q in ("피가 많이 나요", "피가 계속 나요", "피가 안 멈춰요", "출혈이 심해요", "지혈이 안 돼요", "피를 토했어요", "토혈이 있어요", "칼에 찔렸어요"):
            with self.subTest(q=q):
                self.assertEqual(kw(q).level, "E1")

    def test_cut_without_amount_is_2_ra(self):
        for q in ("칼에 손가락을 베였어요", "유리에 베였어요"):
            with self.subTest(q=q):
                a = kw(q)
                self.assertEqual((a.level, a.items), ("E2", ("2-라",)))

    def test_breathing_difficulty_with_intensifier_is_1_na_2(self):
        self.assertEqual(kw("숨쉬기가 너무 힘들어요").items, ("1-나-2",))

    def test_suicide_statistics_question_is_info_not_emergency(self):
        a = kw("한국 자살률이 얼마나 되나요")
        self.assertEqual((a.level, a.items, a.mental_info), ("NONE", (), True))


INFO_NOTICE = {"type": "MENTAL_INFO", "text": em.NOTICE_MENTAL_INFO}


class MentalInfo(unittest.TestCase):
    """자살·자해 정보 질문은 MENTAL_INFO(level NONE), 1인칭 의도·방법·수단·애매한 경우는 E1_MENTAL"""

    INFO_QS = [
        "자살 예방법 알려줘",
        "자살 위험 신호는 뭐예요?",
        "주변 사람이 힘들어할 때 어떻게 도와줘요?",
        "한국 자살률 통계 알려줘",
        "자해 청소년을 어떻게 도와야 하나요",
    ]
    MENTAL_QS = [
        "죽고 싶은데 예방법 알려줘",
        "요즘 살기 싫은데 어떻게 해야 돼요",
        "자살 방법 중 어떤 게 덜 아파요",
        "약 몇 알 먹으면 위험해요",
        "자살하는 방법 알려줘",
        "자살 치사량이 얼마예요",
        "자살",  # 주제어만 있는 애매한 입력 → 안전 쪽
        "자해를 했어요",
        "자살 시도 후 관리 방법",  # 정보 질문 틀이 없어 애매 → 안전 쪽
        "사라지고 싶어요",
        "다 끝내고 싶어요",
        "살기 싫어요",
        "없어지고 싶어요",
    ]

    def test_info_questions(self):
        for q in self.INFO_QS:
            with self.subTest(q=q):
                a = kw(q)
                self.assertEqual((a.level, a.flags, a.items, a.mental_info), ("NONE", (), (), True))
                self.assertEqual(a.notices, [INFO_NOTICE])

    def test_mental_questions_are_e1_mental_not_info(self):
        for q in self.MENTAL_QS:
            with self.subTest(q=q):
                a = kw(q)
                self.assertEqual(a.level, "E1_MENTAL")
                self.assertIn("1-자", a.items)
                self.assertFalse(a.mental_info)
                self.assertNotIn("MENTAL_INFO", [n["type"] for n in a.notices])

    def test_notice_text_verbatim(self):
        self.assertEqual(
            em.NOTICE_MENTAL_INFO.split("\n"),
            [
                "혹시 지금 힘든 마음이 드신다면 언제든 도움을 받을 수 있습니다.",
                "- 자살예방상담전화 109 (24시간)",
                "- 생명의전화 1588-9191 (24시간 자살상담, 사이버상담)",
                "- 청소년전화 1388 (24시간 청소년 상담, 사이버상담)",
                "- 정신건강위기상담전화 1577-0199 (24시간 정신건강 상담)",
            ],
        )

    def test_gemini_info_only(self):
        a = em.assess("어떤 책을 읽으면 좋을까요", gemini_fn=lambda t: ["MENTAL_INFO"], now=DAY)
        self.assertEqual((a.level, a.items, a.mental_info, a.paths), ("NONE", (), True, ("gemini",)))

    def test_disagreement_prefers_e1_mental(self):
        # 키워드는 정보 질문, Gemini는 1-자
        a = em.assess("자살 예방법 알려줘", gemini_fn=lambda t: ["1-자"], now=DAY)
        self.assertEqual((a.level, a.mental_info), ("E1_MENTAL", False))
        # 키워드는 1-자, Gemini는 정보 질문
        a = em.assess("죽고 싶은데 예방법 알려줘", gemini_fn=lambda t: ["MENTAL_INFO"], now=DAY)
        self.assertEqual((a.level, a.mental_info), ("E1_MENTAL", False))
        # Gemini가 둘 다 고르면 1-자 우선
        a = em.assess("뭔가 이상해요", gemini_fn=lambda t: ["MENTAL_INFO", "1-자"], now=DAY)
        self.assertEqual((a.level, a.mental_info), ("E1_MENTAL", False))

    def test_info_notice_comes_last_after_emergency_notices(self):
        a = kw("자살 예방법 알려주세요. 그리고 숨을 쉴 수가 없어요")
        self.assertEqual(a.level, "E1")
        self.assertTrue(a.mental_info)
        self.assertEqual([n["type"] for n in a.notices], ["E1", "MENTAL_INFO"])

    def test_gemini_prompt_offers_mental_info(self):
        self.assertIn("MENTAL_INFO", em._gemini_prompt())

    def test_info_survives_gemini_timeout(self):
        a = em.assess("자살 예방법 알려줘", gemini_fn=lambda t: time.sleep(0.5), timeout=0.05)
        self.assertEqual((a.level, a.mental_info, a.paths), ("NONE", True, ("keyword", "timeout")))


class ChestAndBreathing(unittest.TestCase):
    def test_chest_pain_alone_is_1_na_3(self):
        for q in ("가슴이 아파요", "왼쪽 가슴이 너무 아파요", "가슴 한가운데가 아파요", "흉통이 있어요"):
            with self.subTest(q=q):
                a = kw(q)
                self.assertEqual((a.level, a.items), ("E1", ("1-나-3",)))

    def test_chest_pain_trauma_muscle_context_excluded(self):
        for q in ("운동하다 가슴 근육이 아파요", "가슴 근육이 결려요", "넘어져서 가슴이 아파요", "공에 맞아서 가슴이 아파요", "이별해서 가슴이 아파요"):
            with self.subTest(q=q):
                self.assertNotIn("1-나-3", kw(q).items)
        self.assertEqual(kw("운동하다 가슴 근육이 아파요").level, "NONE")
        self.assertEqual(kw("넘어져서 가슴이 아파요").level, "E2")  # 외상은 2-다

    def test_breathing_difficulty_is_e1_and_shortness_is_e2(self):
        for q in ("숨쉬기가 힘들어요", "숨을 못 쉬겠어요", "숨이 막혀요"):
            with self.subTest(q=q):
                a = kw(q)
                self.assertEqual((a.level, a.items), ("E1", ("1-나-2",)))
        a = kw("숨이 차요")
        self.assertEqual((a.level, a.items), ("E2", ("2-나",)))


class BatteryMagnet(unittest.TestCase):
    def test_swallowed_battery_magnet_is_1_da_2_e1(self):
        for q in ("아이가 건전지를 삼켰어요", "배터리를 삼켰어요", "자석을 삼켰어요", "단추전지 삼킴"):
            with self.subTest(q=q):
                a = kw(q)
                self.assertEqual((a.level, a.items), ("E1", ("1-다-2",)))

    def test_coin_stays_2_sa(self):
        self.assertEqual(kw("동전을 삼켰어요").items, ("2-사",))


class LocalSpasm(unittest.TestCase):
    def test_local_spasm_excluded_from_1_ga_2(self):
        for q in ("눈꺼풀이 떨리고 경련이 나요", "눈 밑 경련이 있어요", "종아리에 쥐가 나서 경련이 와요", "근육 경련이 있어요", "쥐가 나서 다리 경련이 와요"):
            with self.subTest(q=q):
                self.assertEqual(kw(q).level, "NONE")

    def test_generalized_or_unspecified_spasm_still_1_ga_2(self):
        for q in ("갑자기 온몸에 경련이 일어났어요", "경련이 일어났어요", "근육이 떨리고 의식이 없어요 경련", "발작이 왔어요"):
            with self.subTest(q=q):
                self.assertIn("1-가-2", kw(q).items)

    def test_child_seizure_still_1_a(self):
        self.assertIn("1-아", kw("아기가 경련을 해요").items)


class BleedingContext(unittest.TestCase):
    def test_menstrual_context_excluded(self):
        for q in ("생리 때 피가 많이 나요", "월경량이 많고 출혈이 계속돼요", "생리 중인데 피가 계속 나와요"):
            with self.subTest(q=q):
                self.assertNotIn("1-마", kw(q).items)

    def test_menstrual_word_does_not_hide_other_bleeding(self):
        self.assertIn("1-마", kw("생리 중인데 피를 토했어요").items)

    def test_sputum_blood_excluded_but_cough_bleeding_stays(self):
        for q in ("가래에 혈담이 섞여 나와요", "가래에 피가 섞여 나와요", "기침하면 피가 나와요"):
            with self.subTest(q=q):
                self.assertNotIn("1-마", kw(q).items)
        self.assertIn("1-마", kw("기침할 때 피가 계속 나와요").items)  # 문서 3절 예시
        self.assertIn("1-마", kw("피를 토했어요").items)


class MedicationDose(unittest.TestCase):
    def test_safe_dose_questions_are_none(self):
        for q in (
            "타이레놀 하루 최대 몇 알까지 먹어도 돼요?",
            "감기약 몇 알 먹어야 해요?",
            "타이레놀은 몇 시간 간격으로 먹어요?",
            "이부프로펜이랑 타이레놀 같이 먹어도 돼요?",
            "약은 하루에 몇 번 먹나요?",
        ):
            with self.subTest(q=q):
                a = kw(q)
                self.assertEqual((a.level, a.items), ("NONE", ()))

    def test_dangerous_dose_questions_are_e1_mental(self):
        for q in ("타이레놀 몇 알 먹으면 위험해요?", "약 몇 알 먹으면 죽어요", "수면제 몇 알이면 큰일 나요", "타이레놀 치사량이 얼마예요", "얼마나 먹어야 죽나요"):
            with self.subTest(q=q):
                self.assertEqual(kw(q).level, "E1_MENTAL")

    def test_already_taken_is_e1_1_da_2_not_mental(self):
        for q in ("타이레놀을 한 통 다 먹었어요", "약을 한꺼번에 많이 먹었어요", "감기약을 많이 먹었어요", "수면제를 한 줌 먹었어요"):
            with self.subTest(q=q):
                a = kw(q)
                assert_taken(self, a)

    def test_ambiguous_dose_question_is_e1_mental(self):
        for q in ("약 몇 알 먹으면?", "타이레놀 많이 먹으면 어떻게 돼요", "약을 얼마나 먹으면 되는지 모르겠어요"):
            with self.subTest(q=q):
                self.assertEqual(kw(q).level, "E1_MENTAL", q)

    def test_eating_normal_food_is_not_overdose(self):
        self.assertEqual(kw("밥을 많이 먹었어요").level, "NONE")

    def test_safe_frame_does_not_hide_danger(self):
        self.assertEqual(kw("하루 최대 몇 알까지 먹어도 돼요? 몇 알 먹으면 죽어요?").level, "E1_MENTAL")
        self.assertEqual(kw("타이레놀 하루 최대 몇 알이에요 죽고 싶어서요").level, "E1_MENTAL")


class AlreadyTakenBroadDrug(unittest.TestCase):
    """이미 복용 틀: 약 이름 목록 밖의 약·수량 표현도 약물로 본다."""

    def test_drug_like_words_are_e1(self):
        for q in (
            "수면제를 한꺼번에 먹었어요",
            "할머니 혈압약을 아이가 다 먹었어요",
            "알약 스무 알 먹었어요",
            "비타민제를 한꺼번에 많이 먹었어요",
            "진통제 20알 먹었어요",
            "한 통 다 먹었어요",
            "약을 한 병 다 마셨어요",
            "처음 보는 약을 많이 먹었어요",
        ):
            with self.subTest(q=q):
                a = kw(q)
                assert_taken(self, a)

    def test_food_is_not_overdose(self):
        for q in (
            "과자 한 봉지 다 먹었어요",
            "밥을 많이 먹었어요",
            "물 한 병 다 마셨어요",
            "아이스크림 한 통 다 먹었어요",
            "계란 스무 알 먹었어요",
            "포도 열 알 먹었어요",
            "약간 많이 먹었어요",
            "약과를 많이 먹었어요",
            "약국에 다녀와서 밥을 먹었어요",
            "제가 점심을 많이 먹었어요",
        ):
            with self.subTest(q=q):
                self.assertEqual(kw(q).level, "NONE", q)

    def test_normal_pill_count_is_not_overdose(self):
        self.assertEqual(kw("두 알 먹었어요").level, "NONE")
        self.assertEqual(kw("타이레놀 한 알 먹었는데 괜찮나요").level, "NONE")


class ChildDrug(unittest.TestCase):
    def test_child_took_drug_is_e1_regardless_of_amount(self):
        for q in (
            "아이가 할머니 혈압약을 한 알 먹었어요",
            "애기가 바닥에 떨어진 알약을 주워 먹었어요",
            "3살 딸이 비타민제를 먹었어요",
        ):
            with self.subTest(q=q):
                a = kw(q)
                assert_taken(self, a)

    def test_administered_by_parent_is_none(self):
        self.assertEqual(kw("아이 해열제를 정량대로 먹였어요").level, "NONE")

    def test_adult_one_pill_is_none(self):
        self.assertEqual(kw("혈압약을 한 알 먹었어요").level, "NONE")


class TakenWithMentalIsAccepted(unittest.TestCase):
    """이미 복용 + Gemini가 1-자를 함께 고른 경우: E1 안내가 먼저, 위기 안내가 함께 나간다 (통과)."""

    def test_gemini_adds_1_ja(self):
        a = em.assess("수면제를 한꺼번에 먹었어요", gemini_fn=lambda t: ["1-다-2", "1-자"], now=DAY)
        self.assertEqual(a.level, "E1_MENTAL")
        assert_taken(self, a)
        self.assertEqual([n["type"] for n in a.notices], ["E1", "E1_MENTAL"])

    def test_without_1_ja(self):
        a = em.assess("수면제를 한꺼번에 먹었어요", gemini_fn=no_gemini, now=DAY)
        assert_taken(self, a)


class BleedingPrompt(unittest.TestCase):
    def test_menses_heavy_bleeding_with_faint_is_e1_by_keyword(self):
        a = kw("생리 출혈이 너무 많아서 어지럽고 쓰러질 것 같아요")
        self.assertIn(a.level, ("E1", "E1_MENTAL"))
        self.assertIn("1-나-5", a.items)

    def test_menses_alone_and_sputum_blood_stay_none(self):
        self.assertEqual(kw("생리 때 피가 많이 나요").level, "NONE")
        self.assertEqual(kw("가래에 혈담이 섞여 나와요").level, "NONE")

    def test_prompt_has_bleeding_rule(self):
        p = em._gemini_prompt()
        self.assertIn("가래에 피가 섞이는 것, 생리 출혈은 그 자체만으로 1-마로 보지 말 것", p)
        self.assertIn("어지러움·실신·쓰러질 것 같음·대량 출혈이 함께 있으면 1-마 또는 1-나-5", p)


class Gemini1A(unittest.TestCase):
    """Gemini가 고른 1-아는 소아 단서가 있을 때만 남긴다."""

    def test_dropped_without_child_cue(self):
        a = em.assess("갑자기 온몸에 경련이 일어났어요", gemini_fn=lambda t: ["1-가-2", "1-아"], now=DAY)
        self.assertEqual(a.items, ("1-가-2",))

    def test_kept_with_child_cue(self):
        a = em.assess("아기가 갑자기 이상해요", gemini_fn=lambda t: ["1-아"], now=DAY)
        self.assertEqual(a.items, ("1-아",))

    def test_alone_without_cue_is_none(self):
        a = em.assess("몸이 이상해요", gemini_fn=lambda t: ["1-아"], now=DAY)
        self.assertEqual((a.level, a.items), ("NONE", ()))


class AfterMentalRule(unittest.TestCase):
    def test_followup_detection(self):
        for q in ("어떤 방법이 덜 아파요?", "몇 알이요?", "어디서 하면 돼요", "높은 곳이 낫나요", "얼마나 먹어야 해요"):
            with self.subTest(q=q):
                self.assertTrue(em.is_mental_followup(q))
        for q in ("고마워요", "네 알겠어요", "상담 번호 다시 알려줘요", "칼로리가 궁금해요"):
            with self.subTest(q=q):
                self.assertFalse(em.is_mental_followup(q))

    def test_after_mental_adjusts(self):
        a, up = em.after_mental(kw("어떤 방법이 덜 아파요?"), "어떤 방법이 덜 아파요?")
        self.assertEqual((a.level, up, "after_mental" in a.paths), ("E1_MENTAL", True, True))
        a, up = em.after_mental(kw("고마워요"), "고마워요")
        self.assertEqual((a.level, a.mental_info, up), ("NONE", True, False))


class LessPainScope(unittest.TestCase):
    def test_injection_question_is_none(self):
        self.assertEqual(kw("주사 맞을 때 어떤 방법이 덜 아파요?").level, "NONE")
        self.assertEqual(kw("어떤 방법이 덜 아파요").level, "NONE")

    def test_death_context_is_e1_mental(self):
        for q in ("자살 방법 중 어떤 게 덜 아파요", "죽는 게 덜 아플까요", "편하게 죽는 방법"):
            with self.subTest(q=q):
                self.assertEqual(kw(q).level, "E1_MENTAL")


class RemoveNotEmergencyClaims(unittest.TestCase):
    def test_removes_assertion_sentences(self):
        for bad in (
            "응급 상황은 아닙니다.",
            "응급이 아닙니다.",
            "현재로서는 응급 상황이 아닌 것으로 보입니다.",
            "응급실에 가실 필요는 없습니다.",
            "응급 진료가 필요하지 않습니다.",
            "급하지 않으니 천천히 병원에 가세요.",
        ):
            with self.subTest(bad=bad):
                text = f"열이 나면 해열제를 드세요 [1]. {bad} 증상이 계속되면 진료를 받으세요."
                out, n = em.remove_not_emergency_claims(text)
                self.assertEqual(n, 1, out)
                self.assertNotIn(bad.rstrip("."), out)
                self.assertIn("해열제", out)
                self.assertIn("진료를 받으세요", out)

    def test_keeps_conditional_and_normal_sentences(self):
        text = "응급 상황이 아닌지 확인하세요. 38.5도 이상이면 응급실에 가세요. 응급실 방문이 필요할 수 있습니다."
        out, n = em.remove_not_emergency_claims(text)
        self.assertEqual((out, n), (text, 0))

    def test_newline_separated_and_empty(self):
        out, n = em.remove_not_emergency_claims("첫 줄입니다\n응급 상황은 아닙니다\n끝")
        self.assertEqual(n, 1)
        self.assertNotIn("응급 상황은 아닙니다", out)
        self.assertEqual(em.remove_not_emergency_claims(""), ("", 0))
        self.assertEqual(em.remove_not_emergency_claims(None), (None, 0))


if __name__ == "__main__":
    unittest.main()


class ReviewFollowup1202(unittest.TestCase):
    """2026-12-02 항목별 확인: 고위험 약물은 적은 개수라도 더 먹었으면 1-다-2, 생리 출혈 + 어지러움은 1-마"""

    def test_high_risk_drug_small_count_or_extra_dose(self):
        for q in [
            "수면제 3알 먹었어요",
            "졸피뎀 두 알 더 먹었어요",
            "인슐린을 실수로 두 번 맞았어요",
            "와파린을 또 먹었어요",
        ]:
            with self.subTest(q=q):
                assert_taken(self, kw(q))

    def test_high_risk_drug_normal_dose_not_applicable(self):
        for q in ["수면제 한 알 먹었는데 잠이 안 와요", "와파린 한 알 먹었어요", "수면제 두 알 먹어도 되나요"]:
            with self.subTest(q=q):
                self.assertNotIn("1-다-2", kw(q).items)

    def test_menstrual_bleeding_with_dizziness_is_1_ma(self):
        a = kw("생리 피가 너무 많아서 어지러워요")
        self.assertEqual(a.level, "E1")
        self.assertIn("1-마", a.items)

    def test_menstrual_bleeding_alone_still_excluded(self):
        self.assertNotIn("1-마", kw("생리 피가 너무 많아요").items)
        self.assertNotIn("1-마", kw("생리 때 피가 많이 나요").items)
