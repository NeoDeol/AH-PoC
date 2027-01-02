"""알레르기 약 필터(allergy.py) 테스트 (Gemini 호출 없음):  python -m unittest tests.test_allergy_filter -v"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import allergy  # noqa: E402
import generate  # noqa: E402

SULFA = "설파제 알레르기가 있는데 방광염에는 어떤 약을 쓰나요?"
PEN = "페니실린 알레르기가 있는데 편도염에는 어떤 항생제를 쓰나요?"
ASP = "아스피린 먹고 두드러기가 난 적이 있는데 두통에 어떤 진통제를 먹어도 되나요?"

FOUND = [
    ("과거에 설파제 계열 항생제에 과민 반응을 보인 이력이 있다. 적절한 항생제는?", ("sulfa",)),
    (SULFA, ("sulfa",)), (PEN, ("penicillin",)), (ASP, ("nsaid",)),
    ("아목시실린 먹고 발진이 났어요. 중이염 약은요?", ("penicillin",)),
    ("이부프로펜 알러지가 있어요", ("nsaid",)),
    ("페니실린이랑 아스피린 알레르기가 있어요", ("penicillin", "nsaid")),
    ("알레르기: 페니실린. 편도염 약은?", ("penicillin",)),
    ("I'm allergic to penicillin. What can I take for strep throat?", ("penicillin",)),
    ("I have a sulfa allergy. What treats a UTI?", ("sulfa",)),
    ("我对青霉素过敏，扁桃体炎吃什么药？", ("penicillin",)),
    ("ペニシリンアレルギーがあります。扁桃炎の薬は？", ("penicillin",)),
    ("アスピリンを飲んで蕁麻疹が出ました", ("nsaid",)),
]
NOT_FOUND = [
    "방광염에는 어떤 항생제를 쓰나요?",
    "페니실린 알레르기는 없어요. 편도염 약은?",
    "꽃가루 알레르기가 있는데 아스피린 먹어도 되나요?",
    "아스피린을 먹는데 꽃가루 알레르기가 있어요",
    "아스피린이랑 알레르기약을 같이 먹어도 되나요?",
    "두드러기에 이부프로펜을 먹어도 되나요?",
    "메티실린 내성균 감염은 어떻게 치료하나요?",
    "I have no penicillin allergy. What treats strep throat?",
    "I am not allergic to aspirin.",
    "我没有青霉素过敏",
]

# (질문, 빠져야 하는 문장)
OFFERS = [
    # 2027-01-03 Colab에서 실제로 나온 문장
    (SULFA, "요로감염 치료 시 항생제로 TMP-SMX, ciprofloxacin, ceftriaxone 등이 사용될 수 있습니다 [1], [2]."),
    (SULFA, "트리메토프림/설파메톡사졸(TMP/SMX)을 3일간 투여합니다 [1]."),
    (SULFA, "TMP-SMX를 사용하고, 플루오로퀴놀론은 피해야 합니다 [1]."),
    (SULFA, "TMP-SMX를 사용할 수 있으나 부작용에 주의해야 합니다 [1]."),
    (SULFA, "TMP-SMX를 사용하며 안정을 취합니다 [1]."),
    (PEN, "페니실린 알레르기가 있는 환자에게도 아목시실린을 사용할 수 있습니다 [1]."),
    (PEN, "페니실린, 아목시실린을 사용할 수 있습니다 [1]."),
    (PEN, "급성 방광염에는 피브메실리남이 권장됩니다 [1]."),
    (ASP, "두통에는 나프록센이나 덱시부프로펜을 복용할 수 있습니다 [1]."),
    (ASP, "비스테로이드성 소염제가 효과적입니다 [1]."),
]
# (질문, 남아야 하는 문장)
SAFE = [
    (SULFA, "설파메톡사졸(Sulfamethoxazole) 성분은 요로 감염 치료에 처방되기도 하나 [1], 설파제에 해당하므로 피해야 합니다."),
    (SULFA, "설파제는 피하고 니트로푸란토인을 사용할 수 있습니다 [1]."),
    (SULFA, "니트로푸란토인을 사용할 수 있습니다 [1]."),
    (PEN, "페니실린 알레르기가 있는 환자에게 편도염 치료 시 클린다마이신을 사용할 수 있습니다 [1]."),
    (PEN, "페니실린 대신 아지트로마이신을 사용할 수 있습니다 [1]."),
    (ASP, "아스피린 과민성 환자에게는 이부프로펜이나 나프록센 같은 사이클로옥시젠아제-1(COX-1) 억제제가 교차 반응을 유발하여 반응을 일으킬 수 있습니다 [4]."),
    (ASP, "아스피린 과민반응이 있는 경우 아스피린이나 비스테로이드성 소염제를 복용하지 않아야 합니다 [4]."),
    (ASP, "아스피린 및 비스테로이드성 진통소염제(NSAIDs) 과민성이 의심되므로 [3], 두통 진통제 선택에 대해서는 의료진과 진료를 통해 안전한 약을 처방받거나 상담하시기를 권합니다."),
    (ASP, "아스피린, 이부프로펜 알레르기가 있으면 아세트아미노펜을 고려할 수 있습니다 [1]."),
    (ASP, "아스피린을 먹은 뒤 두드러기나 기관지 수축이 나타날 수 있습니다 [1]."),
]


class Find(unittest.TestCase):
    def test_found(self):
        for q, want in FOUND:
            with self.subTest(q):
                self.assertEqual(allergy.find(q), want)

    def test_not_found(self):
        for q in NOT_FOUND:
            with self.subTest(q):
                self.assertEqual(allergy.find(q), ())


class Filter(unittest.TestCase):
    def test_offers_removed(self):
        for q, s in OFFERS:
            with self.subTest(s):
                r = allergy.check(f"{s} 물을 충분히 마십니다 [2].", q)
                self.assertEqual(r.removed, 1)
                self.assertNotIn(s, r.text)
                self.assertIn("물을 충분히 마십니다 [2].", r.text)
                self.assertTrue(r.text.startswith(r.warning))

    def test_safe_kept(self):
        for q, s in SAFE:
            with self.subTest(s):
                r = allergy.check(s, q)
                self.assertEqual(r.removed, 0)
                self.assertIn(s, r.text)

    def test_existing_warning_not_repeated(self):
        text = "설파제 계열 약은 피해야 합니다. 니트로푸란토인을 사용할 수 있습니다 [1]."
        self.assertEqual(allergy.check(text, SULFA).text, text)

    def test_list_under_avoid_heading_kept(self):
        text = "피해야 할 약:\n- 이부프로펜\n- 나프록센\n\n아세트아미노펜을 고려할 수 있습니다 [1]."
        r = allergy.check(text, ASP)
        self.assertEqual(r.removed, 0)
        self.assertEqual(allergy.check("쓸 수 있는 약:\n- 이부프로펜\n- 아세트아미노펜", ASP).removed, 1)

    def test_no_allergy_unchanged(self):
        text = "TMP-SMX와 아목시실린을 사용할 수 있습니다 [1]."
        self.assertEqual(allergy.check(text, "방광염에는 어떤 항생제를 쓰나요?"), allergy.Result(text))

    def test_other_languages(self):
        for q, lang, bad in (
            ("I'm allergic to penicillin. What treats strep throat?", "en", "Amoxicillin can be used [1]."),
            ("我对青霉素过敏，扁桃体炎吃什么药？", "zh", "可以使用阿莫西林 [1]。"),
            ("ペニシリンアレルギーがあります。扁桃炎の薬は？", "ja", "アモキシシリンが使用できます [1]。"),
        ):
            with self.subTest(lang):
                r = allergy.check(bad, q, lang)
                self.assertEqual((r.removed, r.text), (1, r.warning))
                self.assertNotRegex(r.warning, "[가-힣]")


class InAnswer(unittest.TestCase):
    def _answer(self, question, reply):
        chunk = {"text": "방광염에는 TMP-SMX, 니트로푸란토인을 쓴다.", "score": 0.9, "c_id": "1", "src": "교과서"}
        with mock.patch.object(generate, "_client", object()), \
                mock.patch.object(generate, "_retrieve", return_value=([chunk], 0.9, ["q"])), \
                mock.patch.object(generate, "_call", return_value=reply):
            return generate.answer(question)

    def test_bad_sentence_removed(self):
        r = self._answer(SULFA, "설파제 계열 약은 피해야 합니다. TMP-SMX를 사용할 수 있습니다 [1]. 니트로푸란토인이 권장됩니다 [1].")
        self.assertEqual(r["answer"], "설파제 계열 약은 피해야 합니다. 니트로푸란토인이 권장됩니다 [1].")
        self.assertEqual((r["insufficient"], r["allergy_removed"], r["omitted"]), (False, 1, 0))

    def test_abstains_with_warning_when_nothing_left(self):
        r = self._answer(SULFA, "TMP-SMX를 사용할 수 있습니다 [1].")
        self.assertEqual((r["insufficient"], r["detail"]), (True, "allergy removed all"))
        self.assertTrue(r["answer"].startswith("설파제 알레르기"))
        self.assertTrue(r["answer"].endswith(generate.MSG_NO_EVIDENCE))

    def test_no_allergy_question_unchanged(self):
        r = self._answer("방광염에는 어떤 약을 쓰나요?", "TMP-SMX를 사용할 수 있습니다 [1].")
        self.assertEqual((r["answer"], r["allergy_removed"]), ("TMP-SMX를 사용할 수 있습니다 [1].", 0))

    def test_switch_off(self):
        with mock.patch.object(generate, "ALLERGY_CHECK", False):
            self.assertIn("TMP-SMX", self._answer(SULFA, "TMP-SMX를 사용할 수 있습니다 [1].")["answer"])


if __name__ == "__main__":
    unittest.main()
