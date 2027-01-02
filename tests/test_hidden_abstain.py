"""숨은 보류 감지와 답변 프롬프트 규칙 3 테스트 (Gemini 호출 없음):  python -m unittest tests.test_hidden_abstain -v"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generate  # noqa: E402

# 평가(2027-01-03)에서 정상 답변으로 잘못 처리된 답
HIDDEN = [
    "제공된 자료에서 질문하신 환자의 급성 간부전 원인에 대해 직접 언급된 내용은 확인할 수 없습니다 [1-10].",
    "제공된 자료에서 해당 질문에 직접적으로 답할 수 있는 내용을 확인할 수 없습니다.",
    "제공된 자료에서 소아 감염성 장염의 초기 치료에 관한 내용을 확인할 수 없습니다 [1], [2], [3], [4], [5].",
    "제공된 자료에는 이 수술에 대한 설명이 없습니다 [1, 2]. 정확한 진단을 위해 의료진의 진료를 받으시기 바랍니다.",
]
# 일부라도 답했거나 연구 결과를 말한 답: 보류가 아니다
ANSWERED = [
    "제공된 자료에서 검사의 구체적인 명칭은 확인할 수 없습니다. 다만, NF1 유전자 변이는 염기서열 분석으로 확인할 수 있습니다 [6].",
    "담석증일 수 있습니다 [5]. 제공된 자료에서 수술 시기는 확인할 수 없습니다.",
    "자료에서 원인은 바이러스로 설명되지만 치료는 확인할 수 없습니다 [1].",
    "자료에 따르면 두 약의 효과 차이는 확인되지 않았습니다 [2].",
    "제공된 자료에서 비타민 C의 감기 예방 효과는 확인되지 않습니다 [2].",
    "제공된 자료에서 원인을 확인할 수 없습니다 [1]. 호흡곤란이 있으면 즉시 119나 응급실을 이용하세요.",
    "",
]


class HiddenAbstain(unittest.TestCase):
    def test_hidden(self):
        for t in HIDDEN:
            with self.subTest(t):
                self.assertTrue(generate.is_insufficient(t))

    def test_answered(self):
        for t in ANSWERED:
            with self.subTest(t):
                self.assertFalse(generate.is_insufficient(t))

    def _answer(self, reply):
        chunk = {"text": "담석증은 담낭절제술로 치료한다.", "score": 0.9, "c_id": "1", "src": "교과서"}
        with mock.patch.object(generate, "_client", object()), \
                mock.patch.object(generate, "_retrieve", return_value=([chunk], 0.9, ["q"])), \
                mock.patch.object(generate, "_call", return_value=reply):
            return generate.answer("담석증 치료는?")

    def test_answer_abstains(self):
        r = self._answer(HIDDEN[0])
        self.assertEqual((r["insufficient"], r["reason"], r["detail"]), (True, "no_evidence", "gemini insufficient"))
        self.assertEqual(r["answer"], generate.MSG_NO_EVIDENCE)

    def test_factcheck_leaves_only_no_answer(self):
        r = self._answer("용량은 999mg입니다 [1]. 제공된 자료에서 수술 시기는 확인할 수 없습니다 [1].")
        self.assertEqual((r["insufficient"], r["detail"]), (True, "factcheck removed all"))

    def test_normal_answer_kept(self):
        r = self._answer("담낭절제술로 치료합니다 [1].")
        self.assertFalse(r["insufficient"])


class PromptRules(unittest.TestCase):
    def test_answer_first_without_losing_safety_rules(self):
        p = generate.SYS_RAG
        self.assertIn("첫 문장에서 그 답부터", p)
        self.assertIn("마지막에 한 번만", p)
        self.assertIn("자료에 없는 내용은 추측하지 않습니다", p)
        self.assertIn("특정 병으로 단정하지 않습니다", p)
        self.assertIn(f'정확히 "{generate.INSUFFICIENT}"', p)
        self.assertNotIn("가장 의심되는", p)


if __name__ == "__main__":
    unittest.main()
