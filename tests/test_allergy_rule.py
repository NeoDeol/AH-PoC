"""약물 알레르기 안전 규칙 테스트 (Gemini 호출 없음):  python -m unittest tests.test_allergy_rule -v

Gemini가 규칙을 실제로 지키는지는 여기서 알 수 없다 (Colab에서 확인). 여기서는 규칙이 프롬프트에 들어가는지와,
규칙대로 쓴 안전 안내가 원문 대조·보류 판정에서 지워지지 않는지를 본다.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generate  # noqa: E402

CHUNK = {"text": "단순 방광염에는 니트로푸란토인, TMP-SMX를 사용한다.", "score": 0.9, "c_id": "1", "src": "교과서"}


def answer(question, reply):
    with mock.patch.object(generate, "_client", object()), \
            mock.patch.object(generate, "_retrieve", return_value=([CHUNK], 0.9, ["q"])), \
            mock.patch.object(generate, "_call", return_value=reply) as call:
        return generate.answer(question), call.call_args.args[1]


class AllergyRule(unittest.TestCase):
    def test_rule_in_every_answer_prompt(self):
        for kw in ({}, {"emergency": True}, {"lang_rule": "X"}):
            p = generate.rag_system(**kw)
            self.assertIn("같은 계열의 약은 피해야 한다고 첫 문장에서", p)
            self.assertIn("선택지로 소개하지 않습니다", p)
            self.assertIn("의사나 약사에게 알레르기를 꼭", p)

    def test_warning_survives_factcheck(self):
        reply = ("설파제 과민 반응이 있다면 TMP-SMX 같은 설파제 계열 약은 피해야 합니다. "
                 "단순 방광염에는 니트로푸란토인을 사용할 수 있습니다 [1]. 약을 쓰기 전에 의사나 약사에게 알레르기를 꼭 알리세요.")
        r, system = answer("설파제 과민 반응이 있는데 방광염 약은 뭐가 있나요?", reply)
        self.assertEqual((r["insufficient"], r["omitted"], r["answer"]), (False, 0, reply))
        self.assertEqual(system, generate.rag_system())

    def test_warning_with_users_drug_name_survives(self):
        # 자료에 없는 약이라도 사용자가 말한 이름이면 남는다
        reply = "페니실린 알레르기가 있다면 페니실린 계열 약은 피해야 합니다. 약을 쓰기 전에 의사나 약사에게 알레르기를 꼭 알리세요."
        r, _ = answer("페니실린 알레르기가 있는데 편도염 약은 뭐가 있나요?", reply)
        self.assertEqual((r["insufficient"], r["answer"]), (False, reply))


if __name__ == "__main__":
    unittest.main()
