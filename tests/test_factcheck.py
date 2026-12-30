"""수치·약물명 원문 대조 (factcheck.py)와 generate.answer 연결. Gemini 호출 없음."""

import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import factcheck  # noqa: E402
import generate  # noqa: E402


def kinds(sentence, source, question=""):
    return factcheck.check(sentence, [source], question).kinds


# 원문에 있는 내용: 빼면 안 된다
@pytest.mark.parametrize("sentence,source", [
    ("공복혈당 126 mg/dL 이상이 기준입니다 [1].", "fasting plasma glucose ≥126 mg/dL"),
    ("하루 500mg을 복용한 연구입니다 [1].", "500 mg daily"),
    ("0.5 g을 투여했습니다 [1].", "500 mg was given"),
    ("38도 이상의 열이 납니다 [1].", "fever of 100.4°F or higher"),
    ("38℃ 이상입니다 [1].", "38도 이상"),
    ("7일 동안 지속됩니다 [1].", "lasts for 1 week"),
    ("3~5일 지속됩니다 [1].", "lasts 3-5 days"),
    ("3개월에서 6개월 걸립니다 [1].", "a 3- to 6-month course"),
    ("하루 2번 씻습니다 [1].", "wash twice daily"),
    ("환자 12,000명을 조사했습니다 [1].", "1만 2천 명을 대상으로"),
    ("제2형 당뇨병입니다 [1].", "type II diabetes"),
    ("HbA1c와 비타민 B12, COVID-19를 확인합니다 [1].", "blood test"),
    ("다음 3가지 원인이 있습니다 [1].", "causes include infection"),
    ("심하면 119에 연락하세요 [1].", "seek emergency care"),
    ("상담은 1577-0199로 하세요.", "counselling"),
    ("하루 1회 측정합니다 [1].", "measured daily"),
    ("24시간 안에 좋아집니다 [1].", "within a day"),
    ("7일 동안 복용합니다 [1].", "일주일 동안 복용"),
    ("혈압이 140/90 mmHg 이상입니다 [1].", "BP ≥140/90 mm Hg"),
    ("칼슘은 하루 800~1,000 mg입니다 [1].", "calcium 800-1000mg/day"),
    ("65세 이상입니다 [1].", "aged ≥65 years"),
    ("메트포르민이 쓰입니다 [1].", "Metformin is first-line"),
    ("타이레놀 성분입니다 [1].", "acetaminophen"),
    ("메틸프레드니솔론을 썼습니다 [1].", "methylprednisolone"),
    ("피타바스타틴을 썼습니다 [1].", "pitavastatin was used"),  # 사전에 없는 약, 언어가 다름 → 같은 계열이면 통과
    ("메트포르민이 쓰입니다 [1].", "met-\nformin"),
    ("血糖为126 mg/dL [1]。持续7天 [1]。", "126 mg/dL for 1 week"),
])
def test_supported(sentence, source):
    assert kinds(sentence, source) == ()


# 원문과 다른 내용: 빼야 한다
@pytest.mark.parametrize("sentence,source,kind", [
    ("공복혈당 140 mg/dL 이상이 기준입니다 [1].", "≥126 mg/dL", "number"),
    ("500 g을 투여했습니다 [1].", "500 mg was given", "number"),
    ("3주 지속됩니다 [1].", "lasts 3 days", "number"),
    ("39도 이상입니다 [1].", "100.4°F", "number"),
    ("환자의 30%에서 나타납니다 [1].", "some patients", "number"),
    ("이부프로펜을 씁니다 [1].", "acetaminophen is used", "drug"),
    ("오메프라졸을 씁니다 [1].", "esomeprazole", "drug"),
    ("피타바스타틴을 씁니다 [1].", "aspirin", "drug"),
    ("Take ibuprofen [1].", "acetaminophen", "drug"),
])
def test_unsupported(sentence, source, kind):
    assert kinds(sentence, source) == (kind,)


def test_compares_with_cited_source_only():
    src = ["성인 용량은 500 mg", "소아 용량은 250 mg"]
    assert factcheck.check("소아는 250 mg입니다 [2].", src).removed == 0
    assert factcheck.check("소아는 250 mg입니다 [1].", src).removed == 1
    assert factcheck.check("소아는 250 mg입니다.", src).removed == 0  # 인용이 없으면 전체와 대조


def test_user_values_can_be_repeated():
    assert kinds("말씀하신 135는 의료진에게 확인하세요.", "혈당 기준", "공복혈당이 135인데 괜찮나요?") == ()


def test_removes_only_bad_sentence_and_keeps_layout():
    text = "원인은 여러 가지입니다. [1]\n\n1. **발열**: 38도 이상입니다 [1]. 90%에서 나타납니다 [1].\n2. 45%는 저절로 낫습니다 [1].\n- 쉬세요."
    r = factcheck.check(text, ["38°C fever"])
    assert r.removed == 2
    assert r.text == "원인은 여러 가지입니다. [1]\n\n1. **발열**: 38도 이상입니다 [1].\n- 쉬세요."


def _answer(text, chunk="fasting glucose ≥126 mg/dL"):
    replies = iter(["ko: 당뇨병 진단\nen: diabetes diagnosis", text])
    with mock.patch.object(generate, "_client", object()), \
            mock.patch.object(generate, "_call", lambda *a, **k: next(replies)), \
            mock.patch.object(generate, "_search_fn", lambda q, k=5, **kw: [{"c_id": "1", "src": "ADA", "text": chunk, "score": 0.8}]), \
            mock.patch.object(generate, "_expand_cache", {}):
        return generate.answer("당뇨병 진단 기준은?")


def test_answer_drops_unsupported_sentence():
    out = _answer("기준은 126 mg/dL입니다 [1]. 메트포르민을 씁니다 [1].")
    assert out["answer"] == "기준은 126 mg/dL입니다 [1]."
    assert out["omitted"] == 1 and not out["insufficient"]


def test_answer_abstains_when_no_cited_sentence_left():
    out = _answer("기준은 140 mg/dL입니다 [1]. 진료를 받아 보세요.")
    assert out["insufficient"] and out["reason"] == "no_evidence"
    assert "140" not in out["answer"]


def test_switch_off():
    with mock.patch.object(generate, "FACT_CHECK", False):
        assert "140" in _answer("기준은 140 mg/dL입니다 [1].")["answer"]


def test_log_has_no_answer_text(capsys):
    _answer("기준은 126 mg/dL입니다 [1]. 비밀원문 메트포르민 [1].")
    out = capsys.readouterr().out
    assert "원문 대조: 1문장 제외 (drug)" in out and "비밀원문" not in out


def test_lab_rule_in_every_prompt():
    for kw in ({}, {"emergency": True}, {"lang_rule": "X"}):
        assert generate.SYS_LAB_RULE in generate.rag_system(**kw)
