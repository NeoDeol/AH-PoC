"""진료과 추천 이유의 언어 (마무리 작업 2026-12-12).
실제 백엔드에서 zh 이유가 "建议前往神经과就诊"처럼 한국어 진료과 이름을 섞었다 → 후처리로 그 언어 이름으로 바꾼다.
Gemini는 부르지 않는다 (가짜 키, generate_content 교체)."""

import importlib
import json
import os
from types import SimpleNamespace
from unittest import mock

import pytest


@pytest.fixture(scope="module")
def rd():
    with mock.patch.dict(os.environ, {"GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY") or "test-key"}):
        return importlib.import_module("backend.recommend_dept")


@pytest.mark.parametrize("lang,reason,want", [
    ("zh", "建议前往神经과就诊。", "建议前往神经科就诊。"),
    ("zh", "建议前往신경과就诊。", "建议前往神经内科就诊。"),  # 화면 진료과 이름(i18n departments)
    ("ja", "神経과の受診をおすすめします。", "神経科の受診をおすすめします。"),
    ("en", "Please visit 신경과 for evaluation.", "Please visit Neurology for evaluation."),
    ("ko", "신경과 진료를 권장합니다.", "신경과 진료를 권장합니다."),
    (None, "신경과 진료를 권장합니다.", "신경과 진료를 권장합니다."),
])
def test_localize_reason(rd, lang, reason, want):
    assert rd._localize_reason(reason, lang) == want


def test_longest_name_first(rd):
    # '정신건강의학과' 안의 '의학과'·'과'가 먼저 바뀌지 않아야 한다
    names = rd._dept_names("en")
    out = rd._localize_reason("정신건강의학과", "en")
    assert out == names["정신건강의학과"]


def test_recommend_dept_returns_localized_reason(rd):
    fake = SimpleNamespace(text=json.dumps({
        "departments": [{"department": "신경과", "reason": "建议前往神经과就诊。"}], "needs_emergency": False}))
    with mock.patch.object(rd.client.models, "generate_content", return_value=fake) as gc:
        out = rd.recommend_dept("我经常头痛", lang="zh")
    assert out["department"] == "신경과"  # 코드값은 한국어 그대로 (공공 API·화면 번역용)
    assert out["reason"] == "建议前往神经科就诊。"
    prompt = gc.call_args.kwargs["contents"]
    assert "한글을 한 글자도 섞지 마세요" in prompt


# Gemini가 언어 지시를 어기고 이유를 한국어로 쓴 경우 (실제 화면: "発열과 두통 증상이 있어 전반적인 内科적 진료와 …")
KO_REASON = "발열과 두통 증상이 있어 전반적인 내과적 진료와 진단이 필요합니다."
JA_REASON = "発熱と頭痛の症状があるため、内科での診察が必要です。"


def _run(rd, *replies, lang="ja"):
    replies = [r if isinstance(r, Exception) else SimpleNamespace(text=json.dumps(r, ensure_ascii=False)) for r in replies]
    with mock.patch.object(rd.client.models, "generate_content", side_effect=replies) as gc:
        return rd.recommend_dept("頭が痛くて熱があります", lang=lang), gc


def _first(reason):
    return {"departments": [{"department": "내과", "reason": reason}], "needs_emergency": False}


def test_wrong_language_reason_is_rewritten(rd):
    out, gc = _run(rd, _first(KO_REASON), [JA_REASON])
    assert out["reason"] == out["departments"][0]["reason"] == JA_REASON
    assert KO_REASON in gc.call_args.kwargs["contents"]  # 진료과 이름만 바뀐 문장이 아니라 원래 문장을 옮긴다


@pytest.mark.parametrize("second", [["発열과 内科적 진료"], [], RuntimeError("down")])
def test_reason_dropped_when_rewrite_fails(rd, second):
    out, _ = _run(rd, _first(KO_REASON), second)
    assert (out["department"], out["dept_code"], out["reason"]) == ("내과", "D001", "")


def test_no_extra_call_when_language_is_right(rd):
    assert _run(rd, _first(JA_REASON))[1].call_count == 1
    out, gc = _run(rd, _first(KO_REASON), lang=None)
    assert gc.call_count == 1 and out["reason"] == KO_REASON


def test_no_rewrite_when_out_of_time(rd):
    with mock.patch.object(rd, "REWRITE_DEADLINE", 0):
        out, gc = _run(rd, _first(KO_REASON))
    assert gc.call_count == 1 and out["reason"] == ""
