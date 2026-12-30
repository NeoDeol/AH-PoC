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
