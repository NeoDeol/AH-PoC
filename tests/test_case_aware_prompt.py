"""증례 일반화 방지 (2026-12-12 최종 수정 1단계): 생성 프롬프트의 근거 유형 표시와 증례 규칙.
data 폴더·API 키 없이 돌아간다 (임시 라벨 파일과 가짜 청크만 쓴다)."""

import json
import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate  # noqa: E402
from backend import evidence as ev  # noqa: E402

OLD_SYS_RAG_TAIL = '9. 5문장 이내로 쉽게 답합니다.'


@pytest.fixture(autouse=True)
def _reset_labels():
    ev.load_case_labels(None)
    yield
    ev.load_case_labels(None)


def _chunks():
    return [
        {"src": "대한당뇨병학회", "ds": "guide", "c_id": "g1", "text": "가이드라인 본문"},
        {"src": "KJM", "ds": "esstl", "c_id": "100_1", "text": "증례 본문"},
        {"src": "KJM", "ds": "esstl", "c_id": "200_1", "text": "원저 본문"},
        {"src": "wikidoc", "ds": "wiki", "c_id": "w1", "text": "위키 본문"},
    ]


def _labels(tmp_path):
    p = tmp_path / "case_labels.json"
    p.write_text(json.dumps({"esstl/100_1": {"case": True, "by": "rule"}, "esstl/200_1": {"case": False, "by": "llm"}}),
                 encoding="utf-8")
    return str(p)


def test_header_shows_case_type_with_labels(tmp_path):
    ev.load_case_labels(_labels(tmp_path))
    text = generate._format_chunks(_chunks())
    assert "[1] (출처: 대한당뇨병학회 · 가이드라인)" in text
    assert "[2] (출처: KJM · 증례 보고)" in text
    assert "[3] (출처: KJM · 학술지 원저)" in text
    assert "[4] (출처: wikidoc · 위키)" in text


def test_header_without_label_file_marks_journals_non_case(tmp_path):
    # 라벨 파일이 없는 환경: 오류 없이 모든 학술지 문서를 비증례(학술지 원저)로 표시
    ev.load_case_labels(str(tmp_path / "없는파일.json"))
    text = generate._format_chunks(_chunks())
    assert "증례 보고" not in text
    assert "[2] (출처: KJM · 학술지 원저)" in text


def test_header_missing_fields_does_not_crash():
    text = generate._format_chunks([{"src": "KJM", "text": "ds·c_id 없음"}, {"text": "src도 없음"}])
    assert "[1] (출처: KJM · 학술지 원저)" in text
    assert "[2] (출처:  · 일반 의료정보)" in text


def test_fallback_when_backend_import_fails():
    with mock.patch.dict(sys.modules, {"backend.evidence": None}):  # import 실패 흉내
        assert generate._evidence_label({"src": "KJM"}) == "학술지 원저"
        assert generate._evidence_label({"src": "who"}) == "일반 의료정보"


def test_case_aware_off_restores_old_format(tmp_path):
    ev.load_case_labels(_labels(tmp_path))
    with mock.patch.object(generate, "CASE_AWARE", False):
        text = generate._format_chunks(_chunks())
        assert text.startswith("[1] (출처: 대한당뇨병학회)\n가이드라인 본문")
        assert "증례 보고" not in text
        assert generate.rag_system() == generate.SYS_RAG + generate.SYS_LAB_RULE


def test_mcq_prompt_keeps_old_format(tmp_path):
    ev.load_case_labels(_labels(tmp_path))
    assert "증례 보고" not in generate._format_chunks(_chunks(), 1000, with_type=False)


def test_other_rules_unchanged():
    # 기존 1~9번 규칙 문구는 그대로이고, 증례 규칙은 그 뒤에 따로 붙는다 (응급 규칙 10번·언어 규칙도 그대로)
    assert generate.SYS_RAG.rstrip().endswith(OLD_SYS_RAG_TAIL)
    assert "증례" not in generate.SYS_RAG
    sysp = generate.rag_system(emergency=True, lang_rule="X")
    assert sysp == generate.SYS_RAG + generate.SYS_CASE_RULE + generate.SYS_LAB_RULE + generate.SYS_EMERGENCY_RULE + "X"
    assert generate.SYS_EMERGENCY_RULE.strip().startswith("10.")
    for phrase in ("사례가 보고되었습니다", "일반적인 경향, 빈도, 원인", "일반적인 근거가 부족하다"):
        assert phrase in generate.SYS_CASE_RULE


def test_answer_sends_typed_header_and_case_rule(tmp_path):
    ev.load_case_labels(_labels(tmp_path))
    calls = []

    def fake_call(prompt, system, **kw):
        calls.append((prompt, system))
        return "ko: 무릎 부종\nen: knee swelling" if len(calls) == 1 else "무릎 부종 사례가 보고되었습니다 [2]."

    with mock.patch.object(generate, "_client", object()), \
            mock.patch.object(generate, "_call", fake_call), \
            mock.patch.object(generate, "_search_fn", lambda q, k=5, **kw: [dict(c, score=0.8) for c in _chunks()]), \
            mock.patch.object(generate, "EXPAND_CACHE_TTL", 0), \
            mock.patch.object(generate, "_expand_cache", {}):
        out = generate.answer("무릎이 부어요")
    prompt, system = calls[-1]
    assert "(출처: KJM · 증례 보고)" in prompt
    assert system == generate.SYS_RAG + generate.SYS_CASE_RULE + generate.SYS_LAB_RULE
    assert not out["insufficient"]
