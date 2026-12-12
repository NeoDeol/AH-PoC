"""다른 언어 답변의 언어 검사·재생성 (평가 보완 2026-12-12). Gemini는 mock, data 폴더·API 키 없이 돌아간다."""

import sys
from pathlib import Path
from unittest import mock

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate  # noqa: E402
from multilang import guard  # noqa: E402

EXPANSION = "ko: 두통 치료\nen: headache treatment"
CHUNKS = [{"src": "wikidoc", "ds": "wiki", "c_id": f"w{i}", "text": f"자료 {i}", "score": 0.8} for i in range(5)]

ZH_OK = "偏头痛的治疗包括止痛药 [1]。"
ZH_OK_PAREN = "可以使用二甲双胍 (메트포르민 / metformin) 治疗 [1]。"
ZH_BAD_OUTSIDE = "可能是胃食道反流病 또는 역류성 식도염의 가능성이 있습니다 [1]。"
ZH_BAD_WORD = "为了预防骨절，建议补充维生素D [1]。"
ZH_BAD_WORSE = "그러나 일반적으로는 진료를 받아보시는 것이 좋습니다 [1]。"


def run_answer(replies, lang):
    """replies: 확장 다음에 돌려줄 답변들. → (answer() 결과, [(prompt, system)] 답변 호출들, 검사 정보)"""
    calls = []
    seq = iter([EXPANSION] + list(replies))

    def fake_call(prompt, system, **kw):
        calls.append((prompt, system))
        return next(seq)

    with mock.patch.object(generate, "_client", object()), \
            mock.patch.object(generate, "_call", fake_call), \
            mock.patch.object(generate, "_search_fn", lambda q, k=5, **kw: [dict(c) for c in CHUNKS]), \
            mock.patch.object(generate, "EXPAND_CACHE_TTL", 0), \
            mock.patch.object(generate, "_expand_cache", {}):
        generate.last_lang_check()  # 이전 테스트 흔적 지우기
        out = generate.answer("偏头痛怎么治疗？" if lang != "ko" else "두통 치료는?", lang=lang)
        info = generate.last_lang_check()
    return out, calls[1:], info


# --- 검사 규칙 (multilingual_final.md 실제 사례) -------------------------------------------------

@pytest.mark.parametrize("text,lang", [
    (ZH_OK, "zh"),
    (ZH_OK_PAREN, "zh"),
    ("胃食道逆流症 (위식도역류질환 / 비심장성 흉통) の可能性があります [1]。", "ja"),
    ("高血圧 (고혈압) の管理が大切です。", "ja"),
    ("HbA1c of 6.5% or higher (≥6.5%) suggests diabetes [1].", "en"),
])
def test_allowed_paren_annotation_passes(text, lang):
    assert guard.check(text, lang).ok


@pytest.mark.parametrize("text,lang,reason", [
    (ZH_BAD_OUTSIDE, "zh", "hangul_outside"),
    (ZH_BAD_WORD, "zh", "hangul_outside"),
    ("胸部作열감や산, 역류などの症状 [1]。", "ja", "hangul_outside"),
    ("A level of 6.5% 이상 suggests diabetes.", "en", "hangul_outside"),
    ("免疫疗法 (包括皮下免疫疗법和舌下免疫疗법) 有效 [1]。", "zh", "hangul_paren_mixed"),
    ("偏头痛 (편두통은 머리 한쪽이 욱신거리는 질환입니다) 很常见。", "zh", "hangul_paren_long"),
])
def test_disallowed_hangul_detected(text, lang, reason):
    c = guard.check(text, lang)
    assert not c.ok and reason in c.reasons and c.bad_hangul > 0


def test_language_mismatch_detected():
    c = guard.check("Migraine is treated with pain relievers [1].", "zh")
    assert "lang_mismatch" in c.reasons


def test_korean_never_checked():
    assert guard.check("두통은 흔한 증상입니다 [1].", "ko").ok
    assert guard.check("anything", None).ok


# --- answer() 경로 ---------------------------------------------------------------------------

def test_pass_without_retry():
    out, calls, info = run_answer([ZH_OK], "zh")
    assert out["answer"] == ZH_OK
    assert len(calls) == 1
    assert info["retried"] is False and info["used"] == "first"


def test_retry_then_pass_uses_same_sources_and_retry_note():
    out, calls, info = run_answer([ZH_BAD_OUTSIDE, ZH_OK], "zh")
    assert out["answer"] == ZH_OK
    assert len(calls) == 2
    (p1, s1), (p2, s2) = calls
    assert p1 == p2  # 같은 자료·같은 질문
    assert s2 == s1 + generate.LANG_RETRY_NOTE.format(lang_name=generate.multilang.prompt_name("zh"))
    assert generate.LANG_RETRY_NOTE not in s1  # 추가 지시는 재생성에만
    assert info["retried"] and info["used"] == "retry" and info["final"] == []
    assert out["sources"][0]["cited"]  # 인용 표시는 최종 답변 기준


def test_retry_still_fails_uses_fewer_hangul_and_logs_without_question(capsys):
    out, calls, info = run_answer([ZH_BAD_WORSE, ZH_BAD_WORD], "zh")
    assert len(calls) == 2  # 재생성은 1회만
    assert out["answer"] == ZH_BAD_WORD  # 한글 1자 < 처음 답변
    assert info["used"] == "retry" and info["final"]
    log = capsys.readouterr()
    text = log.out + log.err
    assert "재생성 후에도 실패" in text
    assert "偏头痛" not in text  # 사용자 입력 원문은 로그에 없음


def test_retry_still_fails_keeps_first_when_first_is_better():
    out, calls, info = run_answer([ZH_BAD_WORD, ZH_BAD_WORSE], "zh")
    assert out["answer"] == ZH_BAD_WORD and info["used"] == "first"


def test_retry_insufficient_keeps_first():
    out, calls, info = run_answer([ZH_BAD_WORD, generate.INSUFFICIENT], "zh")
    assert out["answer"] == ZH_BAD_WORD and not out["insufficient"]


def test_korean_answer_not_checked_and_prompt_unchanged():
    bad_looking = "두통은 흔합니다 [1]."
    out, calls, info = run_answer([bad_looking], "ko")
    assert out["answer"] == bad_looking
    assert len(calls) == 1
    assert calls[0][1] == generate.rag_system()  # 한국어 시스템 프롬프트 그대로 (추가 지시 없음)
    assert info is None  # 검사 자체를 하지 않음


def test_guard_off_matches_previous_behavior():
    with mock.patch.object(generate, "LANG_GUARD", False):
        out, calls, info = run_answer([ZH_BAD_OUTSIDE], "zh")
    assert out["answer"] == ZH_BAD_OUTSIDE and len(calls) == 1 and info is None


def test_retry_note_not_in_prompt_hash_constants():
    # 생성 프롬프트(SYS_*)는 바뀌지 않았다: 재생성 지시는 SYS_ 이름이 아니다
    sys_names = [n for n in dir(generate) if n.startswith("SYS_")]
    assert all("다시 쓰기" not in getattr(generate, n) for n in sys_names if isinstance(getattr(generate, n), str))
