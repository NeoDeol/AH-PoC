"""진료 준비 카드·이어서 물어볼 질문이 함께 쓰는 Gemini JSON 호출과 문장 검사."""

import json
import re

import factcheck
import generate
import multilang
from multilang import guard

from . import emergency

_KANA = re.compile(r"[\u3040-\u30fa\u30fc-\u30ff]")
_HANGUL = re.compile(r"[가-힣]")

# 글자로 적은 수 → 숫자. "사흘 전"·"three days"를 "3일 전"으로 적어도 맞는 수로 본다
_WORDS = {
    1: r"하루|어제|일주일|한\s?(?:시간|달|주|번|살|개|알|정|차례)|\b(?:one|once|an?\s(?:day|week|month|year|hour)|yesterday)\b|昨[天日]|きのう",
    2: r"이틀|그저께|그제|두\s?(?:시간|달|주|번|살|개|알|정|차례)|\b(?:two|twice|couple)\b|两|兩|前天|一昨日|おととい",
    3: r"사흘|세\s?(?:시간|달|주|번|살|개|알|정|차례)|\bthree\b",
    4: r"나흘|네\s?(?:시간|달|주|번|살|개|알|정|차례)|\bfour\b",
    5: r"닷새|다섯|\bfive\b",
    6: r"엿새|여섯|\bsix\b",
    7: r"이레|일곱|일주일|\bseven\b|\ba week\b",
    8: r"여덟|\beight\b",
    9: r"아홉|\bnine\b",
    10: r"열흘|\bten\b",
    15: r"보름",
}
_KANJI = {c: i for i, c in enumerate("一二三四五六七八九十", 1)}


def spoken(text):
    """사용자 말 + 글자로 적은 수를 숫자로 푼 것 (수치 대조용)."""
    nums = [n for n, p in _WORDS.items() if re.search(p, text, re.I)] + [n for c, n in _KANJI.items() if c in text]
    return " ".join([text, *map(str, nums)])


def call(prompt, system, retries):
    """→ dict. JSON 객체가 아니면 ValueError"""
    raw = generate._call(prompt, system, retries=retries, json_mode=True)
    try:
        out = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
    except ValueError:
        out = None
    if not isinstance(out, dict):
        raise ValueError("응답 형식이 다름")
    return out


def rows(out, key):
    v = out.get(key)
    return v if isinstance(v, list) else []


def clean(value, max_chars):
    """한 줄 문장으로 정리한다. 문자열이 아니거나 비었거나 너무 길면 ''"""
    s = re.sub(r"\s+", " ", value).strip() if isinstance(value, str) else ""
    return s if len(s) <= max_chars else ""


def lang_ok(text, lang):
    if lang != multilang.DEFAULT:
        return guard.check(text, lang).ok
    return bool(_HANGUL.search(text)) and not _KANA.search(text)


def grounded(text, source):
    """source에 없는 수치·약물명이나 "응급이 아니다" 단정이 없는가."""
    return not factcheck.check(text, [source]).removed and not emergency.remove_not_emergency_claims(text)[1]
