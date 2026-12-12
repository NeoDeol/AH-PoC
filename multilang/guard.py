"""다른 언어 답변의 언어 검사 (평가 보완, 2026-12-12).

한국어가 아닌 질문의 RAG 답변에만 쓴다 (generate.answer의 재생성 판단). 한국어 답변은 검사하지 않는다.

재생성 조건 (둘 중 하나라도 해당):
  1. 답변 언어가 요청 언어와 다름 — 괄호 안 병기를 뺀 본문으로 multilang.detect(본문, hint=요청 언어)
  2. 허용되지 않은 한글이 있음. 허용되는 한글은 괄호 안 원어 병기(약물명·수치·병명)뿐이다.
     - 괄호 밖 한글은 모두 허용하지 않는다.
     - 괄호 안은 "/ , 、 ;"로 나눈 항목마다 본다. 한글이 든 항목이 MAX_TERM_CHARS(15자)를 넘거나,
       같은 항목에 한자·가나와 한글이 섞여 있으면(낱말 안 한글 섞임, 예: "皮下免疫疗법") 허용하지 않는다.
     기준은 eval/results/multilingual_final.md의 실제 사례로 정했다:
       허용: "메트포르민", "위식도역류질환 / 비심장성 흉통", "고혈압", "흉부 작열감 / 산 역류" (짧은 원어 병기)
       불허: "또는 역류성 식도염의 가능성이 있습니다"(괄호 밖 문장), "骨절"·"胸部作열감"·"グルココルチ코이드"
             (괄호 밖 낱말 안 섞임), "包括皮下免疫疗법和舌下免疫疗법"(괄호 안 섞임), "이상"(괄호 밖 낱말)
     괄호 병기의 의미 범위(증상명 병기 금지 등)는 이 검사로 판단하지 않는다 (생성 프롬프트 규칙에 맡김).
"""

import re
from dataclasses import dataclass, field

from . import DEFAULT, detect, normalize

MAX_TERM_CHARS = 15  # 괄호 안 한글 병기 항목 하나의 최대 길이 (공백 포함)

_PAREN = re.compile(r"[（(]([^()（）]*)[)）]")
_HANGUL = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")  # 한글 음절·자모
_HAN_KANA = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff\u3040-\u309f\u30a0-\u30ff]")  # 한자·가나
_ITEM_SEP = re.compile(r"[/／,，、;；]")


@dataclass
class LangCheck:
    lang: str  # 요청 언어
    detected: str  # 본문 감지 언어
    bad_hangul: int  # 허용되지 않은 한글 글자 수
    reasons: list = field(default_factory=list)  # "lang_mismatch", "hangul_outside", "hangul_paren_long", "hangul_paren_mixed"

    @property
    def ok(self):
        return not self.reasons


def split_parens(text):
    """→ (괄호를 지운 본문, [괄호 안 내용, ...])"""
    inner = _PAREN.findall(text or "")
    body = _PAREN.sub(" ", text or "")
    return body, inner


def check(text, lang):
    """답변 text가 요청 언어 lang을 지키는지. 한국어(또는 None)면 항상 통과."""
    lang = normalize(lang) or DEFAULT
    if lang == DEFAULT:
        return LangCheck(lang, lang, 0, [])
    body, inner = split_parens(text)
    reasons = []
    detected = detect(body, hint=lang).lang
    if detected != lang:
        reasons.append("lang_mismatch")
    bad = len(_HANGUL.findall(body))
    if bad:
        reasons.append("hangul_outside")
    for part in inner:
        for item in _ITEM_SEP.split(part):
            item = item.strip()
            n = len(_HANGUL.findall(item))
            if not n:
                continue
            if _HAN_KANA.search(item):
                bad += n
                reasons.append("hangul_paren_mixed")
            elif len(item) > MAX_TERM_CHARS:
                bad += n
                reasons.append("hangul_paren_long")
    return LangCheck(lang, detected, bad, sorted(set(reasons), key=reasons.index))


def better(first, second):
    """재생성 뒤에도 둘 다 통과하지 못했을 때 쓸 답변: 허용되지 않은 한글이 적은 쪽.
    같으면 언어가 맞는 쪽, 그것도 같으면 처음 답변. → 0(처음) 또는 1(재생성)"""
    if second.bad_hangul != first.bad_hangul:
        return 0 if first.bad_hangul < second.bad_hangul else 1
    m1, m2 = first.detected == first.lang, second.detected == second.lang
    if m1 != m2:
        return 0 if m1 else 1
    return 0
