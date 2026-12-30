"""직전 답변을 다른 언어로 보여 달라는 요청인지 알아낸다 ("한국어로 해석해줘", "Translate that into Korean"). Gemini 호출 없음.

    r = parse("이거 한국어로 해석해줘")      # Request(lang="ko", marked=True, strict=False)
    target(r, last_lang="ja", msg_lang="ko", ui_lang="ja")   # "ko"

메시지가 '언어 이름·번역 동사·지시어·조사·공손 표현'만으로 이루어져 있을 때만 요청으로 본다. 다른 낱말이 하나라도 있으면
의학 질문일 수 있으므로 요청이 아니다 ("혈액검사 결과 해석해줘", "두통을 일본어로 뭐라고 해?").
"""

import re
import unicodedata
from dataclasses import dataclass

MAX_CHARS = 80  # 공백·문장부호를 뺀 길이. 이보다 길면 요청으로 보지 않는다

_LANG = {
    "ko": "한국어|한국말|한글|우리말|korean|韩国语|韩语|韩文|韓國語|韓語|韓文|韓国語|ハングル",
    "en": "영어|영문|english|英语|英文|英語",
    "zh": "중국어|중국말|chinese|中文|汉语|漢語|中国話|中国語",
    "ja": "일본어|일본말|일어|japanese|日语|日語|日文|日本語",
}
_NAME = "|".join(_LANG.values())
# 목표 언어임을 알려 주는 조사·전치사가 붙은 언어 이름
_MARKED = re.compile(rf"(?P<a>{_NAME})(?:으로|로|に|で|へ)|(?:into|to|in|翻译成|翻譯成|译成|譯成|成|为|為|用)(?P<b>{_NAME})")

# 번역이라는 뜻뿐인 동사 / '해석'은 "풀이해 달라"는 뜻일 수도 있어 따로 본다
_TRANSLATE = "번역|통역|translated|translate|translation|翻译|翻譯|翻訳|译|譯|訳"
_WORDS = f"{_NAME}|{_TRANSLATE}|" + "|".join("""
해석 으로 로 에 를 을 은 는 도 의 가 이 그 저 이거 이것 그거 그것 저거 거 것 걸 위 위에 방금 아까 마지막 직전 이전 앞 바로 지금
답변 대답 답 내용 말 말씀 말한 글 문장 부분 전체 전부 모두 다 다시 또 한번 한번만 더 좀 제발 한 준 해준 하신 보낸
해 해서 하 줘 줘요 주 세요 줄 수 있어 있어요 있나요 있을까요 있니 래 래요 실 요 달라 부탁 드려요 드립니다 합니다 가능 할까요 한가요
해요 알려 말해 써 적어 바꿔 보여 설명 뭐 뭐야 뭐예요 무슨 뜻 이야 이에요 인가요 못 읽겠어 읽겠는데 모르겠어 모르겠는데 이해 안돼 안돼요 응 네 그럼 그러면
can could would you please pls plz this that it the your answer reply response message text last previous above to into in for me i want need a
give show say tell write again all whole and of version thanks now is what does mean
请 請 麻烦 麻煩 帮 幫 我 把 将 將 这 這 那 个 個 段 上面 刚才 剛才 刚刚 之前 的 回答 答案 内容 內容 话 話 文字 翻 成 为 為 用 一下 下 给 給 吧 吗 嗎
可以 能 不能 你 您 再 说 說 讲 講 回复 回覆 写 寫 告诉 告訴 全部 一遍 一次 谢谢 謝謝
この その これ それ 上 さっき 先ほど 今 の 前 返答 答え 文章 文 を は も に で へ と が し して した する します ください 下さい くれ くれる くれます ます か
もらえ もらえる お 願い いたします 致します もう一度 もう 一度 全て 言って 教えて 答えて 書いて 直して 変えて 見せて 説明 でき できる ほしい 欲しい です
""".split())
_WORD_RE = [re.compile(w) for w in sorted(set(_WORDS.split("|")), key=len, reverse=True)]


@dataclass(frozen=True)
class Request:
    lang: str | None  # 메시지에 나온 목표 언어 (없으면 None)
    marked: bool      # "한국어로"처럼 목표 언어임이 분명한지
    strict: bool      # '번역' 뜻의 동사가 있는지 ('해석'만 있으면 False)


def _lang_of(name):
    return next(code for code, p in _LANG.items() if re.fullmatch(p, name))


def _only_known_words(s):
    """s 전체를 _WORDS 로 빈틈없이 나눌 수 있는지"""
    reach = {0}
    for i in range(len(s)):
        if i in reach:
            reach.update(m.end() for m in (p.match(s, i) for p in _WORD_RE) if m)
    return len(s) in reach


def parse(message):
    """→ Request | None"""
    s = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", message or "").lower())
    if not s or len(s) > MAX_CHARS:
        return None
    marked = [m.group("a") or m.group("b") for m in _MARKED.finditer(s)]
    names = marked or re.findall(_NAME, s)
    strict = bool(re.search(_TRANSLATE, s))
    if not (marked or strict or "해석" in s) or not _only_known_words(s):
        return None
    return Request(_lang_of(names[-1]) if names else None, bool(marked), strict)


def target(req, last_lang, msg_lang, ui_lang=None):
    """옮길 언어. 번역 요청으로 보지 않는 것이 맞으면 None.
    - "한국어로 해석해줘": 그 언어.  "한국어 번역": 직전 답변의 언어가 아니면 그 언어
    - "해석해줘", "일본어 해석해줘"(직전 답변이 일본어): 메시지를 쓴 언어. 직전 답변과 같은 언어면 '번역'이라고 했을 때만 화면 언어,
      '해석'이면 내용을 풀어 달라는 뜻이므로 None"""
    if req.marked or (req.lang and req.lang != last_lang):
        return req.lang
    if msg_lang != last_lang:
        return msg_lang
    return ui_lang if req.strict and ui_lang and ui_lang != last_lang else None
