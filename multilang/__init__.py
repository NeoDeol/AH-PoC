"""AH-PoC 다국어 공용 모듈: 지원 언어 설정, 질문 언어 감지, 고정 문구.

    import multilang
    multilang.SUPPORTED          # ("ko", "en", "zh", "ja")  ← multilang/languages.json 한 곳에서 관리
    multilang.detect("頭痛がします").lang       # "ja"
    multilang.detect("头痛", hint="ja").lang    # 한자만 있고 판별 단서가 약하면 화면 언어(hint)를 따른다
    multilang.msg("answer.no_evidence", "en")  # 고정 문구 (없는 언어는 한국어로)

언어 감지 규칙 (외부 패키지 없음, 문자 종류로 판단)
    1. 가나(ひらがな·カタカナ)가 있으면 ja.  (중국어는 가나를 쓰지 않는다)
    2. 한글이 있으면 ko. 단 영어 글자가 한글보다 훨씬 많으면(한글 1자 ≈ 라틴 3자로 환산) en.
       예) "MRI 결과에서 lesion이 보인대요" → ko,  "What does 감기 mean?" → en
    3. 한자만 있으면 zh / ja 를 글자로 가른다.
       - 간체 전용 글자(药, 头, 发, 吗 …) → zh
       - 일본 신자체 전용 글자(薬, 発, 気, 歳 …) → ja
       - 단서가 없거나 약하면(예: "頭痛", "腹痛") 화면 언어(hint)가 zh/ja 이면 그것을, 아니면 번체·일본 공용 글자
         (頭, 熱 …)가 있으면 ja, 그것도 없으면 zh.
    4. 라틴 문자만 있으면 en.  5. 글자가 없으면(숫자·이모지만) hint 또는 기본 언어.

    감지 결과는 "답변·안내 문구의 언어"를 정하는 데만 쓴다. 응급 판정은 언어 감지와 무관하게
    모든 언어의 키워드 사전을 함께 돌린다 (backend/emergency_i18n.py).
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

_DIR = Path(__file__).resolve().parent

with open(_DIR / "languages.json", encoding="utf-8") as _f:
    _CONF = json.load(_f)

LANGUAGES = {d["code"]: d for d in _CONF["languages"]}
SUPPORTED = tuple(LANGUAGES)
DEFAULT = _CONF["default"]
DOC_LANGS = tuple(c for c, d in LANGUAGES.items() if d.get("doc_source"))  # 원천 문서 언어 (ko, en)
BM25_LANGS = tuple(c for c, d in LANGUAGES.items() if d.get("bm25"))  # BM25 토크나이저가 다루는 언어

with open(_DIR / "messages.json", encoding="utf-8") as _f:
    MESSAGES = {k: v for k, v in json.load(_f).items() if not k.startswith("_")}


def normalize(code):
    """브라우저·요청의 언어 코드 → 지원 언어 코드 | None.
    "en-US" → en, "zh-CN"·"zh-Hans"·"zh-TW" → zh (간체만 지원하지만 중국어 사용자에게는 한국어보다 가깝다), "ja-JP" → ja."""
    if not code or not isinstance(code, str):
        return None
    base = code.strip().lower().replace("_", "-").split("-")[0]
    return base if base in LANGUAGES else None


def prompt_name(lang):
    """프롬프트에 넣을 언어 이름 (예: "일본어(日本語)")."""
    return LANGUAGES.get(lang, LANGUAGES[DEFAULT])["prompt_name"]


def msg(key, lang=None):
    """고정 문구. 해당 언어 번역이 없으면 기본 언어(한국어) 문구."""
    entry = MESSAGES[key]
    return entry.get(normalize(lang) or DEFAULT) or entry[DEFAULT]


# ---------------------------------------------------------------------------
# 언어 감지
# ---------------------------------------------------------------------------
_HANGUL = re.compile(r"[가-힣ᄀ-ᇿ㄰-㆏]")
_KANA = re.compile(r"[぀-ゟ゠-ヿㇰ-ㇿｦ-ﾟ]")
_HAN = re.compile(r"[一-鿿㐀-䶿豈-﫿]")
_LATIN = re.compile(r"[A-Za-z]")

# 간체 전용 (일본어 표준 표기에서 쓰지 않는 간체자, 중국어 구어 허사)
ZH_ONLY = frozenset(
    "药头发烧疗吗么这们说应该还过对时为个吃喝疼脑肠肾脏肤剂针输验检诊压细呢吧啊怎样哪谁开关问题难觉泻咙晕呕胀闷"
    "视听话请帮给儿岁怀经伤处车祸杀你她很哦嗯现实气热产妇肿两几摔烫痒"
)
# 일본 신자체 전용 (간체·번체 어느 쪽과도 다른 글자)
JA_ONLY = frozenset(
    "薬発焼気歳応対脳臓剤検験圧様児経処関覚円図広楽売読続戦単価険拡帰黒痩鉄駅実済変歯齢塩両県労働払仮権悪伝転軽営栄桜窓辺巻乗亜悩繊産"
)
# 번체·일본 공용 (간체가 아니다). 단서가 없을 때만 약한 ja 단서로 쓴다
TRAD_JA_SHARED = frozenset("頭熱腫嘔療時為過個腸腎膚針輸診細問題難視話請給傷車殺婦幾暈瀉")
# 번체 전용 (일본어도 간체도 아닌 글자) → 번체 중국어 사용자는 zh 로 본다
TRAD_ONLY = frozenset("說對腦臟劑檢驗壓樣兒經處關覺氣發燒藥歲應圖廣樂賣讀續戰單價險擴歸鐵驛實濟變齒齡鹽兩")

_KO_PER_LATIN = 3  # 한글 한 글자를 라틴 글자 몇 개로 칠지 (정보량 환산)
# 한국어 사용자는 영어 의학 용어를 섞어 쓴다 ("COVID-19 vaccine 부작용", "metformin 500mg 먹어도 되나요?").
# 한글+라틴 혼합은 라틴이 한글 환산량의 2배(= 한글 글자 수 × 6)를 넘을 때만 영어로 본다.
# 화면 언어가 en이면 그 절반(× 3)부터 영어로 본다. 문장이 한국어 서술어로 끝나면 항상 한국어.
_EN_OVER_KO = 2
_KO_ENDING = re.compile(r"[가-힣](요|다|까|니|죠|나|래|지|세요|해)\s*[?？.!。~]*\s*$")


@dataclass(frozen=True)
class Detection:
    lang: str
    confident: bool
    reason: str


def detect(text, hint=None):
    """질문 언어 감지 → Detection(lang, confident, reason). hint: 화면 언어(프론트가 보냄)."""
    hint = normalize(hint)
    text = text or ""
    n_kana = len(_KANA.findall(text))
    n_hangul = len(_HANGUL.findall(text))
    n_han = len(_HAN.findall(text))
    n_latin = len(_LATIN.findall(text))

    if n_kana:
        return Detection("ja", True, "kana")
    if n_hangul:
        if n_latin <= n_hangul * _KO_PER_LATIN or _KO_ENDING.search(text):
            return Detection("ko", True, "hangul")
        if hint == "en" or n_latin > n_hangul * _KO_PER_LATIN * _EN_OVER_KO:
            return Detection("en", False, "latin>hangul")
        return Detection("ko", False, "hangul+latin")
    if n_han:
        return _han_only(text, hint, n_latin)
    if n_latin:
        return Detection("en", True, "latin")
    return Detection(hint or DEFAULT, False, "no-letters")


def _han_only(text, hint, n_latin):
    zh = sum(c in ZH_ONLY or c in TRAD_ONLY for c in text)
    ja = sum(c in JA_ONLY for c in text)
    if zh > ja:
        return Detection("zh", zh >= 2 or ja == 0, "simplified/traditional-only")
    if ja > zh:
        return Detection("ja", ja >= 2 or zh == 0, "shinjitai-only")
    # 단서 없음 (동점): 화면 언어 → 번체·일본 공용 글자 → zh
    if hint in ("zh", "ja"):
        return Detection(hint, False, "han-ambiguous:hint")
    if any(c in TRAD_JA_SHARED for c in text):
        return Detection("ja", False, "han-ambiguous:trad/ja-form")
    return Detection("zh", False, "han-ambiguous:default-zh")
