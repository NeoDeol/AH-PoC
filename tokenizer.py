"""
AH-PoC  BM25용 의학 문서 토크나이저 (한국어 형태소 + 영어 어간)

색인과 질의는 반드시 같은 MedTokenizer를 쓴다 (search.py가 그렇게 연결함).

처리 방식 — 문서 단위가 아니라 문자 구간 단위로 나눈다
    라틴 구간 (영문·숫자): 약어·수치 패턴은 통째로 보존 (HbA1c, mg/dL, COVID-19, 1.5, COPD)
                          나머지 영단어는 소문자 → 영어 불용어 제거 → PyStemmer 어간
    한글 구간: kiwipiepy 형태소 분석. 체언·어근(NNG/NNP/NR/XR/SH)만 남기고 조사·어미 제거
               with_predicates=True 이면 동사·형용사(VV/VA)도 원형 "어간+다"로 남긴다
               (예: "아프고", "아파요" → "아프다"). 증상 표현이 형용사인 경우가 많아서 기본값 True

주의
    - bm25s.tokenize 의 기본 정규식(\\b\\w\\w+\\b)은 1글자 토큰을 버린다 → "열", "배", "눈" 같은
      1음절 의학 명사가 사라지므로 쓰지 않는다. 결과 토큰을 bm25s.BM25.index((ids, vocab))로 직접 넘긴다.
    - 문자 n-gram은 쓰지 않는다.
    - 토크나이저 규칙을 바꾸면 VERSION을 올린다 (BM25 캐시 경로에 붙어 옛 캐시와 섞이지 않게 함).
"""

import re

VERSION = "k1"

KO_KEEP = {"NNG", "NNP", "NR", "XR", "SH"}
# kiwi는 불규칙 활용에 "VA-I", "VV-R" 같은 태그를 쓴다 → 앞 두 글자로 판단
KO_PRED = ("VV", "VA")

_LATIN_RE = re.compile(r"[A-Za-z0-9]+(?:[\-/.][A-Za-z0-9]+)*")
_HANGUL_RE = re.compile(r"[가-힣]")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_SPLIT_RE = re.compile(r"[\-/.]")


class MedTokenizer:
    def __init__(self, with_predicates=True, num_workers=None, userdict=None):
        """
        with_predicates : 동사·형용사 원형 포함 여부 (dev에서 비교)
        num_workers     : kiwi 병렬 스레드 수 (None = CPU 코어 수, 0/1 = 단일 스레드)
        userdict        : 사용자 사전 TSV 경로 (단어<TAB>품사<TAB>점수), 없으면 None
        """
        from kiwipiepy import Kiwi
        import Stemmer

        try:
            from bm25s.stopwords import STOPWORDS_EN
        except Exception:  # bm25s가 없어도 토크나이저는 동작하게
            STOPWORDS_EN = ()
        self.with_predicates = with_predicates
        if num_workers is None:
            import os
            num_workers = os.cpu_count() or 1
        self.parallel = num_workers > 1
        self.kiwi = Kiwi(num_workers=num_workers if self.parallel else 0)
        self.userdict = userdict
        self.n_userwords = 0
        if userdict:
            self.n_userwords = self._load_userdict(userdict)
        self.stem = Stemmer.Stemmer("english").stemWord
        self.stop = set(STOPWORDS_EN)
        self._latin_cache = {}

    @property
    def version(self):
        v = VERSION + ("v" if self.with_predicates else "n")
        return v + ("d" if self.userdict else "")

    def _load_userdict(self, path):
        n = 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if not parts or not parts[0] or parts[0].startswith("#"):
                    continue
                tag = parts[1] if len(parts) > 1 and parts[1] else "NNG"
                score = float(parts[2]) if len(parts) > 2 and parts[2] else 0.0
                if self.kiwi.add_user_word(parts[0], tag, score):
                    n += 1
        return n

    # -- 라틴 구간 ----------------------------------------------------------
    def _latin(self, tok):
        hit = self._latin_cache.get(tok)
        if hit is not None:
            return hit
        low = tok.lower()
        if _NUM_RE.fullmatch(tok):
            out = [low] if len(low) >= 2 else []          # 한 자리 숫자는 잡음
        elif _SPLIT_RE.search(tok):
            # 복합 약어(mg/dL, COVID-19, IL-6): 통째로 + 구성 요소도 (부분 검색 대응)
            out = [low]
            for part in _SPLIT_RE.split(tok):
                if part and part.lower() != low:
                    out += self._plain(part)
        elif any(c.isdigit() for c in tok) or (tok.isupper() and len(tok) >= 2) \
                or any(c.isupper() for c in tok[1:]):
            out = [low]                                    # HbA1c, B12, COPD, mRNA: 어간 처리 안 함
        else:
            out = self._plain(tok)
        if len(self._latin_cache) < 2_000_000:
            self._latin_cache[tok] = out
        return out

    def _plain(self, word):
        low = word.lower()
        if low.isdigit():
            return [low] if len(low) >= 2 else []
        if len(low) < 2 or low in self.stop:
            return []
        if any(c.isdigit() for c in low) or (word.isupper() and len(word) >= 2):
            return [low]
        return [self.stem(low)]

    # -- 한글 구간 ----------------------------------------------------------
    def _korean_tokens(self, kiwi_tokens):
        out = []
        for t in kiwi_tokens:
            tag = t.tag
            if tag in KO_KEEP:
                out.append(t.form)
            elif self.with_predicates and tag[:2] in KO_PRED:
                out.append(t.form + "다")
        return out

    @staticmethod
    def _hangul_text(text):
        # 라틴 구간을 공백으로 지워 kiwi에는 한글 문맥만 넘긴다 (BM25는 순서와 무관)
        return _LATIN_RE.sub(" ", text)

    def _latin_tokens(self, text):
        out = []
        for m in _LATIN_RE.finditer(text):
            out += self._latin(m.group())
        return out

    def tokenize(self, text):
        """str → list[str]"""
        toks = self._latin_tokens(text)
        if _HANGUL_RE.search(text):
            toks += self._korean_tokens(self.kiwi.tokenize(self._hangul_text(text)))
        return toks

    def tokenize_many(self, texts, batch=4096):
        """iterable[str] → 문서마다 list[str]를 순서대로 내보내는 generator (한글 문서는 kiwi 병렬 처리)"""
        buf = []
        for t in texts:
            buf.append(t)
            if len(buf) >= batch:
                yield from self._batch(buf)
                buf = []
        if buf:
            yield from self._batch(buf)

    def _batch(self, texts):
        ko_idx = [i for i, t in enumerate(texts) if _HANGUL_RE.search(t)]
        ko_tok = {}
        if ko_idx:
            inputs = [self._hangul_text(texts[i]) for i in ko_idx]
            # 단일 스레드 모드의 kiwi는 리스트 일괄 분석(asyncAnalyze)을 지원하지 않는다
            res = self.kiwi.tokenize(inputs) if self.parallel else map(self.kiwi.tokenize, inputs)
            for i, toks in zip(ko_idx, res):
                ko_tok[i] = self._korean_tokens(toks)
        for i, t in enumerate(texts):
            yield self._latin_tokens(t) + ko_tok.get(i, [])


# ---------------------------------------------------------------------------
# 사용자 사전 만들기: 한국어 청크 샘플에서 kiwi 단어 추출 → 빈출 복합명사
# ---------------------------------------------------------------------------
def build_userdict(texts, out_path, min_cnt=30, max_word_len=10, min_score=0.3, top=3000):
    """kiwi.extract_words로 뽑은 단어 중, 기본 사전으로는 여러 형태소로 쪼개지는 명사형 단어만 등록.
    → 등록 개수. 파일 머리에 출처·개수를 기록한다."""
    from kiwipiepy import Kiwi

    kiwi = Kiwi()
    words = kiwi.extract_words(texts, min_cnt=min_cnt, max_word_len=max_word_len, min_score=min_score)
    picked = []
    for form, score, freq, pos_score in words:
        if len(form) < 3 or not re.fullmatch(r"[가-힣]+", form) or pos_score < 0:
            continue
        toks = kiwi.tokenize(form)
        if len(toks) > 1 and all(t.tag in ("NNG", "NNP", "XR", "XSN") for t in toks):
            picked.append((form, score, freq))
        if len(picked) >= top:
            break
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# kiwi.extract_words(min_cnt={min_cnt}, min_score={min_score}) from {len(texts)} Korean chunks; "
                f"{len(picked)} words\n")
        for form, score, freq in picked:
            f.write(f"{form}\tNNG\t0\t# score={score:.3f} freq={freq}\n")
    return len(picked)
