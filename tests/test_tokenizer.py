"""토크나이저 단위 테스트:  python -m pytest tests/test_tokenizer.py  (또는 python tests/test_tokenizer.py)"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tokenizer import MedTokenizer  # noqa: E402

TOK = MedTokenizer(with_predicates=True, num_workers=1)


def test_josa_removed():
    a, b, c = (TOK.tokenize(s) for s in ("당뇨병은", "당뇨병이", "당뇨병의"))
    assert a == b == c and a, (a, b, c)


def test_hba1c_preserved_in_korean():
    toks = TOK.tokenize("당화혈색소(HbA1c)는 7% 미만으로 유지한다")
    assert "hba1c" in toks, toks


def test_units_and_codes():
    toks = TOK.tokenize("혈당 126 mg/dL 이상, COVID-19 감염 시 IL-6 상승")
    for t in ("mg/dl", "covid-19", "il-6", "126"):
        assert t in toks, (t, toks)


def test_one_syllable_nouns_kept():
    toks = TOK.tokenize("열이 나고 배가 아프고 눈이 충혈됐다")
    for t in ("열", "배", "눈"):
        assert t in toks, (t, toks)


def test_word_order_invariant():
    pairs = [
        ("열이 나고 기침이 난다", "기침이 나고 열이 난다"),
        ("머리가 아프고 어지러워요", "어지럽고 머리가 아파요"),
        ("배가 아프고 설사를 해요", "설사를 하고 배가 아파요"),
    ]
    for a, b in pairs:
        assert sorted(TOK.tokenize(a)) == sorted(TOK.tokenize(b)), (a, TOK.tokenize(a), b, TOK.tokenize(b))


def test_english_stem_and_stopwords():
    toks = TOK.tokenize("The patients were treated with antibiotics")
    assert "the" not in toks and "with" not in toks
    assert TOK.tokenize("treated") == TOK.tokenize("treating")
    assert TOK.tokenize("COPD") == ["copd"]  # 약어는 어간 처리 안 함


def test_batch_equals_single():
    texts = ["당뇨병의 초기 증상", "Metformin side effects", "HbA1c 6.5% 이상이면 당뇨병", ""]
    assert list(TOK.tokenize_many(texts, batch=2)) == [TOK.tokenize(t) for t in texts]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
