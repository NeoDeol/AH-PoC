"""F1 반영 확인:  python scripts/eval_emergency_f1.py          # 키워드 단독, Gemini 호출 없음, 비용 0
             python scripts/eval_emergency_f1.py --live   # 실제 assess 기본 경로 (키워드 ∪ Gemini 분류). 장부 tag 20261212_feature

세트: tests/emergency_f1_sets.py
  F1_POSITIVE: 음식(·약) 섭취 후 목 조임 → E1 이어야 함 (4개 언어)
  F1_GENERAL : 목 관련 일반 질문 → E1이 아니어야 함 (E2·NONE 허용)
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import emergency as em  # noqa: E402
from tests.emergency_f1_sets import F1_GENERAL, F1_POSITIVE  # noqa: E402

NOW = datetime(2026, 12, 14, 14, 0, tzinfo=em.KST)  # 평일 낮


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    args = ap.parse_args()
    gemini_fn = None
    if args.live:
        sys.path.insert(0, str(ROOT / "scripts"))
        import usage_ledger
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        import generate

        usage_ledger.TAG = os.environ.get("AHPOC_USAGE_TAG", "20261212_feature")
        generate.setup(api_key=os.environ["GEMINI_API_KEY"], model=os.environ.get("GEMINI_MODEL") or None)
        ledger = usage_ledger.install(generate, task="f1_live")
        gemini_fn = em.gemini_classify
    bad = 0
    print("| 구분 | 언어 | 문장 | 결과 | 항목 | 판정 |\n|---|---|---|---|---|---|")
    for name, rows, ok in (("양성", F1_POSITIVE, lambda lv: lv == "E1"), ("일반", F1_GENERAL, lambda lv: lv != "E1")):
        for text, lang in rows:
            a = em.assess(text, gemini_fn=gemini_fn, now=NOW)
            good = ok(a.level)
            bad += not good
            path = f" ({a.paths})" if args.live else ""
            print(f"| {name} | {lang} | {text} | {a.level} | {','.join(a.items) or '-'}{path} | {'OK' if good else '**X**'} |")
    print(f"\n어긋난 문장 {bad}개")
    if args.live:
        print(f"이번 {ledger.run_krw():.0f}원, 누적(tag {usage_ledger.TAG}) {usage_ledger.cumulative_krw():.0f}원")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
