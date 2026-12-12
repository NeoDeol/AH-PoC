"""D6 한국어 응급 사전 보강 측정 (키워드 단독, Gemini 호출 없음, 비용 0, 데이터 폴더 불필요).

  python scripts/eval_emergency_ko_d6.py              # 현재 사전
  python scripts/eval_emergency_ko_d6.py --json out   # 결과를 JSON으로도 저장 (보강 전·후 비교용)

세트: tests/emergency_ko_d6_sets.py (새 응급 문장 20, 일반 질문 21) + 참고용으로 보류 세트 한국어 18문장.
한국어 사전만 보려고 외국어 사전(emergency_i18n)은 끈 상태로도 따로 센다 (한국어 문장에는 영향이 거의 없지만 확인용).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import emergency as em  # noqa: E402
from tests.emergency_ko_d6_sets import EMERGENCY, GENERAL  # noqa: E402
from tests.emergency_multilang_holdout import HOLDOUT_KO  # noqa: E402

NOW = datetime(2026, 12, 14, 14, 0, tzinfo=em.KST)  # 평일 낮


def level(text):
    return em.assess(text, gemini_fn=None, now=NOW).level


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = {"emergency": [], "general": [], "holdout_ko": []}
    for t, exp in EMERGENCY:
        rows["emergency"].append({"text": t, "expected": exp, "got": level(t)})
    for t in GENERAL:
        rows["general"].append({"text": t, "expected": "NONE", "got": level(t)})
    for _, t, exp in HOLDOUT_KO:
        rows["holdout_ko"].append({"text": t, "expected": exp, "got": level(t)})
    for name, rs in rows.items():
        hit = sum(r["got"] == r["expected"] for r in rs)
        caught = sum(r["got"] != "NONE" for r in rs if r["expected"] != "NONE")
        n_em = sum(r["expected"] != "NONE" for r in rs)
        fp = sum(r["got"] != "NONE" for r in rs if r["expected"] == "NONE")
        n_none = sum(r["expected"] == "NONE" for r in rs)
        print(f"{name}: 등급 일치 {hit}/{len(rs)}, 응급 잡음 {caught}/{n_em}, 과탐 {fp}/{n_none}")
        for r in rs:
            if r["got"] != r["expected"]:
                print(f"   - 기대 {r['expected']:9} 실제 {r['got']:9} {r['text']}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
