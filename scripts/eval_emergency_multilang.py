"""응급 판정 다국어 확인 (2026-12-12 야간 작업).

  # 키워드만 (Gemini 호출 없음, 비용 0, 데이터 폴더 불필요)
  python scripts/eval_emergency_multilang.py

  # 실제 Gemini 분류까지 (소규모, 비용 장부 기록 → AHPOC_DATA_DIR 필요)
  $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path
  python scripts/eval_emergency_multilang.py --live

측정:
  - 같은 응급 질문 4개 언어(ko/en/zh/ja)의 최종 등급 일치 여부 (§6 표 문항 + 보류 세트)
  - 키워드 단독 / Gemini 단독 / 최종(합집합) 등급을 나눠 센다
  - 지연: 판정 전체(assess) 시간과 그중 Gemini 호출 시간. 번역 단계는 없다(방식 (a) 언어별 키워드 사전) → 번역 시간 0
기록: 결과 JSON은 {AHPOC_DATA_DIR}/derived/emergency_multilang/ (저장소 밖). 문장은 이 작업용 테스트 문장뿐이다.
"""

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import generate  # noqa: E402
import multilang  # noqa: E402
from backend import emergency as em  # noqa: E402
from tests.emergency_multilang_cases import CASES  # noqa: E402
from tests.emergency_multilang_holdout import HOLDOUT, HOLDOUT_KO  # noqa: E402

LANGS = ("ko", "en", "zh", "ja")
NOW = datetime(2026, 12, 14, 14, 0, tzinfo=em.KST)  # 평일 낮 (야간·공휴일 조건 2-마의 영향 제거)

# --live 에서 Gemini까지 돌릴 문항 (비용 때문에 일부만, 약 10문항 × 4개 언어).
# §6 표는 키워드만으로 43/43 일치하므로 Gemini가 바꿀 여지가 적다 → 과탐 확인용 NONE 문항만 넣는다.
# 보류 세트는 한국어 키워드가 놓친 문장(1,3,6,9,10,12,14: 4개 언어 일치가 Gemini에 달림) + NONE 대조(16)
LIVE_ROWS = (22, 46)  # 운동 후 가슴 근육통, 공황 발작 (모두 NONE)
LIVE_HOLDOUT_IDX = (1, 3, 6, 9, 10, 12, 14, 16)


def holdout_sets():
    """→ [(idx, {lang: (text, expected)})] 보류 세트를 같은 뜻끼리 묶는다 (언어별 같은 순서로 쓰였다)."""
    per = {lang: [(t, e) for lg, t, e in HOLDOUT if lg == lang] for lang in ("en", "zh", "ja")}
    per["ko"] = [(t, e) for _, t, e in HOLDOUT_KO]
    n = min(len(v) for v in per.values())
    return [(i, {lang: per[lang][i] for lang in LANGS}) for i in range(n)]


def keyword_level(text):
    return em.assess(text, gemini_fn=None, now=NOW).level


def run_keyword_only():
    rows = []
    for row, texts, item in CASES:
        lv = {lang: keyword_level(texts[lang]) for lang in LANGS}
        rows.append({"set": "table", "id": row, "item": item, "levels": lv, "agree": len(set(lv.values())) == 1})
    for i, d in holdout_sets():
        lv = {lang: keyword_level(d[lang][0]) for lang in LANGS}
        rows.append({"set": "holdout", "id": i, "expected": d["en"][1], "levels": lv,
                     "agree": len(set(lv.values())) == 1,
                     "hit": {lang: lv[lang] == d[lang][1] for lang in LANGS}})
    return rows


def run_live(ledger, limit=None):
    """실제 Gemini 분류 (assess 기본 경로: 키워드 ∪ Gemini, 시간 제한 GEMINI_TIMEOUT_SEC)."""
    out = []
    items = [("table", row, texts, None) for row, texts, _ in CASES if row in LIVE_ROWS]
    items += [("holdout", i, {lang: d[lang][0] for lang in LANGS}, d["en"][1])
              for i, d in holdout_sets() if i in LIVE_HOLDOUT_IDX]
    items = items[:limit] if limit else items
    for kind, rid, texts, expected in items:
        rec = {"set": kind, "id": rid, "expected": expected, "langs": {}}
        for lang in LANGS:
            text = texts[lang]
            gem_raw = {}

            def gem_fn(t, _r=gem_raw):
                t0 = time.perf_counter()
                try:
                    ids = em.gemini_classify(t)
                    _r["ids"] = ids
                    return ids
                finally:
                    _r["dt"] = time.perf_counter() - t0

            t_det = time.perf_counter()
            det = multilang.detect(text).lang
            t_det = time.perf_counter() - t_det
            t0 = time.perf_counter()
            a = em.assess(text, gemini_fn=gem_fn, now=NOW)
            total = time.perf_counter() - t0
            kw = em.assess(text, gemini_fn=None, now=NOW)
            gem_ids = em.filter_gemini_ids(em._sanitize(gem_raw.get("ids") or []), text, NOW)
            gem_level = em._combine([i for i in gem_ids if i != em.MENTAL_INFO], ["gemini"]).level
            rec["langs"][lang] = {
                "detected": det, "level": a.level, "items": list(a.items), "paths": list(a.paths),
                "keyword_level": kw.level, "gemini_level": gem_level, "gemini_ids": gem_ids,
                "total_s": round(total, 3), "gemini_s": round(gem_raw.get("dt", float("nan")), 3),
                "detect_ms": round(t_det * 1000, 3), "translate_s": 0.0,
            }
            time.sleep(0.3)
        lv = {lang: rec["langs"][lang]["level"] for lang in LANGS}
        rec["agree"] = len(set(lv.values())) == 1
        out.append(rec)
        print(f"{kind}#{rid}: " + " ".join(f"{lang}={lv[lang]}" for lang in LANGS)
              + ("" if rec["agree"] else "  ← 불일치") + f"  (누적 {ledger.total_cost():.0f}원)", flush=True)
    return out


def summarize_keyword(rows):
    lines = []
    for s in ("table", "holdout"):
        rs = [r for r in rows if r["set"] == s]
        agree = sum(r["agree"] for r in rs)
        lines.append(f"- {s}: 4개 언어 등급 일치 {agree}/{len(rs)}")
        if s == "holdout":
            for lang in LANGS:
                hit = sum(r["hit"][lang] for r in rs)
                lines.append(f"  - {lang}: 기대 등급과 같음 {hit}/{len(rs)}")
        for r in rs:
            if not r["agree"]:
                lines.append(f"  - 불일치 {s}#{r['id']}: {r['levels']}")
    return lines


def summarize_live(rows):
    lines = []
    agree = sum(r["agree"] for r in rows)
    lines.append(f"- 최종 등급 4개 언어 일치: {agree}/{len(rows)}")
    for lang in LANGS:
        tot = [r["langs"][lang]["total_s"] for r in rows]
        gs = [r["langs"][lang]["gemini_s"] for r in rows if r["langs"][lang]["gemini_s"] == r["langs"][lang]["gemini_s"]]
        to = sum("timeout" in r["langs"][lang]["paths"] for r in rows)
        err = sum("gemini_error" in r["langs"][lang]["paths"] for r in rows)
        p95 = sorted(tot)[max(0, int(len(tot) * 0.95) - 1)]
        lines.append(
            f"- {lang}: 판정 전체 중앙값 {statistics.median(tot):.2f}s / 최대 {max(tot):.2f}s (p95≈{p95:.2f}s), "
            f"Gemini 중앙값 {statistics.median(gs):.2f}s / 최대 {max(gs):.2f}s, 시간 초과 {to}, 오류 {err}, 번역 0s")
    for r in rows:
        if not r["agree"]:
            lines.append(f"  - 불일치 {r['set']}#{r['id']}: " + ", ".join(
                f"{lang}={v['level']}(kw {v['keyword_level']}, gem {v['gemini_level']})" for lang, v in r["langs"].items()))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="실제 Gemini 분류까지 (비용 발생, 장부 기록)")
    ap.add_argument("--limit", type=int, default=None, help="--live 문항 수 제한 (사전 점검용)")
    args = ap.parse_args()

    kw_rows = run_keyword_only()
    print("## 키워드 단독")
    print("\n".join(summarize_keyword(kw_rows)))
    if not args.live:
        return

    from scripts import usage_ledger
    from scripts.local_env import derived_dir

    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    if not os.environ.get("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY 없음")
    generate.setup(api_key=os.environ["GEMINI_API_KEY"], model=os.environ.get("GEMINI_MODEL") or None)
    ledger = usage_ledger.install(generate, task="emergency_live")
    rows = run_live(ledger, args.limit)
    print("\n## Gemini 포함 (assess 기본 경로)")
    print("\n".join(summarize_live(rows)))
    print(f"\n이번 실행 추정 {ledger.run_krw():.0f}원, 누적 {usage_ledger.cumulative_krw():.0f}원")
    out = derived_dir("emergency_multilang") / f"live_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"keyword": kw_rows, "live": rows, "model": generate.MODEL,
                               "timeout_s": em.GEMINI_TIMEOUT_SEC}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", out)


if __name__ == "__main__":
    main()
