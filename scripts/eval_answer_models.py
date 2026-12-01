"""답변 모델 비교: 같은 RAG 조건에서 답변 모델만 바꿔 객관식 정답률을 비교한다.

- 평가셋: validation_qa.jsonl 의 객관식(q_type 1) 중 고정 시드로 N문항 (기본 50, seed 0)
- 라우터·검색어 확장은 항상 Flash-Lite. 확장 결과는 문항마다 한 번만 만들어 모든 모델이 같은 검색어·같은 청크를 쓴다.
  (그래서 보류(not_answerable / low_score)는 검색 단계에서 정해지므로 모델 사이에 같다. 모델마다 달라지는 것은 답 번호뿐이다.)
- generate.py 는 수정하지 않는다. generate._call 을 이 스크립트 안에서만 계량 버전으로 바꿔 끼워 답변 호출의 모델만 바꾼다.
- 기록하는 것은 qa_id·정답/예측 번호·토큰 수·시간뿐이다. 문제 원문과 모델 응답 원문은 저장하지 않는다.

사용법 (검색 인덱스·validation_qa.jsonl 이 있는 Colab):
    # 1) 예상 호출 수·예상 비용만 보기 (Gemini·검색 없이, 키 불필요)
    python scripts/eval_answer_models.py --qa /content/data/validation_qa.jsonl --dry-run
    # 2) 실행 (예상 비용이 --max-cost(기본 5달러)를 넘으면 실행하지 않는다)
    python scripts/eval_answer_models.py --qa /content/data/validation_qa.jsonl --data-dir /content/data \\
        --bm25-cache /content/drive/MyDrive/AH-PoC/bm25_index --out-dir /content/drive/MyDrive/AH-PoC

API 키: 환경변수 GEMINI_API_KEY 또는 저장소 루트 .env (키는 출력·저장하지 않는다).
재개: --out-dir 의 answer_models.jsonl 에 있는 (qa_id, 모델) 결과는 다시 호출하지 않는다 (토큰·비용 합계는 이번 실행분만).
Pro 는 분당 25회 한도라서 Pro 호출 사이에 2.6초 이상 간격을 둔다.
"""

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import gemini_usage  # noqa: E402

DEFAULT_MODELS = ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-pro")
EXPAND_MODEL = "gemini-3.5-flash-lite"
MIN_INTERVAL = {"pro": 2.6, "default": 0.1}  # 호출 사이 최소 간격(초). Pro: 분당 25회 한도

# 사전 비용 추정 가정 (실측이 아니다. 실행 후 요약의 실제 토큰 수로 보정할 것)
EST = {
    "expand_in": 300, "expand_out": 80,           # 검색어 확장 (Flash-Lite)
    "answer_in": 3500,                            # 자료 5개 청크(각 1000자 이내) + 문제
    "answer_out": {"flash-lite": 10, "3.8-flash": 800, "3.1-pro": 2500},  # 눈에 보이는 출력 + thinking 가정
}


def sample_questions(qa_rows, n, seed):
    """객관식(q_type 1) n문항을 고정 시드로 뽑는다 (전역 random 상태는 건드리지 않는다)."""
    mcq = [d for d in qa_rows if str(d["q_type"]) == "1"]
    return random.Random(seed).sample(mcq, min(n, len(mcq)))


def _answer_out(model):
    for k, v in EST["answer_out"].items():
        if k in model:
            return v
    return 1000


def estimate(n, models, expand_model=EXPAND_MODEL):
    """→ (호출 수 {모델: 회}, 예상 비용 USD, 비용 내역 {모델: USD}).
    모든 문항이 답변 단계까지 간다고 보는 상한이다 (보류되면 답변 호출이 빠진다). 재시도는 포함하지 않는다."""
    calls = {expand_model: n}
    cost = {expand_model: n * gemini_usage.cost_usd(expand_model, EST["expand_in"], EST["expand_out"])}
    for m in models:
        calls[m] = calls.get(m, 0) + n
        c = gemini_usage.cost_usd(m, EST["answer_in"], _answer_out(m))
        cost[m] = cost.get(m, 0) + (n * c if c is not None else 0)
    return calls, sum(cost.values()), cost


def disagreements(rows, models):
    """모델 사이에 정답 여부(정답/오답/보류)가 갈린 qa_id → {모델: 'O'|'X'|'보류'}"""
    by = {}
    for r in rows:
        by.setdefault(r["qa_id"], {})[r["model"]] = "보류" if r["abstained"] else ("O" if r["correct"] else "X")
    return {q: v for q, v in by.items() if all(m in v for m in models) and len(set(v.values())) > 1}


def summarize(rows, models, meter=None):
    print("\n### 요약 (답 번호 파싱 실패는 오답으로 센다. 보류는 검색 단계에서 정해져 모델 사이에 같다)")
    n_q = len({r["qa_id"] for r in rows})
    print(f"- 문항 수(모델 전부 답한 것 기준 아님, 기록된 qa_id): {n_q}")
    print("| 모델 | 문항 | 정답률(보류=오답) | 보류 제외 정답률 | 보류 비율 | 파싱 실패 | 오류 | 답변 호출 평균(초) | 문항당 평균 토큰(입력/출력) | 추정 비용 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        if not rs:
            print(f"| {m} | 0 | - | - | - | - | - | - | - | - |")
            continue
        n = len(rs)
        abst = [r for r in rs if r["abstained"]]
        ans = [r for r in rs if not r["abstained"] and not r.get("error")]
        ok = sum(r["correct"] for r in rs)
        acc_ans = sum(r["correct"] for r in ans) / len(ans) if ans else None
        pf = sum(r["pred"] is None for r in ans)
        err = sum(bool(r.get("error")) for r in rs)
        dts = [r["dt"] for r in ans if r.get("dt") is not None]
        tin = sum(r.get("tin", 0) for r in rs)
        tout = sum(r.get("tout", 0) for r in rs)
        c = gemini_usage.cost_usd(m, tin, tout)
        print(
            f"| {m} | {n} | {ok / n:.1%} ({ok}/{n}) | "
            f"{'-' if acc_ans is None else f'{acc_ans:.1%}'} ({len(ans)}) | {len(abst) / n:.1%} ({len(abst)}) | {pf} | {err} | "
            f"{statistics.mean(dts):.2f} | {tin / n:.0f} / {tout / n:.0f} | {'?' if c is None else f'${c:.4f}'} |"
            if dts else
            f"| {m} | {n} | {ok / n:.1%} ({ok}/{n}) | - | {len(abst) / n:.1%} ({len(abst)}) | {pf} | {err} | - | {tin / n:.0f} / {tout / n:.0f} | {'?' if c is None else f'${c:.4f}'} |"
        )
    dis = disagreements(rows, models)
    print(f"\n- 모델 사이에 정답 여부가 갈린 문항: {len(dis)}개 (O 정답 / X 오답 / 보류)")
    for q, v in sorted(dis.items(), key=lambda kv: str(kv[0])):
        print(f"    · {q}: " + ", ".join(f"{m} {v[m]}" for m in models))
    if meter is not None:
        for line in meter.summary_lines(n_items=n_q or None, item_label="문항"):
            print(line)
        print("  · 위 비용에는 검색어 확장(Flash-Lite) 호출이 포함된다. 표의 '추정 비용'은 답변 호출만이다.")


def main():
    ap = argparse.ArgumentParser(description="답변 모델 비교 (같은 RAG 조건)")
    ap.add_argument("--qa", required=True, help="validation_qa.jsonl 경로")
    ap.add_argument("--data-dir", help="검색 데이터 폴더 (emb.npy, chunks.jsonl.gz). --dry-run 에서는 필요 없음")
    ap.add_argument("--bm25-cache", default=None)
    ap.add_argument("--out-dir", default=str(ROOT / "eval" / "out"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--max-cost", type=float, default=5.0, help="예상 비용이 이 값(USD)을 넘으면 실행하지 않고, 실행 중 추정 누적 비용이 넘어도 중단")
    ap.add_argument("--dry-run", action="store_true", help="예상 호출 수·비용만 출력하고 종료 (Gemini·검색을 쓰지 않는다)")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    with open(args.qa, encoding="utf-8") as f:
        qa = [json.loads(line) for line in f]
    sample = sample_questions(qa, args.n, args.seed)

    calls, est_cost, parts = estimate(len(sample), models)
    print(f"## 답변 모델 비교: 객관식 {len(sample)}문항 (seed {args.seed}), 모델 {', '.join(models)}")
    print(f"예상 Gemini 호출 {sum(calls.values())}회 (재시도 제외, 보류되면 답변 호출이 빠지므로 상한): "
          + ", ".join(f"{m} {c}회" for m, c in calls.items()))
    print("예상 비용 (토큰 수는 가정값, 요금은 제3자 인용값):  "
          + ", ".join(f"{m} ${v:.3f}" for m, v in parts.items()) + f"  → 합계 ${est_cost:.2f}")
    if est_cost > args.max_cost:
        print(f"※ 예상 비용 ${est_cost:.2f} 가 한도 ${args.max_cost:.2f} 를 넘어 실행하지 않습니다 (--n 을 줄이거나 모델을 빼세요).")
        sys.exit(3)
    if args.dry_run:
        print("--dry-run: 여기서 종료합니다.")
        return
    if not args.data_dir:
        sys.exit("--data-dir 가 필요합니다 (--dry-run 이 아니면 실제 검색을 씁니다).")

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY가 없습니다. 환경변수 또는 저장소 루트의 .env로 설정하세요.")

    import generate
    import search

    search.load(args.data_dir, bm25_cache=args.bm25_cache)
    generate.setup(api_key=key, search_fn=search.search, model=EXPAND_MODEL)

    current = {"model": models[0]}
    last = {}

    def pace(model):  # 모델별 최소 호출 간격
        gap = MIN_INTERVAL["pro"] if "pro" in model else MIN_INTERVAL["default"]
        wait = max(0.0, last.get(model, 0.0) + gap - time.monotonic())
        last[model] = time.monotonic() + wait
        return wait

    meter = gemini_usage.Meter()
    gemini_usage.install(
        generate, meter,
        model_for=lambda role: current["model"] if role == "answer" else EXPAND_MODEL,
        pace=pace, budget_usd=args.max_cost,
    )

    expanded = {}
    orig_expand = generate.expand_query

    def cached_expand(question):  # 문항마다 한 번만 확장 → 모든 모델이 같은 검색어를 쓴다
        if question not in expanded:
            expanded[question] = orig_expand(question)
        return expanded[question]

    generate.expand_query = cached_expand

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "answer_models.jsonl")
    rows = []
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                done[(r["qa_id"], r["model"])] = r
    wanted = {(d["qa_id"], m) for d in sample for m in models}
    rows.extend(r for k, r in done.items() if k in wanted)

    stop = None
    for i, d in enumerate(sample, 1):
        gold = generate.parse_choice(d["answer"])
        for m in models:
            if (d["qa_id"], m) in done:
                continue
            current["model"] = m
            before = len(meter.rows)
            t0 = time.perf_counter()
            rec = {"qa_id": d["qa_id"], "model": m, "gold": gold, "pred": None, "correct": False,
                   "abstained": False, "reason": None, "top_score": None}
            try:
                pred, _raw, top, reason = generate.answer_mcq(d["question"], "rag")
                rec.update(pred=pred, correct=gold is not None and pred == gold, abstained=reason is not None,
                           reason=reason, top_score=top)
            except gemini_usage.BudgetExceeded:
                stop = "예산 상한"
                break
            except Exception as e:  # 예외 종류만 기록한다 (메시지에는 입력이 섞일 수 있다)
                rec["error"] = type(e).__name__
                if "PerDay" in str(e):
                    stop = "하루 한도(PerDay)"
            new = meter.rows[before:]
            ans = [x for x in new if x["role"] == "answer"]
            rec["dt"] = ans[-1]["dt"] if ans else None
            rec["tin"] = sum(x["in"] for x in ans)  # 답변 호출분만 (확장 호출 토큰은 요약의 합계에 따로 잡힌다)
            rec["tout"] = sum(x["out"] for x in ans)
            rec["wall"] = round(time.perf_counter() - t0, 2)
            rows.append(rec)
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if stop:
                break
        print(f"[{i}/{len(sample)}] 추정 누적 ${meter.total_cost():.3f}", flush=True)
        if stop:
            print(f"※ {stop}로 중단합니다. 같은 인자로 다시 실행하면 이어서 합니다.")
            break

    summarize(rows, models, meter)
    sys.exit(0 if not stop else 4)


if __name__ == "__main__":
    main()
