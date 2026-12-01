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
import math
import os
import random
import re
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
# 2026-12-01 Colab 실측(50문항)으로 보정: 답변 입력 평균 약 1,550토큰, 출력 Flash-Lite 44 / 3.8 Flash 201, 확장 입력 약 360·출력 약 30.
# Pro는 실행된 적이 없어 thinking을 크게 가정한 값이다 (실행 후 요약의 실제 토큰 수로 보정할 것).
EST = {
    "expand_in": 360, "expand_out": 30,           # 검색어 확장 (Flash-Lite)
    "answer_in": 1550,                            # 자료 5개 청크 + 문제
    "answer_out": {"flash-lite": 44, "3.8-flash": 201, "3.1-pro": 2500},  # 눈에 보이는 출력 + thinking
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
    """모델 사이에 정답 여부(정답/오답/보류)가 갈린 qa_id → {모델: 'O'|'X'|'보류'}.
    호출 오류가 난 (문항, 모델)은 뺀다. 남은 모델이 둘 이상인 문항만 비교한다."""
    by = {}
    for r in rows:
        if r.get("error") or r["model"] not in models:
            continue
        by.setdefault(r["qa_id"], {})[r["model"]] = "보류" if r["abstained"] else ("O" if r["correct"] else "X")
    return {q: v for q, v in by.items() if len(v) >= 2 and len(set(v.values())) > 1}


def scrub(msg, secrets=()):
    """오류 메시지를 요약용으로 정리: 키(환경변수 값·AIza... 패턴)와 질문 조각을 지우고 200자로 자른다."""
    msg = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[키 제거]", str(msg))
    for sec in secrets:
        if sec and len(sec) >= 8:
            msg = msg.replace(sec, "[제거]")
    return re.sub(r"\s+", " ", msg).strip()[:200]


def error_info(exc, secrets=()):
    """오류 종류·HTTP 상태 코드(있으면)·메시지 앞부분. 질문 원문과 키는 넣지 않는다."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return {"error": type(exc).__name__, "status": code if isinstance(code, int) else None,
            "msg": scrub(exc, secrets)}


def print_errors(rows):
    errs = [r for r in rows if r.get("error")]
    if not errs:
        return
    print(f"\n### 호출 오류 요약 ({len(errs)}건. 종류·HTTP 상태·메시지 앞부분, 질문 원문·키 제외)")
    groups = {}
    for r in errs:
        k = (r["model"], r["error"], r.get("status"), (r.get("msg") or "")[:120])
        groups[k] = groups.get(k, 0) + 1
    for (m, typ, st, msg), c in sorted(groups.items(), key=lambda kv: (-kv[1], kv[0][0])):
        print(f"- {m}: {c}건 | {typ} | HTTP {st if st is not None else '?'} | {msg or '(메시지 없음)'}")


def mcnemar_exact(b, c):
    """McNemar 정확 검정(양측) p값. b = A만 맞힘, c = B만 맞힘. 둘이 갈린 문항(b+c)만 쓰는 이항 검정(p=0.5)이다."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def pair_stats(rows, a, b):
    """같은 문항에서 두 모델을 짝지어 → (공통 문항 수, a 정답률, b 정답률, a만 맞힘, b만 맞힘, p값).
    보류(검색 단계에서 정해져 둘 다 오답)와 오류가 난 문항은 제외한다."""
    ra = {r["qa_id"]: r for r in rows if r["model"] == a}
    rb = {r["qa_id"]: r for r in rows if r["model"] == b}
    ids = [q for q in ra if q in rb and not ra[q]["abstained"] and not rb[q]["abstained"]
           and not ra[q].get("error") and not rb[q].get("error")]
    if not ids:
        return 0, None, None, 0, 0, 1.0
    ca = sum(ra[q]["correct"] for q in ids)
    cb = sum(rb[q]["correct"] for q in ids)
    only_a = sum(ra[q]["correct"] and not rb[q]["correct"] for q in ids)
    only_b = sum(rb[q]["correct"] and not ra[q]["correct"] for q in ids)
    return len(ids), ca / len(ids), cb / len(ids), only_a, only_b, mcnemar_exact(only_a, only_b)


def summarize(rows, models, meter=None):
    print("\n### 요약 (답 번호 파싱 실패는 오답으로 센다)")
    # 보류 비율은 요약에서 뺀다: 객관식 보류(not_answerable / low_score)는 검색 단계에서 정해져 모델이 달라도 같으므로 모델 비교에 정보가 없다.
    n_q = len({r["qa_id"] for r in rows})
    print(f"- 문항 수(모델 전부 답한 것 기준 아님, 기록된 qa_id): {n_q}")
    print("| 모델 | 문항 | 정답률(보류=오답) | 보류 제외 정답률 | 파싱 실패 | 오류 | 답변 호출 평균(초) | 문항당 평균 토큰(입력/출력) | 추정 비용 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for m in models:
        rs = [r for r in rows if r["model"] == m]
        if not rs:
            print(f"| {m} | 0 | - | - | - | - | - | - | - |")
            continue
        n = len(rs)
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
            f"{'-' if acc_ans is None else f'{acc_ans:.1%}'} ({len(ans)}) | {pf} | {err} | "
            f"{statistics.mean(dts):.2f} | {tin / n:.0f} / {tout / n:.0f} | {'?' if c is None else f'${c:.4f}'} |"
            if dts else
            f"| {m} | {n} | {ok / n:.1%} ({ok}/{n}) | - | {pf} | {err} | - | {tin / n:.0f} / {tout / n:.0f} | {'?' if c is None else f'${c:.4f}'} |"
        )
    print("\n### 모델 쌍 비교 (보류·오류 문항 제외, McNemar 정확 검정 양측 p값)")
    print("| 모델 A | 모델 B | 공통 문항 | A 정답률 | B 정답률 | 차이(B−A) | A만 맞힘 | B만 맞힘 | p값 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            n, pa, pb, oa, ob, p = pair_stats(rows, a, b)
            if n == 0:
                print(f"| {a} | {b} | 0 | - | - | - | - | - | - |")
                continue
            print(f"| {a} | {b} | {n} | {pa:.1%} | {pb:.1%} | {100 * (pb - pa):+.1f}%p | {oa} | {ob} | {p:.4f} |")
    print("- 한 문항이 2%p(50문항 기준)라 차이가 작으면 우연일 수 있다. p값은 쌍이 3개라 다중 비교 보정을 하지 않은 값이다 "
          "(보정하려면 p × 3, 즉 0.05/3 ≈ 0.017 미만일 때만 뚜렷한 차이로 본다).")

    print_errors(rows)
    dis = disagreements(rows, models)
    print(f"\n- 모델 사이에 정답 여부가 갈린 문항: {len(dis)}개 (O 정답 / X 오답 / 보류. 호출 오류가 난 모델은 뺀 것)")
    for q, v in sorted(dis.items(), key=lambda kv: str(kv[0])):
        print(f"    · {q}: " + ", ".join(f"{m} {v[m]}" for m in models if m in v))
    if meter is not None:
        for line in meter.summary_lines(n_items=n_q or None, item_label="문항"):
            print(line)
        print("  · 위 비용에는 검색어 확장(Flash-Lite) 호출이 포함된다. 표의 '추정 비용'은 답변 호출만이다.")


def load_done(out_path):
    """이어하기: 결과 파일에서 완료된 (qa_id, 모델) → 행. 오류 행은 완료로 보지 않는다
    (같은 인자로 다시 실행하면 그 문항만 다시 호출한다). 같은 키가 여러 번 있으면 마지막 것이 이긴다."""
    done = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                k = (r["qa_id"], r["model"])
                if r.get("error"):
                    done.pop(k, None)
                else:
                    done[k] = r
    return done


EXPANSIONS_FILE = "expansions.jsonl"


def load_expansions(path):
    """저장된 검색어 확장 {qa_id: [검색어...]} (빈 목록 = NONE 보류). 오류 행을 재시도할 때 같은 검색 조건을 쓰려고 남긴다.
    질문 원문은 저장하지 않고 qa_id만 키로 쓴다. 같은 qa_id가 여러 번이면 처음 것을 쓴다."""
    out = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out.setdefault(r["qa_id"], list(r["queries"]))
    return out


def save_expansion(path, qa_id, queries):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"qa_id": qa_id, "queries": list(queries)}, ensure_ascii=False) + "\n")


def reuse_note(out_path, done, wanted, models, stored, qa_ids):
    """실행 시작 때 한 줄로: 이전 기록을 몇 건 재사용하고 몇 건을 새로 호출하는지 (모델별), 오류 행 재시도 건수, 저장된 검색어 확장 재사용 건수."""
    reused = {m: sum(1 for (_q, mm) in done if mm == m and (_q, mm) in wanted) for m in models}
    total = len(wanted)
    n_reused = sum(reused.values())
    errs = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                k = (r["qa_id"], r["model"])
                if r.get("error"):
                    errs.add(k)
                else:
                    errs.discard(k)
    retry = len(errs & wanted)
    n_exp = sum(1 for i in qa_ids if i in stored)
    if not n_reused and not retry and not n_exp:
        return "이전 기록 없음: 모두 새로 호출합니다."
    per = ", ".join(f"{m} {c}" for m, c in reused.items())
    msg = f"이전 기록 {n_reused}건 재사용 ({per}), 새로 호출할 답변 {total - n_reused}건 / 전체 {total}건"
    if retry:
        msg += f", 그중 이전 오류 행 재시도 {retry}건"
    if n_exp:
        msg += f", 저장된 검색어 확장 {n_exp}건 재사용"
    if n_reused == total:
        msg += " → 새 Gemini 답변 호출 없음 (토큰·비용 집계는 이번 실행분만이라 비게 된다)"
    return msg


def list_models():
    """genai 클라이언트의 모델 목록에서 이름에 "pro"가 들어간 것만 출력한다 (Pro 호출이 실패할 때 이름 확인용). → 종료 코드"""
    try:  # 로컬 .env 는 선택이다. Colab에서는 환경변수 GEMINI_API_KEY만으로 동작한다
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        print("GEMINI_API_KEY가 없습니다. 환경변수 또는 저장소 루트의 .env로 설정하세요.")
        return 1
    from google import genai

    try:
        found = [m for m in genai.Client(api_key=key).models.list() if "pro" in (getattr(m, "name", "") or "").lower()]
    except Exception as e:  # 예외 종류·HTTP 상태·정리한 메시지만 출력한다 (키 제외)
        info = error_info(e, (key,))
        print(f"모델 목록을 가져오지 못했습니다: {info['error']} | HTTP {info['status'] if info['status'] is not None else '?'} | {info['msg']}")
        return 1
    if not found:
        print("이름에 'pro'가 들어간 모델이 목록에 없습니다.")
        return 0
    print(f"이름에 'pro'가 들어간 모델 {len(found)}개 (--models 에는 'models/' 를 뗀 이름을 쓴다):")
    for m in sorted(found, key=lambda x: x.name):
        acts = getattr(m, "supported_actions", None) or []
        gen = "generateContent 지원" if "generateContent" in acts else ("지원 동작 정보 없음" if not acts else "generateContent 미지원")
        print(f"- {m.name.replace('models/', '', 1)} ({getattr(m, 'display_name', '') or '-'}, {gen})")
    return 0


def main():
    ap = argparse.ArgumentParser(description="답변 모델 비교 (같은 RAG 조건)")
    ap.add_argument("--qa", default=None, help="validation_qa.jsonl 경로 (--list-models 가 아니면 필요)")
    ap.add_argument("--list-models", action="store_true", help="모델 이름 확인: 사용할 수 있는 모델 중 이름에 pro 가 들어간 것만 출력하고 종료")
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

    if args.list_models:
        sys.exit(list_models())
    if not args.qa:
        ap.error("--qa 가 필요합니다 (--list-models 는 예외)")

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

    try:  # 로컬 .env 는 선택이다. Colab에서는 환경변수 GEMINI_API_KEY만으로 동작한다
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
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

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "answer_models.jsonl")
    exp_path = os.path.join(args.out_dir, EXPANSIONS_FILE)
    qid_of = {d["question"]: d["qa_id"] for d in sample}
    stored = load_expansions(exp_path)
    expanded = {q: stored[i] for q, i in qid_of.items() if i in stored}  # 이전 실행에서 저장한 검색어 확장
    orig_expand = generate.expand_query

    def cached_expand(question):  # 문항마다 한 번만 확장 → 모든 모델(오류 행 재시도 포함)이 같은 검색어를 쓴다
        if question not in expanded:
            expanded[question] = orig_expand(question)
            if question in qid_of:
                save_expansion(exp_path, qid_of[question], expanded[question])
        return expanded[question]

    generate.expand_query = cached_expand

    rows = []
    done = load_done(out_path)
    wanted = {(d["qa_id"], m) for d in sample for m in models}
    rows.extend(r for k, r in done.items() if k in wanted)
    print(reuse_note(out_path, done, wanted, models, stored, qid_of.values()))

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
                rec.update(error_info(e, (key, d["question"][:40], d["question"][-40:])))  # 종류·HTTP 상태·정리한 메시지 앞부분 (질문 원문·키 제외)
                kind = gemini_usage.quota_kind(e)
                if kind == "day":
                    stop = "하루 한도(PerDay)"
                elif kind == "credit":
                    stop = "선결제 잔액 소진(AI Studio에서 잔액·결제 상태 확인)"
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
