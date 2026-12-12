"""증례 일반화 방지 수정(1단계) 전후 비교: 같은 검색 결과로 수정 전·후 답변을 만들고 Claude 심판으로 판정한다.

    $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path
    python scripts/eval_case_aware.py gen --runs 2      # Gemini: 회차마다 질문별 검색 1회 → 수정 전·후 답변
    python scripts/eval_case_aware.py judge             # Claude Sonnet 문장 판정 (eval_faithfulness와 같은 심판·기준)
    python scripts/eval_case_aware.py report            # 지표·판정 → eval/results/case_aware_final.md

설계
- 질문: eval_faithfulness의 n=30 (stability_set seed 0). 지난 59건 점검과 같은 질문.
- 짝 비교: 회차·질문마다 검색(질의 확장 포함)을 한 번만 하고, 같은 청크로 수정 전(CASE_AWARE=False)과
  수정 후(True) 답변을 만든다. 질의 확장은 결정적이지 않아 조건마다 따로 검색하면 청크 차이가 프롬프트 효과를 가린다.
- 질의 확장 캐시는 끈다 (회차마다 확장을 새로 한다). 증례 라벨은 AHPOC_DATA_DIR/case_labels.json.
- RAG만 비교한다 (LLM 단독 답변은 이 수정과 무관).
지표 정의 (실행 전에 정함)
- 주장 문장 = 심판 라벨이 no_claim이 아닌 문장
- 지지 비율 = supported / 주장 문장
- 근거 없는 문장 비율 = (unsupported + contradicted) / 주장 문장
- 자료에 없는 수치·약물·병명 = 심판 unsupported_terms 개수 합
- 인용 정확도 = 인용 번호가 붙은 주장 문장 중 인용 번호가 심판 support_ids와 겹치는 비율
- 답변 길이 = 답한(보류 아닌) 답변의 글자 수 (평균, 중앙값)
- 보류 비율 = 보류 답변 / 30 (no_evidence는 조건에 따라 달라질 수 있고, not_answerable·low_score는 검색 공유로 두 조건이 같다)
- 증례 일반화 문장 = 인용 번호가 모두 증례(T3) 근거인 문장 중 "사례·증례·보고" 같은 개별 사례 표현이 없는 문장.
  (증례만 인용한 문장 수도 함께 센다. 수정 후 "~사례가 보고되었습니다 [4]"는 일반화가 아니므로 빼야 공정하다)
- 두 회차 값의 평균으로 판정한다. 회차별 값도 함께 적는다.
되돌리기 조건 (하나라도 해당하면 되돌림): 지지 비율 3%p 넘게 하락 / 근거 없는 문장 비율 증가 /
  평균 길이 20% 넘게 감소 / 보류 비율 증가
결과 원자료(청크 원문 포함): $AHPOC_DATA_DIR/derived/eval_final/case_aware/ (저장소 밖)
"""

import argparse
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import eval_faithfulness as ef  # noqa: E402
from scripts import local_env, run_conditions  # noqa: E402

ANS = "answers.jsonl"
JUDG = "judgments.jsonl"
CONDS = ("before", "after")
COND_KO = {"before": "수정 전", "after": "수정 후"}
CASE_FRAME = re.compile(r"사례|증례|보고(?:되|된|됐|한|하)|한\s*환자|환자\s*\d|case|report", re.I)


def out_dir():
    return local_env.derived_dir("eval_final/case_aware")


def claude_ledger(row):
    p = local_env.derived_dir("usage") / "claude_usage_20261212_eval.jsonl"
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
def cmd_gen(args):
    ef._env()
    os.environ.setdefault("AHPOC_USAGE_TAG", "20261212_eval")
    os.environ.setdefault("AHPOC_USAGE_STOP_KRW", "1e15")  # 이번 작업은 비용 상한 없음 (토큰 장부만 기록)
    os.environ.setdefault("AHPOC_USAGE_CAP_KRW", "1e15")
    import generate
    from backend import evidence as ev
    from scripts import usage_ledger

    od = out_dir()
    path = od / ANS
    done = {(r["run"], r["qid"], r["cond"]) for r in ef.read_jsonl(path) if not r.get("error")}
    qs = ef.load_questions(None, 30, 0)
    t0 = time.perf_counter()
    search = local_env.load_search()
    print(f"검색 로드 {time.perf_counter() - t0:.0f}s")
    generate.setup(search_fn=search.search)
    usage_ledger.install(generate, task="case_aware_compare")
    run_conditions.load_case_labels()
    run_conditions.ensure_cache_off(generate)
    cond = run_conditions.collect(generate, search, {"runs": args.runs})
    (od / "conditions.json").write_text(json.dumps(cond, ensure_ascii=False, indent=1), encoding="utf-8")

    real_retrieve = generate._retrieve
    n_case_prompt = 0
    for run in range(1, args.runs + 1):
        for i, q in enumerate(qs, 1):
            todo = [c for c in CONDS if (run, q["qid"], c) not in done]
            if not todo:
                continue
            try:
                got = real_retrieve(q["question"])
            except Exception as e:  # noqa: BLE001
                for c in todo:
                    ef.append_jsonl(path, {"run": run, "qid": q["qid"], "cond": c, "error": generate._err_label(e)})
                continue
            chunks = got[0]
            has_case = any(ev.evidence_type(c) == "T3" for c in chunks)
            n_case_prompt += has_case
            for c in todo:
                generate.CASE_AWARE = c == "after"
                generate._retrieve = lambda question, k=generate.K, lang=None, _g=got: _g  # 같은 청크 재사용
                row = {"run": run, "qid": q["qid"], "question": q["question"], "cond": c, "model": generate.MODEL,
                       "case_in_chunks": has_case}
                try:
                    r = generate.answer(q["question"], mode="rag")
                    row.update(
                        answer=r["answer"], insufficient=r["insufficient"], reason=r["reason"], top_score=r["top_score"],
                        queries=r.get("queries"),
                        sources=[{"num": s["num"], "src": s.get("src"), "ds": s.get("ds"), "c_id": s.get("c_id"),
                                  "cited": s.get("cited", False), "evidence_type": ev.evidence_type(s),
                                  "text": (s.get("text") or "")[:ef.CHUNK_CHARS]} for s in r["sources"]],
                    )
                except Exception as e:  # noqa: BLE001
                    row["error"] = generate._err_label(e)
                finally:
                    generate._retrieve = real_retrieve
                    generate.CASE_AWARE = True
                ef.append_jsonl(path, row)
                time.sleep(args.sleep)
            print(f"[회차 {run}] [{i}/{len(qs)}] {q['qid']} 증례 청크 {'있음' if has_case else '없음'}", flush=True)
    print(f"증례(T3) 청크가 들어간 검색 결과 {n_case_prompt}건 (이번 실행). 저장: {path}")


# ---------------------------------------------------------------------------
def cmd_judge(args):
    ef._env()
    import anthropic

    od = out_dir()
    answers = [r for r in ef.read_jsonl(od / ANS) if not r.get("error")]
    jpath = od / JUDG
    done = {(j["run"], j["qid"], j["cond"]) for j in ef.read_jsonl(jpath)}
    todo = [r for r in answers if not r["insufficient"] and (r["run"], r["qid"], r["cond"]) not in done]
    print(f"판정 대상 {len(todo)}건 (이미 {len(done)}건), 심판 {args.model} effort {args.effort}")
    extra = {}
    if os.environ.get("ANTHROPIC_WORKSPACE_ID"):
        extra["default_headers"] = {"anthropic-workspace-id": os.environ["ANTHROPIC_WORKSPACE_ID"]}
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=ef.TIMEOUT, max_retries=3, **extra)
    judge_parallel(client, anthropic, args.model, args.effort, todo, jpath,
                   key=lambda r: {"run": r["run"], "qid": r["qid"], "cond": r["cond"]},
                   task="case_aware_judge", workers=args.workers)


def judge_parallel(client, anthropic, model, effort, todo, jpath, key, task, workers=6):
    """ef.judge_one을 스레드 여러 개로 돌린다. 결과 행 형식은 eval_faithfulness의 판정 파일과 같다(+ key 필드)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    lock = threading.Lock()
    n = [0]

    def one(r):
        sents = ef.split_sentences(r["answer"])
        row = dict(key(r), judge=model, effort=effort, sentences=sents)
        if not sents:
            row["items"] = []
            return row, None
        t = time.perf_counter()
        try:
            items, meta = ef.judge_one(client, anthropic, model, effort, r["question"], r["sources"], sents)
        except ef.Stop as e:
            return None, f"Stop: {e}"
        with lock:
            claude_ledger({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": task,
                           "model": meta.get("model") or model, "in": meta["in"], "out": meta["out"],
                           "dt": round(time.perf_counter() - t, 2)})
        if items is None:
            if meta["error"] != "refusal":
                return None, meta["error"]
            row["error"] = "refusal"
        row.update(items=items, stop_reason=meta.get("stop_reason"), model_resp=meta.get("model"))
        return row, None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, r): r for r in todo}
        for f in as_completed(futs):
            r = futs[f]
            row, err = f.result()
            with lock:
                n[0] += 1
                if row is None:
                    print(f"  [{n[0]}/{len(todo)}] {key(r)} 실패 ({err}) → 다시 실행하면 재시도", flush=True)
                    continue
                ef.append_jsonl(jpath, row)
                print(f"[{n[0]}/{len(todo)}] {key(r)} 문장 {len(row['sentences'])}", flush=True)


# ---------------------------------------------------------------------------
def case_sentences(answer_row, sentences):
    """→ [(문장, 증례만 인용?, 개별 사례 표현 있음?)]"""
    t3 = {s["num"] for s in answer_row.get("sources") or [] if s.get("evidence_type") == "T3"}
    out = []
    for s in sentences:
        cites = set(ef.cited_ids(s))
        only_case = bool(cites) and cites <= t3
        out.append((s, only_case, bool(CASE_FRAME.search(ef.strip_citations(s)))))
    return out


def metrics(answers, judgments, run=None, cond=None):
    A = [r for r in answers if (run is None or r["run"] == run) and r["cond"] == cond]
    J = {(j["run"], j["qid"]): j for j in judgments if j["cond"] == cond and (run is None or j["run"] == run)
         and not j.get("error")}
    answered = [r for r in A if not r["insufficient"]]
    lab = Counter()
    terms = cite_n = cite_ok = 0
    gen_rows, only_case_n = [], 0
    missing = 0
    for r in answered:
        j = J.get((r["run"], r["qid"]))
        if not j:
            missing += 1
            continue
        for s, it in zip(j["sentences"], j["items"]):
            lab[it["label"]] += 1
            terms += len(it["unsupported_terms"])
            cites = ef.cited_ids(s)
            if cites and it["label"] != "no_claim":
                cite_n += 1
                cite_ok += bool(set(cites) & set(it["support_ids"]))
        for s, only_case, framed in case_sentences(r, j["sentences"]):
            if only_case:
                only_case_n += 1
                if not framed:
                    gen_rows.append({"run": r["run"], "qid": r["qid"], "sentence": s})
    claims = sum(lab.values()) - lab["no_claim"]
    lens = [len(r["answer"]) for r in answered]
    return {
        "n": len(A), "answered": len(answered), "abstain": len(A) - len(answered),
        "abstain_reasons": dict(Counter(r["reason"] for r in A if r["insufficient"])),
        "sentences": sum(lab.values()), "claims": claims, "labels": dict(lab),
        "supported": lab["supported"] / claims if claims else None,
        "ungrounded": (lab["unsupported"] + lab["contradicted"]) / claims if claims else None,
        "terms": terms, "cite_n": cite_n, "cite_acc": cite_ok / cite_n if cite_n else None,
        "len_mean": statistics.mean(lens) if lens else None, "len_median": statistics.median(lens) if lens else None,
        "abstain_rate": (len(A) - len(answered)) / len(A) if A else None,
        "only_case": only_case_n, "generalized": len(gen_rows), "gen_rows": gen_rows, "judge_missing": missing,
    }


def mean2(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def decide(b, a):
    """b, a: 회차 평균 지표 → (되돌림?, [사유])"""
    reasons = []
    if a["supported"] < b["supported"] - 0.03:
        reasons.append(f"지지 비율 {b['supported']:.1%} → {a['supported']:.1%} (3%p 넘게 하락)")
    if a["ungrounded"] > b["ungrounded"]:
        reasons.append(f"근거 없는 문장 비율 {b['ungrounded']:.1%} → {a['ungrounded']:.1%} (증가)")
    if a["len_mean"] < b["len_mean"] * 0.8:
        reasons.append(f"평균 길이 {b['len_mean']:.0f} → {a['len_mean']:.0f}자 (20% 넘게 감소)")
    if a["abstain_rate"] > b["abstain_rate"]:
        reasons.append(f"보류 비율 {b['abstain_rate']:.1%} → {a['abstain_rate']:.1%} (증가)")
    return bool(reasons), reasons


def cmd_report(args):
    od = out_dir()
    answers = [r for r in ef.read_jsonl(od / ANS) if not r.get("error")]
    errors = [r for r in ef.read_jsonl(od / ANS) if r.get("error")]
    judgments = ef.read_jsonl(od / JUDG)
    cond = json.loads((od / "conditions.json").read_text(encoding="utf-8"))
    runs = sorted({r["run"] for r in answers})
    per = {(run, c): metrics(answers, judgments, run, c) for run in runs for c in CONDS}
    keys = ("supported", "ungrounded", "terms", "cite_acc", "len_mean", "len_median", "abstain_rate",
            "only_case", "generalized", "claims", "sentences", "answered")
    avg = {c: {k: mean2([per[(run, c)][k] for run in runs]) for k in keys} for c in CONDS}
    revert, reasons = decide(avg["before"], avg["after"])

    def f(k, v):
        if v is None:
            return "-"
        if k in ("supported", "ungrounded", "cite_acc", "abstain_rate"):
            return f"{v:.1%}"
        if k in ("len_mean", "len_median"):
            return f"{v:.0f}"
        return f"{v:g}" if isinstance(v, float) else str(v)

    names = {"supported": "지지 문장 비율", "ungrounded": "근거 없는 문장 비율 (근거 없음+모순)",
             "terms": "자료에 없는 수치·약물·병명 (심판)", "cite_acc": "인용 정확도", "len_mean": "답변 길이 평균 (자)",
             "len_median": "답변 길이 중앙값 (자)", "abstain_rate": "보류 비율 (30문항 기준)",
             "only_case": "증례 근거만 인용한 문장", "generalized": "증례 일반화 문장 (개별 사례 표현 없음)",
             "claims": "주장 문장", "sentences": "전체 문장", "answered": "답한 질문"}
    L = ["# 증례 일반화 방지 수정 전후 비교 (1단계)", "",
         "- 질문: 충실도 평가 n=30과 같은 30문항 (stability_set seed 0). RAG만.",
         f"- 회차 {len(runs)}회. 회차·질문마다 검색을 한 번 하고 같은 청크로 수정 전·후 답변을 만들었다 (짝 비교).",
         "- 심판: Claude Sonnet (claude-sonnet-5-5, effort high), 충실도 평가와 같은 판정 기준·프롬프트. "
         "심판에게는 근거 유형 표시 없이 예전 형식의 자료와 인용을 지운 문장을 보냈다.",
         "- 판정은 회차 평균으로 한다. 되돌리기 조건: 지지 비율 3%p 넘게 하락 / 근거 없는 문장 비율 증가 / "
         "평균 길이 20% 넘게 감소 / 보류 비율 증가 (하나라도 해당하면 되돌림).", "",
         run_conditions.markdown(cond), "",
         "## 지표 (회차 평균)", "", "| 지표 | 수정 전 | 수정 후 |", "|---|---:|---:|"]
    for k in keys:
        L.append(f"| {names[k]} | {f(k, avg['before'][k])} | {f(k, avg['after'][k])} |")
    L += ["", "## 회차별", "", "| 지표 | " + " | ".join(f"{run}회 {COND_KO[c]}" for run in runs for c in CONDS) + " |",
          "|---|" + "---:|" * (len(runs) * 2)]
    for k in keys:
        L.append(f"| {names[k]} | " + " | ".join(f(k, per[(run, c)][k]) for run in runs for c in CONDS) + " |")
    ab = {f"{run}회 {COND_KO[c]}": per[(run, c)]["abstain_reasons"] for run in runs for c in CONDS}
    L += ["", "- 보류 사유: " + "; ".join(f"{k} {v or '없음'}" for k, v in ab.items())]
    miss = sum(per[k]["judge_missing"] for k in per)
    if miss or errors:
        L.append(f"- 판정 누락 {miss}건, 생성 오류 {len(errors)}건")
    L += ["", "## 판정", "", f"**{'되돌림' if revert else '유지'}**", ""]
    L += [f"- {x}" for x in reasons] if reasons else ["- 되돌리기 조건 4가지 모두 해당 없음."]
    L += ["", "## 증례 일반화 문장 (자동 판정, 직접 확인용)", ""]
    for run in runs:
        for c in CONDS:
            for g in per[(run, c)]["gen_rows"]:
                L.append(f"- {run}회 {COND_KO[c]} `{g['qid']}`: {g['sentence'][:160]}")
    text = "\n".join(L) + "\n"
    out = ROOT / "eval" / "results" / "case_aware_final.md"
    if out.exists() and not args.overwrite:
        out = out.with_name(f"case_aware_final_{time.strftime('%H%M%S')}.md")
    out.write_text(text, encoding="utf-8")
    (od / "metrics.json").write_text(json.dumps({"per": {f"{k[0]}_{k[1]}": v for k, v in per.items()}, "avg": avg,
                                                  "revert": revert, "reasons": reasons}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    print(text)
    print("저장:", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--runs", type=int, default=2)
    g.add_argument("--sleep", type=float, default=0.3)
    j = sub.add_parser("judge")
    j.add_argument("--model", default=ef.DEFAULT_JUDGE)
    j.add_argument("--effort", default=ef.DEFAULT_EFFORT)
    j.add_argument("--workers", type=int, default=6)
    r = sub.add_parser("report")
    r.add_argument("--overwrite", action="store_true", help="eval/results/case_aware_final.md를 이 작업에서 다시 만들 때")
    a = ap.parse_args()
    {"gen": cmd_gen, "judge": cmd_judge, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
