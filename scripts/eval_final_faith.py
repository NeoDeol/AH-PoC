"""최종 평가 2-2 충실도 n=30 + 2-3 심판 간 일치도 (2026-12-12).

    $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path
    python scripts/eval_final_faith.py gen        # Gemini: LLM 단독·RAG 답변 (eval_faithfulness.cmd_gen, 같은 30문항)
    python scripts/eval_final_faith.py judge      # 1차 심판 Claude Sonnet (eval_faithfulness.cmd_judge, 같은 기준)
    python scripts/eval_final_faith.py report     # → eval/results/faith_n30_final.md
    python scripts/eval_final_faith.py judge2 [--model gemini-4-carbon]  # 2차 심판 Gemini: 같은 문장·같은 기준·같은 자료, 1차 라벨은 보여 주지 않음
    python scripts/eval_final_faith.py agree      # → eval/results/judge_agreement_final.md

- 원자료(청크 원문 포함)는 $AHPOC_DATA_DIR/derived/eval_final/faith_n30_final/ (저장소 밖). 저장소에는 요약 .md만.
- 생성 전에 증례 라벨을 읽고 질의 확장 캐시를 끈다 (실행 조건은 conditions.json과 보고서 머리에 기록).
- 토큰 장부: Gemini는 usage_ledger(태그 20261212_eval), Claude는 derived/usage/claude_usage_20261212_eval.jsonl.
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
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import eval_faithfulness as ef  # noqa: E402
from scripts import local_env, run_conditions  # noqa: E402
from scripts.eval_case_aware import CASE_FRAME  # noqa: E402

os.environ.setdefault("AHPOC_USAGE_TAG", "20261212_eval")
os.environ.setdefault("AHPOC_USAGE_STOP_KRW", "1e15")
os.environ.setdefault("AHPOC_USAGE_CAP_KRW", "1e15")

JUDGE1 = ef.DEFAULT_JUDGE
EFFORT = ef.DEFAULT_EFFORT
JUDGE2_DEFAULT = "gemini-3.8-flash"  # gemini-2.5-pro는 이 계정에서 404(신규 사용자 불가), 다른 Pro 텍스트 모델 없음
J2_FILE = "judgments2_{model}.jsonl"
# 평가 보완(2026-12-12): Pro 계열 재판정. gemini-3.1-pro(-preview)는 이 키에서 404, models.list에도 없음.
# 공식 문서상 Gemini 4 Carbon이 가장 강한 추론 모델(frontier) → 2차 심판 주 결과로 쓴다. 모델별 공개 RPM/RPD가 없어
# 지시받은 Gemini 3.1 Pro 한도(분당 25회, 하루 250회)를 그대로 지킨다.
JUDGE2_PRO = "gemini-4-carbon"
J2_LIMITS = {"gemini-4-carbon": (25, 250), "gemini-4-neon": (25, 250), "gemini-3.1-pro-preview": (25, 250)}


class RateLimiter:
    """분당 rpm회, 이번 실행 하루 rpd회 (호출 시각 기록 → 최근 60초 안 호출 수가 rpm이면 기다림)."""

    def __init__(self, rpm, rpd, used_today=0):
        import threading
        from collections import deque

        self.rpm, self.rpd, self.used = rpm, rpd, used_today
        self.times = deque()
        self.lock = threading.Lock()

    def acquire(self):
        while True:
            with self.lock:
                if self.used >= self.rpd:
                    raise RuntimeError(f"하루 한도 {self.rpd}회 도달")
                now = time.time()
                while self.times and now - self.times[0] >= 60:
                    self.times.popleft()
                if len(self.times) < self.rpm:
                    self.times.append(now)
                    self.used += 1
                    return
                wait = 60 - (now - self.times[0]) + 0.5
            time.sleep(wait)


def calls_today(model):
    """장부(derived/usage/*.jsonl)에서 오늘 이 모델 호출 수."""
    today = time.strftime("%Y-%m-%d")
    n = 0
    for p in local_env.derived_dir("usage").glob("gemini_usage_*.jsonl"):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("model") == model and str(d.get("ts", "")).startswith(today):
                n += int(d.get("calls", 1))
    return n
LABELS = ef.LABELS


def out_dir():
    return local_env.derived_dir("eval_final/faith_n30_final")


def claude_ledger_path():
    return local_env.derived_dir("usage") / "claude_usage_20261212_eval.jsonl"


# ---------------------------------------------------------------------------
def cmd_gen(a):
    ef._env()
    import generate
    from scripts import usage_ledger

    od = out_dir()
    search = local_env.load_search()
    generate.setup(search_fn=search.search)
    usage_ledger.install(generate, task="faith_final_gen")
    run_conditions.load_case_labels()
    run_conditions.ensure_cache_off(generate)
    cond = run_conditions.collect(generate, search)
    (od / "conditions.json").write_text(json.dumps(cond, ensure_ascii=False, indent=1), encoding="utf-8")
    args = SimpleNamespace(out_dir=str(od), questions=None, n=30, seed=0, sleep=0.3, reuse_loaded=True,
                           data_dir=None, bm25_cache=None)
    ef.cmd_gen(args, generate=generate, search=search)
    # 답변 행에 근거 유형을 붙여 둔다 (증례 일반화 집계용; 같은 라벨 판정)
    from backend import evidence as ev
    rows = ef.read_jsonl(od / ef.ANSWERS)
    for r in rows:
        for s in r.get("sources") or []:
            s["evidence_type"] = ev.evidence_type({"src": s.get("src"), "ds": s.get("ds", "esstl"), "c_id": s.get("c_id")})
    with open(od / ef.ANSWERS, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_judge(a):
    """eval_faithfulness.cmd_judge와 같은 대상·같은 심판·같은 프롬프트(ef.judge_one). 스레드 여러 개로 돌리고
    판정 파일 형식도 같다 (judgments_claude-sonnet-5-5_high.jsonl)."""
    ef._env()
    import anthropic
    from scripts.eval_case_aware import judge_parallel

    od = out_dir()
    answers = ef.read_jsonl(od / ef.ANSWERS)
    jpath = od / ef.judgments_file(JUDGE1, EFFORT)
    done = {(r["qid"], r["mode"]) for r in ef.read_jsonl(jpath)}
    todo = [dict(r, sources=src) for r, src in ef.judge_targets(answers) if (r["qid"], r["mode"]) not in done]
    print(f"1차 심판 {JUDGE1} effort {EFFORT}: 대상 {len(todo)}건 (이미 {len(done)}건)")
    extra = {}
    if os.environ.get("ANTHROPIC_WORKSPACE_ID"):
        extra["default_headers"] = {"anthropic-workspace-id": os.environ["ANTHROPIC_WORKSPACE_ID"]}
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=ef.TIMEOUT, max_retries=3, **extra)
    judge_parallel(client, anthropic, JUDGE1, EFFORT, todo, jpath, key=lambda r: {"qid": r["qid"], "mode": r["mode"]},
                   task="faith_final_judge1", workers=a.workers)


# ---------------------------------------------------------------------------
def case_generalization(answers, judgments):
    """RAG 답변에서 증례(T3) 근거만 인용하고 개별 사례 표현이 없는 문장 (eval_case_aware와 같은 정의)."""
    src = {r["qid"]: r for r in answers if r["mode"] == "rag" and not r.get("error")}
    only, gen = 0, []
    for j in judgments:
        if j["mode"] != "rag" or j.get("error"):
            continue
        t3 = {s["num"] for s in src[j["qid"]].get("sources") or [] if s.get("evidence_type") == "T3"}
        for s in j["sentences"]:
            c = set(ef.cited_ids(s))
            if c and c <= t3:
                only += 1
                if not CASE_FRAME.search(ef.strip_citations(s)):
                    gen.append((j["qid"], s))
    return only, gen


def cmd_report(a):
    od = out_dir()
    answers = ef.read_jsonl(od / ef.ANSWERS)
    judgments = ef.read_jsonl(od / ef.judgments_file(JUDGE1, EFFORT))
    rows, cov = ef.flatten(answers, judgments)
    body = ef.summarize(rows, answers, judgments, f"{JUDGE1}, effort {EFFORT}", cov)
    cond = json.loads((od / "conditions.json").read_text(encoding="utf-8"))
    rag = [r for r in answers if r["mode"] == "rag" and not r.get("error") and not r["insufficient"]]
    lens = [len(r["answer"]) for r in rag]
    only, gen = case_generalization(answers, [j for j in judgments if j["qid"] in cov["both"]])
    n_case_src = sum(1 for r in rag for s in r["sources"] if s.get("cited") and s.get("evidence_type") == "T3")
    head = [
        "> 최종 평가 2-2 (2026-12-12). **예전 결과(eval/results/faith_n30_report.md)와 조건이 다름**: 생성 프롬프트에 "
        "근거 유형 표시와 증례 규칙이 들어갔고(1단계), 질의 확장 캐시를 끄고 다시 생성했다. 예전 수치와 직접 비교하지 않는다.",
        "> 같은 30문항, 같은 심판(Claude Sonnet, effort high), 같은 판정 기준(eval_faithfulness.JUDGE_SYSTEM).",
        "",
        run_conditions.markdown(cond),
        "",
    ]
    extra = [
        "", "## 추가 지표 (RAG)", "",
        f"- 답한 RAG 답변 {len(rag)}건, 길이 평균 {statistics.mean(lens):.0f}자, 중앙값 {statistics.median(lens):.0f}자",
        f"- 인용된 근거 중 증례(T3) {n_case_src}개",
        f"- 증례 근거만 인용한 문장 {only}개, 그중 **증례 일반화 문장(개별 사례 표현 없음) {len(gen)}개**",
    ]
    extra += [f"  - `{q}`: {s[:160]}" for q, s in gen]
    extra += [
        "", "## 한계",
        "- 판정 기준 자료가 RAG가 가져온 청크 5개와 같아서 RAG가 구조적으로 유리하다. LLM 단독의 '근거 없음'은 "
        "'검색 상위 5개로 확인되지 않음'이지 환각이라는 뜻이 아니다.",
        "- 이 보고서는 심판 한 명(Claude)의 판정이다. 2차 심판과의 일치도는 judge_agreement_final.md (평가 보완 2026-12-12 변경: 주 2차 심판 Gemini 4 Carbon, 첫 판의 Gemini 3.8 Flash는 보조). 사람이 직접 판정한 결과는 없다.",
        "- 질문 30개 규모라 비율 차이가 작으면 우연일 수 있다.",
    ]
    text = "\n".join(head) + body.replace("심판 신뢰도는 사람 검수 50문장과의 일치도(agree)로 함께 보고한다.",
                                         "심판 신뢰도는 2차 심판(Gemini 3.8 Flash, Pro 사용 불가로 대체)과의 심판 간 일치도로 대신한다 (judge_agreement_final.md).") \
        .replace("- 사람 검수 표본은 (모드, 심판 라벨)별로 고르게 뽑았다. 그래서 심판-사람 일치율은 전체 문장의 일치율 추정치가 아니라 "
                 "라벨별 판정 신뢰도를 보는 값이다.\n", "") + "\n".join(extra) + "\n"
    out = ROOT / "eval" / "results" / "faith_n30_final.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print("저장:", out)


# ---------------------------------------------------------------------------
# 2차 심판 (Gemini: 첫 판 gemini-3.8-flash, 평가 보완 gemini-4-carbon)
# ---------------------------------------------------------------------------
def j2_path(model):
    return out_dir() / J2_FILE.format(model=re.sub(r"[^A-Za-z0-9._-]", "_", model))


def cmd_judge2(a):
    """1차 심판이 판정한 (질문, 모드) 전부를 같은 문장 분할·같은 자료·같은 시스템 프롬프트로 다시 판정한다."""
    ef._env()
    from google import genai
    from google.genai import types
    from scripts import gemini_usage, usage_ledger

    od = out_dir()
    answers = ef.read_jsonl(od / ef.ANSWERS)
    j1 = [j for j in ef.read_jsonl(od / ef.judgments_file(JUDGE1, EFFORT)) if not j.get("error")]
    src = {r["qid"]: r["sources"] for r in answers if r["mode"] == "rag" and not r.get("error")}
    q_of = {r["qid"]: r["question"] for r in answers}
    path = j2_path(a.model)
    done = {(j["qid"], j["mode"]) for j in ef.read_jsonl(path)}
    todo = [j for j in j1 if (j["qid"], j["mode"]) not in done and j["sentences"]]
    print(f"2차 심판 {a.model}: 대상 {len(todo)}건 (이미 {len(done)}건)")
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(timeout=300_000))
    meter = usage_ledger.LedgerMeter("judge2_gemini_pro" if a.model == JUDGE2_DEFAULT else f"judge2_{a.model}")
    rpm, rpd = (a.rpm, a.rpd) if a.rpm else J2_LIMITS.get(a.model, (1000, 10**9))
    limiter = RateLimiter(rpm, rpd, calls_today(a.model))
    print(f"한도: 분당 {rpm}회, 하루 {rpd}회 (오늘 이미 {limiter.used}회)", flush=True)
    cfg = types.GenerateContentConfig(system_instruction=ef.JUDGE_SYSTEM, temperature=0)
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    lock = threading.Lock()

    def one(j):
        sents = j["sentences"]  # 1차 심판과 같은 문장 분할 (인용 표기는 judge_prompt 전에 지운다)
        prompt = ef.judge_prompt(q_of[j["qid"]], src[j["qid"]], [ef.strip_citations(s) for s in sents])
        row = {"qid": j["qid"], "mode": j["mode"], "judge": a.model, "sentences": sents}
        err = None
        for attempt in range(3):
            try:
                limiter.acquire()
                t = time.perf_counter()
                r = client.models.generate_content(model=a.model, contents=prompt, config=cfg)
                um = r.usage_metadata
                tin = getattr(um, "prompt_token_count", 0) or 0
                tout = (getattr(um, "candidates_token_count", 0) or 0) + (getattr(um, "thoughts_token_count", 0) or 0)
                with lock:
                    meter.add(a.model, "judge2", tin, tout, time.perf_counter() - t)
                row["model_resp"] = getattr(r, "model_version", None)
                row["items"] = ef.parse_judgment(r.text or "", len(sents))
                return row, None
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                err = f"parse: {e}"
            except Exception as e:  # noqa: BLE001
                err = type(e).__name__ + ": " + str(e)[:120]
                if "하루 한도" in str(e):
                    return None, err
                time.sleep(65 if ("429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)) else 10 * (attempt + 1))
        return None, err

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one, j): j for j in todo}
        for k, f in enumerate(as_completed(futs), 1):
            j = futs[f]
            row, err = f.result()
            if err:
                print(f"  [{k}/{len(todo)}] {j['qid']}/{j['mode']} 실패 ({err})", flush=True)
                continue
            ef.append_jsonl(path, row)
            print(f"[{k}/{len(todo)}] {j['qid']}/{j['mode']} 문장 {len(row['sentences'])} ({row['model_resp']})", flush=True)


def kappa(a, b):
    return ef.cohen_kappa(a, b)


def cmd_agree(a):
    od = out_dir()
    j1 = {(j["qid"], j["mode"]): j for j in ef.read_jsonl(od / ef.judgments_file(JUDGE1, EFFORT)) if not j.get("error")}
    j2 = {(j["qid"], j["mode"]): j for j in ef.read_jsonl(j2_path(a.model))}
    answers = ef.read_jsonl(od / ef.ANSWERS)
    src = {r["qid"]: r["sources"] for r in answers if r["mode"] == "rag" and not r.get("error")}
    pairs = []
    for key, x in j1.items():
        y = j2.get(key)
        if not y or not x["sentences"]:
            continue
        assert x["sentences"] == y["sentences"], key
        for i, (s, ix, iy) in enumerate(zip(x["sentences"], x["items"], y["items"]), 1):
            pairs.append({"sid": f"{key[0]}/{key[1]}/{i}", "qid": key[0], "mode": key[1], "sentence": s,
                          "l1": ix["label"], "l2": iy["label"], "n1": ix["note"], "n2": iy["note"],
                          "ids1": ix["support_ids"], "ids2": iy["support_ids"]})
    total_targets = sum(len(x["sentences"]) for x in j1.values())
    models = Counter(y.get("model_resp") for y in j2.values())
    cond = json.loads((od / "conditions.json").read_text(encoding="utf-8"))

    def stats(ps):
        l1, l2 = [p["l1"] for p in ps], [p["l2"] for p in ps]
        b1 = ["supported" if x == "supported" else "not" for x in l1]
        b2 = ["supported" if x == "supported" else "not" for x in l2]
        n = len(ps)
        agree = sum(x == y for x, y in zip(l1, l2))
        agree2 = sum(x == y for x, y in zip(b1, b2))
        return {"n": n, "agree": agree, "kappa": kappa(l1, l2), "agree2": agree2, "kappa2": kappa(b1, b2)}

    def fmt(s):
        k1 = "-" if s["kappa"] is None else f"{s['kappa']:.2f}"
        k2 = "-" if s["kappa2"] is None else f"{s['kappa2']:.2f}"
        return (f"{s['n']} | {s['agree']} ({s['agree'] / s['n']:.0%}) | {k1} | "
                f"{s['agree2']} ({s['agree2'] / s['n']:.0%}) | {k2}") if s["n"] else "0 | - | - | - | -"

    L = ["# 심판 간 일치도 (최종 평가 2-3, 2026-12-12)", "",
         "> 두 심판(LLM)의 판정이 얼마나 일치하는지(심판 간 일치도) 본다. **사람이 직접 판정한 결과는 없다.**", "",
         "## 방법", "",
         f"- 1차 심판: Claude Sonnet (`{JUDGE1}`, effort {EFFORT}) — faith_n30_final.md의 판정.",
         f"- 2차 심판: Gemini (요청 모델 `{a.model}`, 응답에 기록된 모델: "
         + ", ".join(f"`{m}` {n}건" for m, n in models.items()) + "), temperature 0.",
         "- 대상: 2-2에서 1차 심판이 판정한 문장 전체 (LLM 단독·RAG 모두). 같은 문장 분할, 같은 판정 기준(시스템 프롬프트 "
         "그대로), 같은 기준 자료(RAG 청크 5개). 2차 심판에게 1차 심판의 라벨은 보여 주지 않았다.",
         "- 결과는 그대로 보고한다 (κ가 낮아도 결과를 바꾸거나 다시 판정하지 않음).",
         f"- 판정 대상 문장 {total_targets}개 중 두 심판 모두 판정한 문장 {len(pairs)}개.", "",
         run_conditions.markdown(cond), "",
         "## 일치도", "",
         "| 범위 | 문장 수 | 5값 일치 | Cohen's κ (5값) | 2값 일치 (지지됨 vs 그 외) | κ (2값) |",
         "|---|---:|---:|---:|---:|---:|",
         f"| 전체 | {fmt(stats(pairs))} |",
         f"| LLM 단독 | {fmt(stats([p for p in pairs if p['mode'] == 'llm']))} |",
         f"| RAG | {fmt(stats([p for p in pairs if p['mode'] == 'rag']))} |",
         "", f"## 혼동행렬 (행: 1차 Claude, 열: 2차 `{a.model}`, 전체)", "",
         "| 1차 \\ 2차 | " + " | ".join(LABELS) + " | 합 |", "|---|" + "---:|" * (len(LABELS) + 1)]
    cm = Counter((p["l1"], p["l2"]) for p in pairs)
    for x in LABELS:
        L.append(f"| {x} | " + " | ".join(str(cm[(x, y)]) for y in LABELS) + f" | {sum(cm[(x, y)] for y in LABELS)} |")
    L.append("| 합 | " + " | ".join(str(sum(cm[(x, y)] for x in LABELS)) for y in LABELS) + f" | {len(pairs)} |")
    for mode, name in (("llm", "LLM 단독"), ("rag", "RAG")):
        ps = [p for p in pairs if p["mode"] == mode]
        c1, c2 = Counter(p["l1"] for p in ps), Counter(p["l2"] for p in ps)
        claims1 = len(ps) - c1["no_claim"]
        claims2 = len(ps) - c2["no_claim"]
        L += ["", f"- {name} 라벨 분포: 1차 " + ", ".join(f"{k} {c1[k]}" for k in LABELS)
              + f" / 2차 " + ", ".join(f"{k} {c2[k]}" for k in LABELS)]
        if claims1 and claims2:
            L.append(f"  - 지지 비율(주장 문장 기준): 1차 {c1['supported'] / claims1:.0%}, 2차 {c2['supported'] / claims2:.0%}")
    dis = [p for p in pairs if p["l1"] != p["l2"]]
    types_ = Counter((p["l1"], p["l2"]) for p in dis)
    L += ["", "## 불일치 유형", "", f"- 불일치 {len(dis)}개. 유형(1차 → 2차)별: "
          + ", ".join(f"{x}→{y} {n}" for (x, y), n in types_.most_common())]
    L += ["", "### 불일치 사례 (유형별로 골라 적음, 문장과 두 심판 메모; 자료 원문은 앞부분 30자만)", ""]
    picked, seen = [], Counter()
    for p in sorted(dis, key=lambda p: (types_[(p["l1"], p["l2"])] * -1, p["sid"])):
        if seen[(p["l1"], p["l2"])] < 3:
            picked.append(p)
            seen[(p["l1"], p["l2"])] += 1
    for p in dis:
        if len(picked) >= 12:
            break
        if p not in picked:
            picked.append(p)
    for p in picked[:max(12, len(picked))][:20]:
        heads = "; ".join(f"[{s['num']}] {s.get('src')} '{(s.get('text') or '')[:30]}…'"
                          for s in src.get(p["qid"], []) if s["num"] in set(p["ids1"]) | set(p["ids2"]))
        L += [f"- `{p['sid']}` 1차 **{p['l1']}** / 2차 **{p['l2']}**",
              f"  - 문장: {ef.strip_citations(p['sentence'])[:200]}",
              f"  - 1차 메모: {p['n1'][:150]}", f"  - 2차 메모: {p['n2'][:150]}"]
        if heads:
            L.append(f"  - 관련 자료: {heads}")
    L += ["", "### 유형 분석", "", "{{ANALYSIS}}", "",
          "## 한계", "",
          "- 사람이 직접 판정하지 않았다. 두 심판이 같은 방향으로 틀리면 일치도가 높아도 판정이 틀릴 수 있다.",
          f"- 2차 심판(`{a.model}`)은 답변을 만든 생성 모델(Gemini Flash Lite)과 같은 계열이라 생성 답변에 유리하게 판정할 수 있다. "
          "다만 LLM 단독과 RAG 두 조건 모두 Gemini가 만든 답변이므로 두 조건의 상대 비교에 주는 영향은 적을 것으로 본다.",
          "- 두 심판 모두 같은 영어 판정 지시문을 받았다. 지시문 자체의 모호함(예: partial과 unsupported의 경계)은 두 심판에 같이 작용한다.",
          ]
    text = "\n".join(L) + "\n"
    out = ROOT / "eval" / "results" / "judge_agreement_final.md"
    sfx = "" if a.model == JUDGE2_DEFAULT else "_" + re.sub(r"[^A-Za-z0-9._-]", "_", a.model)
    tmp = out_dir() / f"judge_agreement_draft{sfx}.md"
    tmp.write_text(text, encoding="utf-8")
    (out_dir() / f"agreement_pairs{sfx}.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.write:
        if out.exists():  # 평가 보완(2026-12-12): 두 2차 심판을 합친 결과 파일을 덮어쓰지 않는다
            sys.exit(f"{out}가 이미 있어 쓰지 않습니다 (초안: {tmp})")
        out.write_text(text, encoding="utf-8")
        print("저장:", out)
    print(text)
    print("초안:", tmp)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "report"):
        sub.add_parser(name)
    jj = sub.add_parser("judge")
    jj.add_argument("--workers", type=int, default=6)
    j2 = sub.add_parser("judge2")
    j2.add_argument("--model", default=JUDGE2_DEFAULT)
    j2.add_argument("--workers", type=int, default=4)
    j2.add_argument("--rpm", type=int, default=0, help="분당 호출 한도 (0 = 모델별 기본값 J2_LIMITS)")
    j2.add_argument("--rpd", type=int, default=0, help="하루 호출 한도")
    ag = sub.add_parser("agree")
    ag.add_argument("--model", default=JUDGE2_DEFAULT)
    ag.add_argument("--write", action="store_true", help="eval/results/judge_agreement_final.md에 쓴다 (유형 분석은 직접 채움)")
    a = ap.parse_args()
    {"gen": cmd_gen, "judge": cmd_judge, "report": cmd_report, "judge2": cmd_judge2, "agree": cmd_agree}[a.cmd](a)


if __name__ == "__main__":
    main()
