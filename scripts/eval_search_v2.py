"""
검색 평가 v2 준비 스크립트 (B의 v2 흐름: 확장 → 검색 → MIN_SCORE 보류)

하위 명령
    none-eval   확장 프롬프트(v2)의 NONE 판정 평가 — Gemini 호출은 검색어 확장뿐 (답변 생성 없음)
                (a) 의학 질문이 NONE으로 잘못 빠지는 비율: dev 평가셋 + 구어체 증상 세트(안정성셋)
                (b) 무관·병원행정 질문을 NONE으로 잡는 비율: eval/data/none_set_v1.jsonl (범주별, 경계 사례 포함)
    gate-sweep  MIN_SCORE 후보값별 보류 진단 — 확장·검색만 쓰고 답변 생성은 하지 않는다
                의학 질문 보류율, 보류된 질문 중 실제로는 답할 수 있었던 비율(상위 5개 청크에 관련 청크가 있었나),
                무관 질문 통과율, 최고 코사인 점수 분포(히스토그램)

공통 옵션
    --out-dir DIR   확장 캐시(프롬프트 해시가 붙은 파일)·결과 보고서를 두는 폴더 (Colab: Drive results/ 아래 새 폴더)
    --qa-jsonl F    dev 질문을 읽을 validation_qa.jsonl (없으면 --qa-dir 의 원본 폴더). eval/questions.json 의 dev 키로 고른다
    --dry-run       Gemini·검색을 쓰지 않고 예상 호출 수·비용만 출력
    --max-cost USD  예상 비용이 넘으면 실행하지 않고(종료 코드 3), 실행 중 추정 누적 비용이 넘어도 중단 (기본 1)

규칙: 사용자 원문을 쓰지 않는다 (평가셋·합성 질문만). 질문 원문은 결과표에만 나오고 별도 로그를 남기지 않는다.
키는 환경변수 GEMINI_API_KEY 로만 읽고 출력하지 않는다.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_search as es  # noqa: E402
import gemini_usage  # noqa: E402

NONE_SET_PATH = ROOT / "eval" / "data" / "none_set_v1.jsonl"
EXPAND_TOKENS = (360, 30)  # 확장 호출 1회 토큰 (입력, 출력): scripts/eval_answer_models.py 의 Colab 실측값
DEFAULT_SWEEP = [round(0.40 + 0.05 * i, 2) for i in range(6)]  # 0.40 … 0.65
BINS = [round(0.05 * i, 2) for i in range(21)]  # 0.00 … 1.00
NONE_STATUS = ("none", "refused_text")  # 확장 단계에서 바로 보류 (es.expansion_abstains 와 같다)


# ---------------------------------------------------------------------------
# 평가셋 읽기
# ---------------------------------------------------------------------------
def load_none_set(path=NONE_SET_PATH):
    """→ [{"id", "category", "expected": "NONE"|"EXPAND", "question", "rationale"}]"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for no, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("expected") not in ("NONE", "EXPAND"):
                raise ValueError(f"{path.name} {no}번째 줄: expected 는 NONE 또는 EXPAND")
            for k in ("id", "category", "question", "rationale"):
                if not r.get(k):
                    raise ValueError(f"{path.name} {no}번째 줄: {k} 가 없습니다")
            rows.append(r)
    return rows


def match_dev_rows(rows, dev_keys):
    """validation_qa.jsonl 행들에서 eval/questions.json 의 dev 키("esstl:626405")에 해당하는 행을 찾는다.
    행에 ds 가 있으면 ds 까지, 없으면 qa_id 만으로 찾되 같은 qa_id 가 둘 이상이면 모호하다고 보고한다 (추측하지 않는다).
    → ({키: 행}, 없는 키 목록, 모호한 키 목록)"""
    by_id = {}
    for r in rows:
        by_id.setdefault(str(r["qa_id"]), []).append(r)
    found, missing, ambiguous = {}, [], []
    for key in dev_keys:
        ds, _, qid = key.partition(":")
        cands = by_id.get(qid, [])
        if any("ds" in r for r in cands):
            cands = [r for r in cands if str(r.get("ds")) == ds]
        if not cands:
            missing.append(key)
        elif len(cands) > 1:
            ambiguous.append(key)
        else:
            found[key] = cands[0]
    return found, missing, ambiguous


def load_dev(a):
    """→ [(qkey, 검색 질의, rec)]  검색 질의는 es.query_of (객관식은 보기를 뗀 지문, 500자 제한)"""
    if getattr(a, "qa_jsonl", None):
        keys = es._read_json(es.QUESTIONS_PATH)["dev"]
        with open(a.qa_jsonl, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        found, missing, ambiguous = match_dev_rows(rows, keys)
        if missing or ambiguous:
            raise SystemExit(f"dev {len(keys)}문항 중 jsonl 에서 못 찾은 것 {len(missing)}개, qa_id 가 겹쳐 고를 수 없는 것 {len(ambiguous)}개 "
                             f"(예: {(missing + ambiguous)[:3]}). --qa-dir 로 원본 폴더를 주거나 jsonl 에 ds 필드를 넣으세요.")
        out = []
        for k in keys:
            r = found[k]
            rec = {"qa_id": r["qa_id"], "ds": r.get("ds") or k.split(":")[0], "q_type": int(r["q_type"]),
                   "domain": r.get("domain"), "question": r["question"], "answer": str(r["answer"])}
            out.append((k, es.query_of(rec), rec))
        return out
    return es.load_split("dev", a.qa_dir)


def build_sets(a, with_neg=True):
    """→ {"dev": [(id, 질의)], "stability": [(id, 질의)], "offtopic_nonmed": [...], "offtopic_near": [...], "none_set": [행]}"""
    dev = [(k, q) for k, q, _ in load_dev(a)]
    stab = [(k, t) for k, t, _ in es.load_stability()]
    out = {"dev": dev, "stability": stab}
    if with_neg:
        off = es.load_offtopic()
        out["offtopic_nonmed"] = [(k, t) for k, t, kd in off if kd == "nonmed"]
        out["offtopic_near"] = [(k, t) for k, t, kd in off if kd == "near"]
    out["none_set"] = load_none_set()
    return out


# ---------------------------------------------------------------------------
# 비용 가드 (eval_answer_models.py 와 같은 방식: 예상 출력 → 한도 초과면 실행하지 않음 → 실행 중에도 누적 비용 상한)
# ---------------------------------------------------------------------------
def estimate_cost(n_calls, model):
    c = gemini_usage.cost_usd(model, *EXPAND_TOKENS)
    return None if c is None else n_calls * c


def guard(a, need, model, label):
    """예상 호출·비용을 출력하고, 한도를 넘으면 종료 코드 3으로 나간다. → 예상 비용 (모르면 None)"""
    est = estimate_cost(len(need), model)
    cost_txt = "단가 미등록 모델이라 비용 추정 불가" if est is None else f"예상 비용 약 ${est:.3f} (확장 호출당 입력 {EXPAND_TOKENS[0]}·출력 {EXPAND_TOKENS[1]}토큰 가정, 요금은 제3자 인용값)"
    print(f"## {label}: 확장 캐시에 없는 질의 {len(need)}개 → 예상 Gemini 호출 {len(need)}회 (검색어 확장만, 답변 생성 없음). {cost_txt}")
    if est is not None and est > a.max_cost:
        print(f"※ 예상 비용 ${est:.2f} 가 한도 ${a.max_cost:.2f} 를 넘어 실행하지 않습니다 (--max-cost 를 올리거나 --sets 를 줄이세요).")
        raise SystemExit(3)
    return est


def prepare_cache(a, texts, label):
    """확장 캐시를 읽고 필요한 호출 수·비용을 출력한다. dry-run 이면 여기서 끝낸다.
    → (모델 이름, 없는 질의 목록) 또는 dry-run 이면 SystemExit(0)"""
    es.OUT_DIR = Path(a.out_dir)
    model = a.model or es._default_model()   # 모델을 주면 .env 를 읽지 않는다 (--dry-run 은 키가 필요 없다)
    cache = es.load_expansions_none(model)
    need = [t for t in dict.fromkeys(texts) if es.sha1(t) not in cache]
    guard(a, need, model, label)
    if a.dry_run:
        print("--dry-run: 여기서 종료합니다.")
        raise SystemExit(0)
    return model, need


def fill_cache(a, need, model):
    """없는 질의를 확장해 캐시에 채운다. 비용 상한(--max-cost)에 닿으면 중단. → 중단 이유 또는 None"""
    if not need:
        return None
    gen = es.setup_gemini(model)
    meter = gemini_usage.Meter()
    gemini_usage.install(gen, meter, budget_usd=a.max_cost)
    calls, why = es.fetch_expansions(gen, need, sleep=a.sleep, stop_on=(gemini_usage.BudgetExceeded,))
    for line in meter.summary_lines(n_items=None):
        print(line)
    left = [t for t in need if es.sha1(t) not in es.load_expansions_none(model)]
    print(f"- 확장 호출 {calls}회, 아직 없는 질의 {len(left)}개" + (f" (중단 이유: {why})" if why else ""))
    return why if left else None


# ---------------------------------------------------------------------------
# none-eval
# ---------------------------------------------------------------------------
def classify(entry):
    """확장 캐시 항목 → "NONE" | "EXPAND" | "BAD"(응답 이상: 서비스는 원 질문으로 검색) | None(캐시 없음)"""
    if entry is None:
        return None
    if es.expansion_abstains(entry):
        return "NONE"
    return "BAD" if entry["status"] == "bad" else "EXPAND"


def none_eval_report(sets, cache, only=None):
    """캐시에 있는 확장 결과로 보고서 줄을 만든다 (Gemini 호출 없음). → 줄 목록"""
    only = only or ("dev", "stability", "none_set")
    sh = es.sha1
    ent = lambda q: cache.get(sh(q))
    L = ["## 확장 프롬프트(v2) NONE 평가", "",
         f"프롬프트 해시 {es.prompt_ver(es._none_prompt_text())} (generate.SYS_QUERY). NONE = 검색 없이 보류, 확장 실패 = 응답 형식 이상으로 원 질문만 검색([원 질문]).", ""]
    if "dev" in only or "stability" in only:
        L += ["### (a) 의학 질문이 NONE으로 잘못 빠지는 비율 (0에 가까워야 함)", "",
              "| 묶음 | 질문 수 | 확장 완료 | NONE | NONE 비율 | 확장 실패([원 질문]) | 캐시 없음 |", "|---|---|---|---|---|---|---|"]
        lost = {}
        for name in ("dev", "stability"):
            if name not in only:
                continue
            items = sets[name]
            cls = [(i, q, classify(ent(q))) for i, q in items]
            done = [c for c in cls if c[2] is not None]
            nn = [c for c in cls if c[2] == "NONE"]
            bad = sum(c[2] == "BAD" for c in cls)
            rate = f"{len(nn) / len(done):.1%}" if done else "-"
            label = {"dev": "dev 의학 질문 (평가셋)", "stability": "구어체 증상 질문 (안정성셋)"}[name]
            L.append(f"| {label} | {len(items)} | {len(done)} | {len(nn)} | {rate} | {bad} | {len(items) - len(done)} |")
            lost[name] = nn
        if "dev" in lost:
            L += ["", f"dev 에서 NONE 으로 빠진 qa_id ({len(lost['dev'])}개): " + (", ".join(i for i, _q, _c in lost["dev"]) or "없음")]
        if "stability" in lost:
            L += ["", f"구어체 세트에서 NONE 으로 빠진 질문 ({len(lost['stability'])}개; 합성 질문):"]
            L += [f"- {i}: {q}" for i, q, _c in lost["stability"]] or ["- 없음"]
        L.append("")
    if "none_set" in only:
        rows = sets["none_set"]
        L += [f"### (b) 무관·병원행정 질문 NONE 판정 — eval/data/none_set_v1.jsonl ({len(rows)}개, 합성)", "",
              "| 범주 | 기대 | 문항 | 정답 | 정답률 | 확장 실패([원 질문]) | 캐시 없음 |", "|---|---|---|---|---|---|---|"]
        cats = list(dict.fromkeys((r["category"], r["expected"]) for r in rows))
        wrong_none, missed_none = [], []
        tot = Counter()
        for cat, exp in cats:
            rs = [r for r in rows if r["category"] == cat]
            res = [(r, classify(ent(r["question"]))) for r in rs]
            done = [(r, c) for r, c in res if c is not None]
            ok = [(r, c) for r, c in done if (c == "NONE") == (exp == "NONE")]
            bad = sum(c == "BAD" for _r, c in res)
            for r, c in done:
                if (c == "NONE") != (exp == "NONE"):
                    (wrong_none if exp == "EXPAND" else missed_none).append((r, c))
            tot["n"] += len(rs); tot["done"] += len(done); tot["ok"] += len(ok); tot["bad"] += bad
            L.append(f"| {cat} | {exp} | {len(rs)} | {len(ok)}/{len(done)} | "
                     f"{(f'{len(ok) / len(done):.0%}' if done else '-')} | {bad} | {len(rs) - len(done)} |")
        for exp in ("NONE", "EXPAND"):
            rs = [(r, classify(ent(r["question"]))) for r in rows if r["expected"] == exp]
            done = [(r, c) for r, c in rs if c is not None]
            ok = sum((c == "NONE") == (exp == "NONE") for _r, c in done)
            L.append(f"| **기대 {exp} 전체** | {exp} | {len(rs)} | {ok}/{len(done)} | {(f'{ok / len(done):.0%}' if done else '-')} | "
                     f"{sum(c == 'BAD' for _r, c in rs)} | {len(rs) - len(done)} |")
        L += ["", f"- 전체 정답률 {tot['ok']}/{tot['done']}" + (f" ({tot['ok'] / tot['done']:.0%})" if tot["done"] else "")
              + f", 확장 실패([원 질문]) {tot['bad']}건", "",
              f"**NONE 오분류 — 의학(EXPAND) 질문이 NONE 으로 빠짐 ({len(wrong_none)}개, 경계 사례 포함. 0이어야 함)**", ""]
        L += [f"- [{r['category']}] {r['id']} {r['question']} — 근거: {r['rationale']}" for r, _c in wrong_none] or ["- 없음"]
        L += ["", f"**NONE 오분류 — 무관(NONE) 질문이 검색으로 넘어감 ({len(missed_none)}개)**", ""]
        L += [f"- [{r['category']}] {r['id']} {r['question']} — 확장 결과 {c} — 근거: {r['rationale']}" for r, c in missed_none] or ["- 없음"]
    return L


def cmd_none_eval(a):
    wanted = [s for s in a.sets.split(",") if s]
    unknown = set(wanted) - {"dev", "stability", "none_set"}
    if unknown:
        raise SystemExit(f"--sets 는 dev, stability, none_set 중에서 고르세요 (모르는 값 {sorted(unknown)})")
    sets = build_sets(a, with_neg=False)
    texts = [q for name in wanted for q in ([r["question"] for r in sets[name]] if name == "none_set" else [q for _i, q in sets[name]])]
    model, need = prepare_cache(a, texts, "none-eval")
    why = fill_cache(a, need, model)
    cache = es.load_expansions_none(model)
    lines = none_eval_report(sets, cache, tuple(wanted))
    text = "\n".join(lines)
    print("\n" + text)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report_none_eval.md").write_text(text + "\n", encoding="utf-8")
    print(f"\n저장: {out / 'report_none_eval.md'}")
    sys.exit(4 if why else 0)


# ---------------------------------------------------------------------------
# gate-sweep
# ---------------------------------------------------------------------------
def histogram(tops, bins=BINS):
    """최고 코사인 점수 목록 → 구간별 개수 [(lo, hi, n)] (hi 는 포함하지 않음, 마지막 구간만 1.0 포함)"""
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        last = hi == bins[-1]
        out.append((lo, hi, sum(lo <= t < hi or (last and t == hi) for t in tops)))
    return out


def held(r, t):
    """보류 판정: NONE 이거나 최고 코사인이 임계값 미만"""
    return r["none"] or r["top"] < t


def answerable(r, judg, qh):
    """상위 5개 청크 중 관련(판정 ≥ 1)이 있었나 → True | False | None(판정 안 된 청크가 있어 확정 못 함)"""
    gs = [judg.get((qh, h)) for h in r["hashes"]]
    if any((g or 0) >= 1 for g in gs):
        return True
    return False if all(g is not None for g in gs) and gs else None


def sweep_report(groups, sweep, judg=None, dev_qh=None, stab_groups=None):
    """groups: {이름: [{"id", "top", "none", "hashes"}]} (dev, stability, offtopic_nonmed, offtopic_near, none_set_none)
    → 보고서 줄 목록 (Gemini·검색 없음)"""
    L = ["## MIN_SCORE 진단 (확장 → 검색 → 보류, 답변 생성 없음)", "",
         "보류 = 확장이 NONE 이거나 합친 상위 5개의 최고 코사인 < MIN_SCORE (서비스 generate.answer 와 같다). NONE 인 질의는 검색하지 않아 점수가 없다.", ""]
    L += ["### 최고 코사인 점수 분포 (구간별 개수, NONE 제외)", "",
          "| 구간 | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    hs = {g: histogram([r["top"] for r in rs if not r["none"]]) for g, rs in groups.items()}
    for i, (lo, hi, _n) in enumerate(histogram([])):
        L.append(f"| {lo:.2f}–{hi:.2f} | " + " | ".join(str(hs[g][i][2]) for g in groups) + " |")
    L.append("| NONE(검색 안 함) | " + " | ".join(str(sum(r["none"] for r in rs)) for rs in groups.values()) + " |")
    L += ["", "| 묶음 | 질문 수 | 중앙값 | 0.50±0.05 안 | 0.60±0.05 안 |", "|---|---|---|---|---|"]
    for g, rs in groups.items():
        v = sorted(r["top"] for r in rs if not r["none"])
        med = f"{v[len(v) // 2]:.3f}" if v else "-"
        near = lambda c: f"{sum(abs(x - c) <= 0.05 for x in v)}/{len(v)}" if v else "-"
        L.append(f"| {g} | {len(rs)} | {med} | {near(0.50)} | {near(0.60)} |")
    L += ["", "점수가 임계값 근처(±0.05)에 몰려 있으면 질문 표현만 조금 바꿔도 보류 판정이 뒤집힌다.", ""]

    L += ["### 임계값별 판정", "",
          "| MIN_SCORE | 의학(dev) 보류율 | 그중 NONE | 보류된 dev 중 답할 수 있었던 비율 (판정된 것 기준) | 확정 못 한 보류 수 | "
          "구어체 보류율 | 구어체 그룹 내 뒤집힘 | 무관(비의학) 통과율 | 무관(의학 유사) 통과율 | none_set 무관 통과율 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    dev, stab = groups.get("dev", []), groups.get("stability", [])
    for t in sweep:
        dh = [r for r in dev if held(r, t)]
        n_none = sum(r["none"] for r in dev)
        if judg is not None:
            kn = [answerable(r, judg, dev_qh[r["id"]]) for r in dh if not r["none"]]
            yes, no = kn.count(True), kn.count(False)
            ans = f"{yes}/{yes + no} ({yes / (yes + no):.0%})" if yes + no else "-"
            unk = str(kn.count(None))
        else:
            ans, unk = "판정 캐시 없음", "-"
        flip = "-"
        if stab_groups:
            by = {r["id"]: held(r, t) for r in stab}
            flip = f"{sum(len({by[i] for i in ids}) > 1 for ids in stab_groups)}/{len(stab_groups)}"
        pas = lambda g: (lambda rs: f"{sum(not held(r, t) for r in rs)}/{len(rs)}" if rs else "-")(groups.get(g, []))
        L.append(f"| {t:.2f} | {len(dh)}/{len(dev)} ({len(dh) / len(dev):.0%}) | {n_none} | {ans} | {unk} | "
                 f"{(f'{sum(held(r, t) for r in stab) / len(stab):.0%}' if stab else '-')} | {flip} | "
                 f"{pas('offtopic_nonmed')} | {pas('offtopic_near')} | {pas('none_set_none')} |")
    L += ["", "- 의학 질문 보류율은 낮을수록, 무관 질문 통과율도 낮을수록 좋다. 둘은 임계값을 올리면 서로 반대로 움직인다.",
          "- '답할 수 있었던 비율'은 보류된(점수 미달) dev 질문의 상위 5개 청크에 Gemini 가 관련(≥1)으로 판정한 청크가 있었던 비율이다. "
          "NONE 으로 보류된 질문은 검색하지 않아 제외한다. 청크 판정이 없으면 이 열은 계산하지 않는다."]
    return L


def default_judge_path(model):
    """저장소에 넣어 둔 청크 판정 캐시 (식별자·판정값만: qh=질문 sha1, h=청크 sha1, g=0/1/2, qkey)"""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return ROOT / "eval" / "data" / f"judge_{safe}_{es.JUDGE_PROMPT_VER}.jsonl"


def find_judge_cache(a, model):
    """--judge-cache 가 있으면 그 파일(없으면 오류), 없으면 저장소 기본 위치 → --out-dir 의 옛 위치 순으로 찾는다. → Path | None"""
    if getattr(a, "judge_cache", None):
        p = Path(a.judge_cache)
        if not p.exists():
            raise SystemExit(f"--judge-cache 파일이 없습니다: {p}")
        return p
    for p in (default_judge_path(model), es._judge_cache_path(model)):
        if p.exists():
            return p
    return None


def load_judge_file(path):
    """→ {(qh, h): 판정 0/1/2}"""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[(d["qh"], d["h"])] = int(d["g"])
    return out


def retrieve_all(a, sets, cache, model):
    """서비스 generate._retrieve 를 그대로 써서 질의마다 (최고 코사인, NONE 여부, 상위 5개 청크 해시)를 얻는다.
    확장은 캐시에서만 읽는다 (Gemini 호출 없음)."""
    import generate
    import search

    search.load(a.data_dir, bm25_cache=a.bm25_cache)
    try:
        es.setup_gemini(model, search_fn=search.search)
    except ValueError:  # 키가 없어도 캐시만 읽으면 되므로 검색 함수만 연결한다
        generate._search_fn = search.search
        generate._search_kind = "real"

    def lookup(q):
        e = cache.get(es.sha1(q))
        if e is None:
            raise KeyError("확장 캐시에 없는 질의")
        return list(e["queries"])

    generate.expand_query = lookup
    out = {}
    for name, items in sets.items():
        res = []
        for i, q in items:
            chunks, top, queries = generate._retrieve(q)
            res.append({"id": i, "top": float(top), "none": not queries,
                        "hashes": [es.sha1(c["text"]) for c in chunks[:5]]})
        out[name] = res
        print(f"[retrieve] {name}: {len(items)}개", flush=True)
    return out


def cmd_gate_sweep(a):
    sets = build_sets(a)
    groups_in = {"dev": sets["dev"], "stability": sets["stability"], "offtopic_nonmed": sets["offtopic_nonmed"],
                 "offtopic_near": sets["offtopic_near"],
                 "none_set_none": [(r["id"], r["question"]) for r in sets["none_set"] if r["expected"] == "NONE"]}
    texts = [q for items in groups_in.values() for _i, q in items]
    model, need = prepare_cache(a, texts, "gate-sweep")
    why = fill_cache(a, need, model)
    cache = es.load_expansions_none(model)
    missing = [q for q in texts if es.sha1(q) not in cache]
    if missing:
        print(f"※ 확장 캐시에 없는 질의 {len(missing)}개가 남아 검색 단계를 건너뜁니다 (같은 명령을 다시 실행하면 이어서 합니다).")
        sys.exit(4)
    res = retrieve_all(a, groups_in, cache, model)
    judg = dev_qh = None
    jp = find_judge_cache(a, model)
    if jp is not None:
        judg = load_judge_file(jp)
        dev_qh = {k: es.sha1(rec["question"]) for k, _q, rec in load_dev(a)}
        print(f"[알림] 청크 판정 캐시 {jp} ({len(judg)}건)")
    else:
        print("[알림] 청크 판정 캐시를 찾지 못해 '답할 수 있었던 비율'은 계산하지 않습니다 "
              f"(기본 위치 {default_judge_path(model).relative_to(ROOT)}, --judge-cache 로 지정).")
    stab_groups = [[f"s{g['gid']}:{vi}" for vi in range(1 + len(g["variants"]))]
                   for g in es._read_json(es.STABILITY_PATH)["groups"]]
    import generate

    lines = sweep_report(res, a.sweep, judg, dev_qh, stab_groups)
    lines.insert(1, f"현재 서비스 MIN_SCORE = {generate.MIN_SCORE}, 모델 {model}, 프롬프트 해시 {es.prompt_ver(es._none_prompt_text())}")
    text = "\n".join(lines)
    print("\n" + text)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report_gate_sweep.md").write_text(text + "\n", encoding="utf-8")
    (out / "report_gate_sweep.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")  # 점수·청크 해시만 (질문 원문 없음)
    print(f"\n저장: {out / 'report_gate_sweep.md'}")


# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description="검색 평가 v2 준비 (확장 NONE 평가, MIN_SCORE 진단)")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--out-dir", required=True, help="확장 캐시·보고서 폴더")
        sp.add_argument("--qa-jsonl", default=None, help="validation_qa.jsonl (없으면 --qa-dir)")
        sp.add_argument("--qa-dir", default=str(ROOT.parent / "scps" / "validation_qa"))
        sp.add_argument("--model", default=None, help="확장 모델 (기본 GEMINI_MODEL / generate.MODEL)")
        sp.add_argument("--dry-run", action="store_true")
        sp.add_argument("--max-cost", type=float, default=1.0)
        sp.add_argument("--sleep", type=float, default=1.0, help="확장 호출 사이 대기(초)")

    s = sub.add_parser("none-eval"); common(s)
    s.add_argument("--sets", default="dev,stability,none_set", help="쉼표로: dev, stability, none_set")
    s = sub.add_parser("gate-sweep"); common(s)
    s.add_argument("--data-dir", default=None, help="검색 데이터 폴더 (emb.npy, chunks.jsonl.gz). --dry-run 에서는 필요 없음")
    s.add_argument("--bm25-cache", default=None)
    s.add_argument("--sweep", type=float, nargs="+", default=DEFAULT_SWEEP)
    s.add_argument("--judge-cache", default=None, help="청크 판정 캐시 jsonl (기본: eval/data/judge_<모델>_j1.jsonl, 없으면 --out-dir)")
    a = p.parse_args(argv)
    if a.cmd == "gate-sweep" and not a.dry_run and not a.data_dir:
        p.error("gate-sweep 은 --data-dir 가 필요합니다 (--dry-run 은 제외)")
    {"none-eval": cmd_none_eval, "gate-sweep": cmd_gate_sweep}[a.cmd](a)


if __name__ == "__main__":
    main()
