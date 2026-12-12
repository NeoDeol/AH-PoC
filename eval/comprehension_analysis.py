"""이해도 테스트(증례 분리 표시) 설문 분석 — docs/comprehension_test/design.md 의 분석 계획.

    # 설문 마감 후: Google Forms 응답 시트를 A형·B형 각각 CSV로 내려받아
    python eval/comprehension_analysis.py --a 응답_A.csv --b 응답_B.csv --out 결과.md

    # 가짜 응답 20건으로 스크립트 점검 (결과 파일 이름과 본문에 TEST DATA 표시)
    python eval/comprehension_analysis.py --test --out-dir <폴더>

입력
- Forms CSV의 열 제목은 Apps Script가 만든 문항 제목 그대로다. 제목 앞의 꼬리표로 문항을 찾는다:
  [S1-Q1] [S1-Q2] (이해도), [S1-C] (확신도 1~5), [END-EASE] [END-TRUST] (1~5), [END-FREE], [DEMO-MAJOR] [DEMO-AGE]
- 정답·조건 배치는 docs/comprehension_test/answer_key.json (문항 파일과 분리).
분석
- 참가자마다 조건(분리 표시 있음 W / 없음 N)별 정답률(2개 시나리오 × 문항)과 평균 확신도를 구해 짝 비교한다.
  주 분석: Wilcoxon 부호순위 검정(정답률, 확신도) + 효과 크기(평균 차, 짝 순위 이연 상관 r).
  보조: McNemar 정확 검정(일반화 문항 Q1을 그 조건의 두 시나리오에서 모두 맞혔는지).
- A/B형 차이(Mann-Whitney), 순서 효과(제시 위치 1~4별 정답률), 시나리오별 정답률, "모르겠다" 비율.
- 표본이 작아(약 20명) 유의확률보다 효과의 방향과 크기를 중심으로 해석한다.
"""

import argparse
import csv
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KEY = ROOT / "docs" / "comprehension_test" / "answer_key.json"
TAG = re.compile(r"^\s*\[(S\d+-Q\d+|S\d+-C|END-EASE|END-TRUST|END-FREE|DEMO-MAJOR|DEMO-AGE|CONSENT)\]")
COND_KO = {"W": "분리 표시 있음", "N": "분리 표시 없음"}


# ---------------------------------------------------------------------------
# 입력
# ---------------------------------------------------------------------------
def read_csv(path):
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit(f"{path}를 읽지 못했습니다 (UTF-8 또는 CP949 CSV).")


def tagged(row):
    """{꼬리표: 값}. 꼬리표가 없는 열(타임스탬프 등)은 버린다."""
    out = {}
    for k, v in row.items():
        m = TAG.match(k or "")
        if m:
            out[m.group(1)] = (v or "").strip()
    return out


def load_responses(paths_by_form):
    people = []
    for form, path in paths_by_form.items():
        for i, row in enumerate(read_csv(path), 1):
            t = tagged(row)
            if not t:
                continue
            if "CONSENT" in t and norm(t["CONSENT"]) != norm("동의합니다"):
                continue  # 동의하지 않은 응답은 분석에서 뺀다
            people.append({"pid": f"{form}{i:02d}", "form": form, "ans": t})
    return people


def norm(s):
    return re.sub(r"\s+", "", s or "")


# ---------------------------------------------------------------------------
# 채점
# ---------------------------------------------------------------------------
def score(people, key):
    """→ 문항 단위 행: pid, form, scenario, cond, pos, q, correct(bool), dontknow(bool)
          시나리오 단위 확신도 행: pid, form, scenario, cond, pos, conf"""
    items, confs = [], []
    for p in people:
        layout = key["forms"][p["form"]]  # [{"scenario": "S1", "cond": "W"}, ...] 제시 순서대로
        for pos, slot in enumerate(layout, 1):
            sc = slot["scenario"]
            for q in key["scenarios"][sc]["questions"]:
                tag = f"{sc}-{q['id']}"
                ans = p["ans"].get(tag, "")
                if not ans:
                    continue
                items.append({"pid": p["pid"], "form": p["form"], "scenario": sc, "cond": slot["cond"], "pos": pos,
                              "q": q["id"], "kind": q.get("kind", ""), "correct": norm(ans) == norm(q["answer"]),
                              "dontknow": norm(ans) == norm(key.get("dont_know", "모르겠다"))})
            c = p["ans"].get(f"{sc}-C", "")
            if re.fullmatch(r"[1-5]", c):
                confs.append({"pid": p["pid"], "form": p["form"], "scenario": sc, "cond": slot["cond"], "pos": pos,
                              "conf": int(c)})
    return items, confs


def per_person(items, confs):
    acc = defaultdict(lambda: defaultdict(list))
    for it in items:
        acc[it["pid"]][it["cond"]].append(it["correct"])
    cf = defaultdict(lambda: defaultdict(list))
    for c in confs:
        cf[c["pid"]][c["cond"]].append(c["conf"])
    out = {}
    for pid in acc:
        if acc[pid]["W"] and acc[pid]["N"]:
            out[pid] = {
                "acc_W": statistics.mean(acc[pid]["W"]), "acc_N": statistics.mean(acc[pid]["N"]),
                "conf_W": statistics.mean(cf[pid]["W"]) if cf[pid]["W"] else None,
                "conf_N": statistics.mean(cf[pid]["N"]) if cf[pid]["N"] else None,
            }
    return out


# ---------------------------------------------------------------------------
# 검정
# ---------------------------------------------------------------------------
def wilcoxon(x, y):
    """짝 비교. → dict(n, n_nonzero, mean_diff, median_diff, p, r_rb). 차이가 모두 0이면 p=None."""
    d = [a - b for a, b in zip(x, y) if a is not None and b is not None]
    nz = [v for v in d if v != 0]
    res = {"n": len(d), "n_nonzero": len(nz), "mean_diff": statistics.mean(d) if d else None,
           "median_diff": statistics.median(d) if d else None, "p": None, "r_rb": None}
    if not nz:
        return res
    # 짝 순위 이연 상관 (matched-pairs rank-biserial): (양의 순위합 - 음의 순위합) / 전체 순위합
    ranks = _ranks([abs(v) for v in nz])
    pos = sum(r for r, v in zip(ranks, nz) if v > 0)
    neg = sum(r for r, v in zip(ranks, nz) if v < 0)
    res["r_rb"] = (pos - neg) / (pos + neg)
    try:
        from scipy.stats import wilcoxon as sw

        res["p"] = float(sw(nz, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:  # noqa: BLE001 — scipy가 없으면 효과 크기만
        res["p"] = None
    return res


def _ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def mcnemar_exact(b, c):
    """b: W만 맞음, c: N만 맞음 → 양측 정확 p (이항, p=0.5)"""
    n = b + c
    if n == 0:
        return None
    from math import comb

    k = min(b, c)
    p = sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n * 2
    return min(1.0, p)


def mannwhitney(x, y):
    if not x or not y:
        return None
    try:
        from scipy.stats import mannwhitneyu

        return float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# 보고서
# ---------------------------------------------------------------------------
def fmt_p(p):
    return "-" if p is None else (f"{p:.3f}" if p >= 0.001 else "<0.001")


def pct(v):
    return "-" if v is None else f"{v:.0%}"


def num(v, d=2):
    return "-" if v is None else f"{v:+.{d}f}" if isinstance(v, float) else str(v)


def analyze(people, key, test=False):
    items, confs = score(people, key)
    pp = per_person(items, confs)
    pids = sorted(pp)
    L = []
    if test:
        L += ["# [TEST DATA] 이해도 테스트 분석 — 가짜 응답으로 만든 점검용 결과", "",
              "> **TEST DATA: 이 파일의 수치는 스크립트 점검용 가짜 응답(무작위 생성)에서 나왔다. 실제 설문 결과가 아니다.**", ""]
    else:
        L += ["# 이해도 테스트 분석 결과", ""]
    forms = Counter(p["form"] for p in people)
    L += ["## 응답", "",
          f"- 응답 {len(people)}건 (" + ", ".join(f"{f}형 {n}건" for f, n in sorted(forms.items())) + f"), "
          f"두 조건을 모두 답해 짝 비교에 들어간 참가자 {len(pids)}명",
          "- 전공: " + ", ".join(f"{k or '무응답'} {v}" for k, v in Counter(p['ans'].get('DEMO-MAJOR', '') for p in people).items()),
          "- 연령대: " + ", ".join(f"{k or '무응답'} {v}" for k, v in sorted(Counter(p['ans'].get('DEMO-AGE', '') for p in people).items())),
          "", "## 1. 조건별 정답률·확신도 (참가자 단위 짝 비교)", "",
          "| 지표 | 분리 표시 있음 (W) | 분리 표시 없음 (N) | 차이 W−N 평균 (중앙값) | 짝 순위 이연 r | Wilcoxon p | n (차이≠0) |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name, kw, kn in (("정답률", "acc_W", "acc_N"), ("확신도 (1~5)", "conf_W", "conf_N")):
        xw = [pp[p][kw] for p in pids]
        xn = [pp[p][kn] for p in pids]
        w = wilcoxon(xw, xn)
        mw = statistics.mean([v for v in xw if v is not None]) if any(v is not None for v in xw) else None
        mn = statistics.mean([v for v in xn if v is not None]) if any(v is not None for v in xn) else None
        f = pct if name == "정답률" else (lambda v: "-" if v is None else f"{v:.2f}")
        L.append(f"| {name} | {f(mw)} | {f(mn)} | {num(w['mean_diff'])} ({num(w['median_diff'])}) | "
                 f"{num(w['r_rb'])} | {fmt_p(w['p'])} | {w['n']} ({w['n_nonzero']}) |")
    # McNemar: 일반화 문항
    gen_q = key.get("generalization_question", "Q1")
    both = defaultdict(lambda: {"W": [], "N": []})
    for it in items:
        if it["q"] == gen_q:
            both[it["pid"]][it["cond"]].append(it["correct"])
    b = c = a11 = a00 = 0
    for pid, v in both.items():
        if not v["W"] or not v["N"]:
            continue
        w_ok, n_ok = all(v["W"]), all(v["N"])
        if w_ok and not n_ok:
            b += 1
        elif n_ok and not w_ok:
            c += 1
        elif w_ok:
            a11 += 1
        else:
            a00 += 1
    L += ["", f"- 보조 (McNemar 정확 검정, 일반화 문항 {gen_q}: 그 조건의 두 시나리오에서 모두 맞힘): "
          f"둘 다 맞힘 {a11}, W만 {b}, N만 {c}, 둘 다 못 맞힘 {a00} → p = {fmt_p(mcnemar_exact(b, c))}"]
    dk = defaultdict(list)
    for it in items:
        dk[it["cond"]].append(it["dontknow"])
    L.append("- '모르겠다' 선택 비율: " + ", ".join(f"{COND_KO[k]} {pct(statistics.mean(v))}" for k, v in sorted(dk.items(), reverse=True)))

    L += ["", "## 2. 문항·시나리오별 정답률", "", "| 시나리오 | 문항 | W 정답률 (n) | N 정답률 (n) |", "|---|---|---:|---:|"]
    cell = defaultdict(list)
    for it in items:
        cell[(it["scenario"], it["q"], it["cond"])].append(it["correct"])
    for sc in sorted(key["scenarios"]):
        for q in key["scenarios"][sc]["questions"]:
            w, n = cell[(sc, q["id"], "W")], cell[(sc, q["id"], "N")]
            L.append(f"| {sc} | {q['id']} ({q.get('kind', '')}) | {pct(statistics.mean(w)) if w else '-'} ({len(w)}) | "
                     f"{pct(statistics.mean(n)) if n else '-'} ({len(n)}) |")

    L += ["", "## 3. 설문형(A/B)과 순서 효과", ""]
    by_form = defaultdict(list)
    diff_form = defaultdict(list)
    for p in people:
        if p["pid"] in pp:
            v = pp[p["pid"]]
            by_form[p["form"]].append((v["acc_W"] + v["acc_N"]) / 2)
            diff_form[p["form"]].append(v["acc_W"] - v["acc_N"])
    fs = sorted(by_form)
    for f in fs:
        L.append(f"- {f}형: 전체 정답률 평균 {pct(statistics.mean(by_form[f]))}, W−N 평균 {num(statistics.mean(diff_form[f]))} "
                 f"(n={len(by_form[f])})")
    if len(fs) == 2:
        L.append(f"- 형 간 전체 정답률 차이 Mann-Whitney p = {fmt_p(mannwhitney(by_form[fs[0]], by_form[fs[1]]))}, "
                 f"W−N 차이의 형 간 차이 p = {fmt_p(mannwhitney(diff_form[fs[0]], diff_form[fs[1]]))}")
    pos = defaultdict(list)
    for it in items:
        pos[it["pos"]].append(it["correct"])
    L.append("- 제시 위치별 정답률: " + ", ".join(f"{k}번째 {pct(statistics.mean(v))} (n={len(v)})" for k, v in sorted(pos.items())))

    L += ["", "## 4. 설문 끝 문항 (참가자당 한 번, 조건 비교 아님)", ""]
    for tag, name in (("END-EASE", "화면 이해의 쉬움"), ("END-TRUST", "신뢰도")):
        v = [int(p["ans"][tag]) for p in people if re.fullmatch(r"[1-5]", p["ans"].get(tag, ""))]
        if v:
            L.append(f"- {name} (1~5): 평균 {statistics.mean(v):.2f}, 중앙값 {statistics.median(v)}, n={len(v)}, "
                     "분포 " + ", ".join(f"{k}:{n}" for k, n in sorted(Counter(v).items())))
    free = [p["ans"].get("END-FREE", "") for p in people if p["ans"].get("END-FREE", "").strip()]
    L.append(f"- 자유 의견 {len(free)}건 (원문은 CSV에서 직접 읽을 것; 이 보고서에는 옮기지 않음)")

    L += ["", "## 해석할 때 주의", "",
          "- 표본이 작다(약 20명). 유의확률(p)보다 효과의 방향(W−N의 부호)과 크기(평균 차, r)를 중심으로 본다.",
          "- 참가자마다 조건별 시나리오가 2개뿐이라 정답률이 0, 0.25, 0.5 … 처럼 듬성듬성하고 동점(차이 0)이 많다. "
          "Wilcoxon은 차이가 0인 참가자를 빼고 계산한다(n 괄호 안).",
          "- 시나리오와 조건은 A/B형으로 맞바꿔 배치했지만, Forms는 응답자마다 순서를 섞을 수 없어 순서는 형마다 고정이다 "
          "(A형 정순, B형 역순). 순서 효과는 3절의 위치별 정답률로 확인한다.",
          "- 끝 문항(쉬움·신뢰도)은 두 조건을 모두 본 뒤 한 번 묻는 것이라 조건 간 비교가 아니다."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# 가짜 응답 (스크립트 점검용)
# ---------------------------------------------------------------------------
def fake_csvs(key, out_dir, n=20, seed=0):
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    titles = key["titles"]  # {꼬리표: 문항 제목 전체}
    paths = {}
    for form in ("A", "B"):
        rows = []
        for i in range(n // 2):
            r = {"타임스탬프": f"2026. 12. 20 오후 3:{i:02d}:00", titles["CONSENT"]: "동의합니다"}
            for slot in key["forms"][form]:
                sc = slot["scenario"]
                p_ok = 0.8 if slot["cond"] == "W" else 0.55
                for q in key["scenarios"][sc]["questions"]:
                    if rng.random() < p_ok:
                        ans = q["answer"]
                    else:
                        wrong = [o for o in q["options"] if o != q["answer"]]
                        ans = rng.choice(wrong)
                    r[titles[f"{sc}-{q['id']}"]] = ans
                r[titles[f"{sc}-C"]] = str(min(5, max(1, round(rng.gauss(3.8 if slot['cond'] == 'W' else 3.3, 0.8)))))
            r[titles["END-EASE"]] = str(rng.randint(3, 5))
            r[titles["END-TRUST"]] = str(rng.randint(2, 5))
            r[titles["END-FREE"]] = "" if rng.random() < 0.6 else "TEST DATA 가짜 의견"
            r[titles["DEMO-MAJOR"]] = rng.choice(["예", "아니요"])
            r[titles["DEMO-AGE"]] = rng.choice(["20세 미만", "20~24세", "25~29세", "30세 이상"])
            rows.append(r)
        p = out_dir / f"TEST_DATA_responses_{form}.csv"
        with open(p, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        paths[form] = p
    return paths


def main():
    ap = argparse.ArgumentParser(description="이해도 테스트 설문 분석")
    ap.add_argument("--a", help="A형 응답 CSV (Forms 응답 시트 → 다운로드 → CSV)")
    ap.add_argument("--b", help="B형 응답 CSV")
    ap.add_argument("--key", default=str(KEY))
    ap.add_argument("--out", help="결과 .md (생략하면 화면에만)")
    ap.add_argument("--test", action="store_true", help="가짜 응답 20건을 만들어 분석 (결과에 TEST DATA 표시)")
    ap.add_argument("--out-dir", default=None, help="--test 결과 폴더")
    a = ap.parse_args()
    key = json.loads(Path(a.key).read_text(encoding="utf-8"))
    if a.test:
        if not a.out_dir:
            sys.exit("--test 에는 --out-dir 이 필요합니다.")
        paths = fake_csvs(key, a.out_dir)
        text = analyze(load_responses(paths), key, test=True)
        out = Path(a.out_dir) / "TEST_DATA_comprehension_report.md"
    else:
        if not (a.a and a.b):
            sys.exit("--a 와 --b (A형·B형 응답 CSV)가 필요합니다.")
        text = analyze(load_responses({"A": a.a, "B": a.b}), key)
        out = Path(a.out) if a.out else None
    if out:  # 화면 출력보다 먼저 저장 (콘솔 인코딩 문제로 출력이 실패해도 결과는 남게)
        out.write_text(text, encoding="utf-8")
    try:  # Windows 한국어 콘솔(cp949)에서도 출력되게
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(text)
    if out:
        print("저장:", out)


if __name__ == "__main__":
    main()
