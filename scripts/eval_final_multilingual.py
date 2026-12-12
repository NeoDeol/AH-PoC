"""최종 평가 2-5 다국어 검색·답변 (2026-12-12): eval/multilingual_questions.json 10문항 × ko/en/zh/ja.

    $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path
    python scripts/eval_final_multilingual.py gen       # 서비스 흐름 그대로 generate.answer(q, lang=...) 40회 (확장 캐시 끔)
    python scripts/eval_final_multilingual.py report    # → eval/results/multilingual_final.md (지표·ID·앞 20자만)

- scripts/eval_multilingual.py는 확장 결과를 파일 캐시에 저장해 다시 쓰므로, 최종 평가는 이 스크립트로 매번 새로 확장한다.
- 점검: 답변 언어 일치(괄호 안 병기를 뺀 본문으로 감지), 한국어 섞임(비한국어 답변의 괄호 밖 한글), 원어 병기 범위
  (괄호 안 내용을 목록으로 남기고 약물명·수치·병명 외의 것을 직접 분류), 보류, 인용 수, 한국어 질문 상위 5개와의 겹침.
- 원자료(답변 원문, 청크 앞부분)는 $AHPOC_DATA_DIR/derived/eval_final/multilingual/ (저장소 밖).

평가 보완(2026-12-12, 다른 언어 답변 검사·재생성 추가 후 재평가):
    python scripts/eval_final_multilingual.py gen --run 1     # → answers_v2_r1.jsonl (예전 answers.jsonl은 그대로)
    python scripts/eval_final_multilingual.py gen --run 2
    python scripts/eval_final_multilingual.py compare         # 수정 전(answers.jsonl) vs 수정 후 2회 → compare_draft.md
"""

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import os  # noqa: E402

os.environ.setdefault("AHPOC_USAGE_TAG", "20261212_eval")
os.environ.setdefault("AHPOC_USAGE_STOP_KRW", "1e15")
os.environ.setdefault("AHPOC_USAGE_CAP_KRW", "1e15")

from scripts import local_env, run_conditions  # noqa: E402

LANGS = ("ko", "en", "zh", "ja")
QFILE = ROOT / "eval" / "multilingual_questions.json"
PAREN = re.compile(r"[（(]([^()（）]{1,80})[)）]")
HANGUL = re.compile(r"[가-힣]")


def out_dir():
    return local_env.derived_dir("eval_final/multilingual")


def cmd_gen(a):
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    import generate
    from backend import evidence as ev
    from scripts import usage_ledger

    od = out_dir()
    path = od / ("answers.jsonl" if not a.run else f"answers_v2_r{a.run}.jsonl")
    cond_name = "conditions.json" if not a.run else f"conditions_v2_r{a.run}.json"
    done = {(r["id"], r["lang"]) for r in map(json.loads, open(path, encoding="utf-8"))} if path.exists() else set()
    questions = json.loads(QFILE.read_text(encoding="utf-8"))["questions"]
    search = local_env.load_search()
    generate.setup(search_fn=search.search)
    usage_ledger.install(generate, task="multilingual_final" if not a.run else f"multilingual_v2_r{a.run}")
    run_conditions.load_case_labels()
    run_conditions.ensure_cache_off(generate)
    cond = run_conditions.collect(generate, search)
    if a.run:
        cond["lang_guard"] = {"LANG_GUARD": getattr(generate, "LANG_GUARD", None),
                              "retry_note_sha12": __import__("hashlib").sha256(
                                  getattr(generate, "LANG_RETRY_NOTE", "").encode("utf-8")).hexdigest()[:12],
                              "run": a.run}
    (od / cond_name).write_text(json.dumps(cond, ensure_ascii=False,
                                                   indent=1), encoding="utf-8")
    for q in questions:
        for lang in LANGS:
            if (q["id"], lang) in done:
                continue
            t0 = time.perf_counter()
            row = {"id": q["id"], "lang": lang, "question": q[lang]}
            try:
                if hasattr(generate, "last_lang_check"):
                    generate.last_lang_check()
                r = generate.answer(q[lang], lang=lang)
                if a.run and hasattr(generate, "last_lang_check"):
                    row["lang_check"] = generate.last_lang_check()
                row.update(answer=r["answer"], insufficient=r["insufficient"], reason=r["reason"], top=r["top_score"],
                           queries=r.get("queries"),
                           sources=[{"num": s["num"], "src": s.get("src"), "c_id": s.get("c_id"), "lang": s.get("lang"),
                                     "score": round(float(s.get("score", 0)), 4), "cited": s.get("cited"),
                                     "type": ev.evidence_type(s), "head": (s.get("text") or "")[:20]}
                                    for s in r["sources"]])
            except Exception as e:  # noqa: BLE001
                row["error"] = generate._err_label(e)
            row["dt"] = round(time.perf_counter() - t0, 2)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{q['id']}/{lang} {'보류' if row.get('insufficient') else '답변'} {row['dt']}s", flush=True)
            time.sleep(0.3)


def checks(row):
    import multilang

    text = row.get("answer") or ""
    body = PAREN.sub("", text)
    parens = PAREN.findall(text)
    return {
        "detected": multilang.detect(body).lang,
        "hangul_outside": len(HANGUL.findall(body)) if row["lang"] != "ko" else 0,
        "hangul_snippets": re.findall(r"\S*[가-힣]+\S*", body)[:5] if row["lang"] != "ko" else [],
        "parens": parens if row["lang"] != "ko" else [],
        "cites": len(re.findall(r"\[\d", text)),
        "len": len(text),
    }


def cmd_report(a):
    od = out_dir()
    rows = [json.loads(x) for x in open(od / "answers.jsonl", encoding="utf-8")]
    rows = [r for r in rows if not r.get("error")]
    errors = [json.loads(x) for x in open(od / "answers.jsonl", encoding="utf-8") if json.loads(x).get("error")]
    cond = json.loads((od / "conditions.json").read_text(encoding="utf-8"))
    by = {(r["id"], r["lang"]): r for r in rows}
    ids = sorted({r["id"] for r in rows}, key=lambda x: (len(str(x)), str(x)))
    L = ["# 다국어 검색·답변 최종 점검 (최종 평가 2-5, 2026-12-12)", "",
         "> 질문: eval/multilingual_questions.json 10문항 × ko/en/zh/ja. 서비스 흐름 그대로(`generate.answer(q, lang=...)`, "
         "질의 확장 캐시 끔). **예전 docs/multilingual_check.md와 조건이 다름**(생성 프롬프트 1단계 수정, 확장을 새로 함) → 직접 비교하지 않음.",
         "", run_conditions.markdown(cond), "",
         "## 언어별 요약", "",
         "| 언어 | 답변 | 보류 | 답변 언어 일치 | 한국어 섞임(괄호 밖 한글 있는 답변) | 괄호 병기 수(평균) | 인용 수(평균) | 한국어 질문 상위 5개와 겹침(평균) | 최고 코사인 중앙값 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    detail = []
    for lang in LANGS:
        rs = [by[(i, lang)] for i in ids if (i, lang) in by]
        ans = [r for r in rs if not r["insufficient"]]
        cs = [checks(r) for r in ans]
        match = sum(c["detected"] == lang for c in cs)
        mixed = sum(c["hangul_outside"] > 0 for c in cs)
        overlap = []
        for r in rs:
            ko = by.get((r["id"], "ko"))
            if ko and lang != "ko":
                overlap.append(len({s["c_id"] for s in r.get("sources", [])} & {s["c_id"] for s in ko.get("sources", [])}))
        tops = [r["top"] for r in rs if r.get("top") is not None]
        L.append(f"| {lang} | {len(ans)} | {len(rs) - len(ans)} | {match}/{len(ans)} | {mixed}/{len(ans)} | "
                 f"{statistics.mean([len(c['parens']) for c in cs]) if cs and lang != 'ko' else 0:.1f} | "
                 f"{statistics.mean([c['cites'] for c in cs]) if cs else 0:.1f} | "
                 f"{statistics.mean(overlap) if overlap else '-' if lang == 'ko' else 0} | "
                 f"{statistics.median(tops) if tops else '-'} |")
        for r, c in zip(ans, cs):
            if lang == "ko":
                continue
            detail.append((r, c))
    L += ["", "- 겹침: 같은 문항의 한국어 질문 상위 5개 청크 ID와 몇 개가 같은지 (0~5).",
          "- 답변 언어 감지: 괄호 안 병기를 뺀 본문으로 `multilang.detect`.", ""]
    if errors:
        L.append(f"- 생성 오류 {len(errors)}건: " + ", ".join(f"{e['id']}/{e['lang']}" for e in errors))
    L += ["## 비한국어 답변별 점검 (괄호 안 병기 전체와 괄호 밖 한글)", "",
          "| 문항 | 언어 | 감지 | 괄호 밖 한글 | 괄호 안 병기 | 인용 | 길이 |", "|---|---|---|---|---|---:|---:|"]
    for r, c in detail:
        L.append(f"| {r['id']} | {r['lang']} | {c['detected']} | {', '.join(c['hangul_snippets']) or '-'} | "
                 f"{' / '.join(p.replace('|', '/') for p in c['parens']) or '-'} | {c['cites']} | {c['len']} |")
    L += ["", "## 원어 병기 범위 판정 (직접 분류)", "", "{{PAREN_REVIEW}}", ""]
    text = "\n".join(L) + "\n"
    (od / "report_draft.md").write_text(text, encoding="utf-8")
    print(text)


def _summ(rows):
    """비한국어 답변 지표: 언어 일치(예전 기준: 괄호 밖 본문 detect, 힌트 없음), 괄호 밖 한글 있는 답변,
    허용되지 않은 한글(guard 기준) 있는 답변, 괄호 병기 목록, 재생성, 지연."""
    from multilang import guard

    out = {}
    for lang in LANGS:
        rs = [r for r in rows if r["lang"] == lang and not r.get("error")]
        ans = [r for r in rs if not r.get("insufficient")]
        cs = [checks(r) for r in ans]
        g = [guard.check(r.get("answer") or "", lang) for r in ans]
        lc = [r.get("lang_check") or {} for r in rs]
        retried = [x for x in lc if x.get("retried")]
        out[lang] = {
            "n": len(rs), "answered": len(ans), "errors": sum(1 for r in rows if r["lang"] == lang and r.get("error")),
            "match": sum(c["detected"] == lang for c in cs),
            "mixed_outside": sum(c["hangul_outside"] > 0 for c in cs) if lang != "ko" else 0,
            "guard_fail": sum(not x.ok for x in g) if lang != "ko" else 0,
            "guard_fail_ids": [r["id"] for r, x in zip(ans, g) if not x.ok] if lang != "ko" else [],
            "parens": [(r["id"], p) for r, c in zip(ans, cs) for p in c["parens"]],
            "retried": len(retried), "retry_secs": [x["retry_sec"] for x in retried],
            "retry_after_fail": sum(1 for x in retried if x.get("final")),
            "retry_ids": [r["id"] for r in rs if (r.get("lang_check") or {}).get("retried")],
            "dt": [r["dt"] for r in rs],
        }
    return out


def cmd_compare(a):
    od = out_dir()
    load = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]  # noqa: E731
    sets = {"수정 전": load(od / "answers.jsonl")}
    for k in (1, 2):
        p = od / f"answers_v2_r{k}.jsonl"
        if p.exists():
            sets[f"수정 후 {k}회"] = load(p)
    S = {name: _summ(rows) for name, rows in sets.items()}
    json.dump(S, open(od / "compare_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = ["## 언어별 비교", "", "| 언어 | 지표 | " + " | ".join(S) + " |", "|---|---|" + "---:|" * len(S)]
    for lang in LANGS:
        rowsdef = [("답변(보류 제외)", lambda s: f"{s['answered']}/{s['n']}"),
                   ("답변 언어 일치", lambda s: f"{s['match']}/{s['answered']}"),
                   ("괄호 밖 한글 있는 답변", lambda s: f"{s['mixed_outside']}/{s['answered']}"),
                   ("허용되지 않은 한글 있는 답변(검사 기준)", lambda s: f"{s['guard_fail']}/{s['answered']}"
                    + (f" ({', '.join(s['guard_fail_ids'])})" if s['guard_fail_ids'] else "")),
                   ("재생성", lambda s: f"{s['retried']}/{s['n']}" + (f" ({', '.join(s['retry_ids'])})" if s['retry_ids'] else "")),
                   ("재생성 후에도 실패", lambda s: str(s["retry_after_fail"])),
                   ("지연 중앙값(초)", lambda s: f"{statistics.median(s['dt']):.2f}" if s["dt"] else "-"),
                   ("지연 최대(초)", lambda s: f"{max(s['dt']):.2f}" if s["dt"] else "-")]
        for name, f in rowsdef:
            L.append(f"| {lang} | {name} | " + " | ".join(f(S[k][lang]) for k in S) + " |")
    L += ["", "## 괄호 병기 목록 (직접 분류용)", ""]
    for k in S:
        for lang in LANGS[1:]:
            ps = S[k][lang]["parens"]
            L.append(f"- {k} {lang} ({len(ps)}): " + "; ".join(f"{i} `{p[:40]}`" for i, p in ps))
    text = "\n".join(L) + "\n"
    (od / "compare_draft.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--run", type=int, default=0, help="평가 보완 재평가 회차 (0 = 예전 최종 평가 파일)")
    sub.add_parser("report")
    sub.add_parser("compare")
    a = ap.parse_args()
    {"gen": cmd_gen, "report": cmd_report, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
