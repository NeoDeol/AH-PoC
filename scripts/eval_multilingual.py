"""교차 언어 검색 점검 (다국어 야간 작업 2026-12-12, 계획서 다국어 요구사항 / 작업 지시 3번).

  $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path
  python scripts/eval_multilingual.py                 # 검색만 (확장 결과가 캐시에 없으면 Gemini 확장 호출: 질문당 1회)
  python scripts/eval_multilingual.py --answers 2     # + 언어별 2문항 실제 답변 생성 (답변 언어·원어 병기 확인)
  python scripts/eval_multilingual.py --no-gemini     # 확장 없이 원 질문 검색만 (비용 0)

질문: eval/multilingual_questions.json (같은 뜻의 질문 10개 × ko/en/zh/ja)
비교 구성 (언어별 상위 5개):
  orig_hybrid  원 질문 hybrid (BM25+dense)        — 번역 없이 그대로 검색 (다국어 작업 전 원 질문 검색)
  orig_dense   원 질문 dense만                    — 중국어·일본어 원 질문의 BM25 생략 효과
  exp_before   확장(=ko/en 번역) + 원 질문 hybrid — 다국어 작업 전 서비스 흐름
  exp_after    확장 + 원 질문은 zh/ja면 dense만   — 현재 서비스 흐름 (generate._retrieve)
지표: 문서 언어 분포, 한국어 질문 상위 5개와의 겹침(같은 구성끼리), 최고 코사인 분포, 보류율(최고 코사인 < MIN_SCORE 또는 확장 NONE)
기록: 원자료(청크 앞부분 포함)는 {AHPOC_DATA_DIR}/derived/multilingual/ 에만. docs/multilingual_check.md 에는 ID·점수·언어·앞 20자만.
MIN_SCORE 는 바꾸지 않는다 (측정·보고만).
"""

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import generate  # noqa: E402
import multilang  # noqa: E402
import local_env  # noqa: E402

K = 5
LANGS = ("ko", "en", "zh", "ja")
CONFIGS = ("orig_hybrid", "orig_dense", "exp_before", "exp_after")
QFILE = ROOT / "eval" / "multilingual_questions.json"
PREFIX = 20  # 문서에 남길 청크 앞부분 글자 수


def load_questions():
    return json.loads(QFILE.read_text(encoding="utf-8"))["questions"]


def expansions(questions, use_gemini, out_dir):
    """질문별 확장 결과 [원 질문, ko, en] | [] (NONE) | [원 질문] (실패). 캐시 파일에 저장해 다시 호출하지 않는다."""
    path = out_dir / f"expansions_{generate.MODEL}.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [(q["id"], lang, q[lang]) for q in questions for lang in LANGS if f"{q['id']}/{lang}" not in cache]
    if todo and use_gemini:
        from scripts import usage_ledger

        ledger = usage_ledger.install(generate, task="expand_multilingual")
        for qid, lang, text in todo:
            t0 = time.perf_counter()
            res = generate.expand_query(text)
            cache[f"{qid}/{lang}"] = {"queries": res, "dt": round(time.perf_counter() - t0, 3)}
            path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            time.sleep(0.2)
        print(f"확장 {len(todo)}회 호출, 이번 {ledger.run_krw():.0f}원, 누적 {usage_ledger.cumulative_krw():.0f}원")
    return cache


def run_configs(search, text, exp):
    """→ {config: (상위 k개 결과, 검색어들, NONE 여부)}"""
    out = {}
    out["orig_hybrid"] = (search.search(text, K, mode="hybrid"), [text], False)
    out["orig_dense"] = (search.search(text, K, mode="dense"), [text], False)
    queries = exp["queries"] if exp is not None else None
    if queries is None:
        return out
    orig_expand = generate.expand_query
    generate.expand_query = lambda q: list(queries)
    try:
        for name, dense_only in (("exp_before", False), ("exp_after", True)):
            generate.DENSE_ONLY_NON_BM25 = dense_only
            best, _top, qs = generate._retrieve(text, K)
            out[name] = (best, qs, not qs)
    finally:
        generate.expand_query = orig_expand
        generate.DENSE_ONLY_NON_BM25 = True
    return out


def chunk_key(c):
    return c.get("id", c["c_id"])


def summarize(results, questions):
    """언어 × 구성별 지표."""
    stats = {}
    for cfg in CONFIGS:
        for lang in LANGS:
            rows = [results[q["id"]][lang].get(cfg) for q in questions]
            rows = [r for r in rows if r is not None]
            if not rows:
                continue
            langs = Counter(c["lang"] for best, _, _ in rows for c in best)
            tops = [max((c["score"] for c in best), default=0.0) for best, _, _ in rows]
            none = sum(1 for _, _, is_none in rows if is_none)
            abst = sum(1 for (best, _, is_none), t in zip(rows, tops) if is_none or t < generate.MIN_SCORE)
            overlaps = []
            for q in questions:
                a = results[q["id"]][lang].get(cfg)
                b = results[q["id"]]["ko"].get(cfg)
                if a is None or b is None:
                    continue
                overlaps.append(len({chunk_key(c) for c in a[0]} & {chunk_key(c) for c in b[0]}) / K)
            n_docs = sum(langs.values()) or 1
            stats[(cfg, lang)] = {
                "n": len(rows),
                "ko_doc": langs.get("ko", 0) / n_docs,
                "en_doc": langs.get("en", 0) / n_docs,
                "overlap_ko": statistics.mean(overlaps) if overlaps else None,
                "top_median": statistics.median(tops),
                "top_min": min(tops),
                "top_max": max(tops),
                "abstain": abst,
                "none": none,
            }
    return stats


def md_tables(stats, questions, results, exp_cache, answers):
    L = []
    L.append("| 구성 | 언어 | 문서 언어 ko/en | 한국어 질문 상위5와 겹침 | 최고 코사인 중앙값 (최소–최대) | 보류 (<0.50 또는 NONE) |")
    L.append("|---|---|---|---|---|---|")
    for cfg in CONFIGS:
        for lang in LANGS:
            s = stats.get((cfg, lang))
            if not s:
                continue
            ov = "—" if lang == "ko" else f"{s['overlap_ko']:.2f}"
            L.append(f"| {cfg} | {lang} | {s['ko_doc']:.0%} / {s['en_doc']:.0%} | {ov} | "
                     f"{s['top_median']:.3f} ({s['top_min']:.3f}–{s['top_max']:.3f}) | {s['abstain']}/{s['n']}"
                     + (f" (NONE {s['none']})" if s["none"] else "") + " |")
    L.append("")
    L.append("### 확장(=ko/en 번역) 결과 요약")
    L.append("")
    L.append("| 언어 | 성공(ko·en 둘 다) | 한쪽만 | 실패(원 질문만) | NONE | 확장 시간 중앙값 |")
    L.append("|---|---|---|---|---|---|")
    for lang in LANGS:
        vals = [exp_cache.get(f"{q['id']}/{lang}") for q in questions]
        vals = [v for v in vals if v]
        if not vals:
            continue
        both = sum(len(v["queries"]) == 3 for v in vals)
        one = sum(len(v["queries"]) == 2 for v in vals)
        fail = sum(len(v["queries"]) == 1 for v in vals)
        none = sum(len(v["queries"]) == 0 for v in vals)
        dt = statistics.median(v["dt"] for v in vals)
        L.append(f"| {lang} | {both} | {one} | {fail} | {none} | {dt:.2f}s |")
    L.append("")
    L.append("### 문항별 상위 5개 (현재 서비스 흐름 exp_after) — 청크 ID(언어, 코사인), 1위 앞 20자")
    L.append("")
    L.append("| 문항 | 언어 | 상위 5개 | 1위 앞부분 |")
    L.append("|---|---|---|---|")
    for q in questions:
        for lang in LANGS:
            r = results[q["id"]][lang].get("exp_after") or results[q["id"]][lang]["orig_hybrid"]
            best = r[0]
            ids = ", ".join(f"{chunk_key(c)}({c['lang']},{c['score']:.2f})" for c in best)
            head = (best[0]["text"][:PREFIX].replace("|", "/").replace("\n", " ") + "…") if best else ""
            L.append(f"| {q['id']} | {lang} | {ids} | {head} |")
    if answers:
        L.append("")
        L.append("### 실제 답변 생성 (언어별 일부 문항)")
        L.append("")
        L.append("| 문항 | 요청 언어 | 본문 감지 언어(괄호 제외) | 보류 | 인용 [n] | 괄호 병기 수 | 한자·가나+한글 붙은 글자 | 길이 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for a in answers:
            L.append(f"| {a['id']} | {a['lang']} | {a['detected']} | {a['insufficient']} | {a['cites']} | {a['parens']} | "
                     f"{a.get('mixed_script', '')} | {a['len']} |")
    return "\n".join(L)


def run_answers(search, questions, n, exp_cache):
    """언어별 n문항 실제 답변 (ko 제외). 답변 원문은 derived에만 저장, 표에는 지표만."""
    import re

    from scripts import usage_ledger

    ledger = usage_ledger.install(generate, task="answer_multilingual")
    out = []
    for q in questions[:n]:
        for lang in ("en", "zh", "ja"):
            queries = exp_cache.get(f"{q['id']}/{lang}", {}).get("queries")
            orig = generate.expand_query
            if queries is not None:
                generate.expand_query = lambda _q, _v=queries: list(_v)
            try:
                res = generate.answer(q[lang], lang=lang)
            finally:
                generate.expand_query = orig
            text = res["answer"]
            # 괄호 안 원어 병기(한국어·영어)를 빼고 본문 언어를 감지한다 (병기가 많으면 한글이 본문을 이긴다)
            body = re.sub(r"[（(][^()（）]*[)）]", "", text)
            glitch = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff][가-힣]|[가-힣][\u4e00-\u9fff\u3040-\u30ff]", body))
            out.append({"id": q["id"], "lang": lang, "detected": multilang.detect(body).lang, "mixed_script": glitch,
                        "insufficient": res["insufficient"], "cites": len(re.findall(r"\[\d", text)),
                        "parens": len(re.findall(r"[（(][^()（）]{1,60}[)）]", text)), "len": len(text),
                        "answer": text})
            time.sleep(0.3)
    print(f"답변 {len(out)}회, 이번 {ledger.run_krw():.0f}원, 누적 {usage_ledger.cumulative_krw():.0f}원")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-gemini", action="store_true")
    ap.add_argument("--answers", type=int, default=0, help="언어별(en/zh/ja) 실제 답변 생성 문항 수")
    args = ap.parse_args()

    out_dir = local_env.derived_dir("multilingual")
    out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions()

    if not args.no_gemini:
        try:
            from dotenv import load_dotenv

            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
        generate.setup(api_key=os.environ["GEMINI_API_KEY"], model=os.environ.get("GEMINI_MODEL") or None)
    exp_cache = expansions(questions, not args.no_gemini, out_dir) if not args.no_gemini else {}

    t0 = time.perf_counter()
    search = local_env.load_search()
    print(f"검색 로드 {time.perf_counter() - t0:.0f}s, RSS {local_env.rss_mb()}MB")
    generate._search_fn = search.search
    generate.EXPAND_QUERY = True

    results = {}
    for q in questions:
        results[q["id"]] = {}
        for lang in LANGS:
            results[q["id"]][lang] = run_configs(search, q[lang], exp_cache.get(f"{q['id']}/{lang}"))

    answers = run_answers(search, questions, args.answers, exp_cache) if args.answers and not args.no_gemini else []
    stats = summarize(results, questions)
    doc = md_tables(stats, questions, results, exp_cache, answers)
    print(doc)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw = {
        "model": generate.MODEL, "min_score": generate.MIN_SCORE, "k": K,
        "results": {qid: {lang: {cfg: {"queries": v[1], "none": v[2],
                                       "top": [{"id": chunk_key(c), "lang": c["lang"], "score": c["score"],
                                                "head": c["text"][:80]} for c in v[0]]}
                                 for cfg, v in d.items()} for lang, d in r.items()} for qid, r in results.items()},
        "stats": {f"{c}/{l}": s for (c, l), s in stats.items()},
        "answers": answers,
    }
    (out_dir / f"run_{stamp}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / f"tables_{stamp}.md").write_text(doc, encoding="utf-8")
    print("저장:", out_dir / f"run_{stamp}.json")


if __name__ == "__main__":
    main()
