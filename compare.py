"""
AH-PoC  검색 방식 비교: dense vs hybrid (RAG 정답률)

generate.evaluate를 검색 방식별로 돌려 객관식 정답률을 비교한다.
search.py / generate.py 는 수정하지 않고 그대로 가져다 쓴다.

사용법 (Colab):
    # 0) 데이터 폴더가 Drive에 있으면 먼저 마운트
    from google.colab import drive; drive.mount("/content/drive")

    # 1) 검색 모듈 로드 (BM25 포함)
    import search
    search.load("/content/data", bm25_cache="/content/drive/MyDrive/AH-PoC/bm25_index")

    # 2) API 키는 노트북 셀에만 쓴다 (이 파일·저장소에는 절대 쓰지 않는다)
    GEMINI_API_KEY = "..."

    # 3) LLM 단독 1회 + dense RAG + hybrid RAG  (같은 n, seed → 같은 문항)
    import compare
    res = compare.run("/content/data/validation_qa.jsonl",
                      out_dir="/content/drive/MyDrive/AH-PoC",
                      api_key=GEMINI_API_KEY, n=200)

    # 4) 결과 해석
    compare.paired(res)       # 문항 단위 비교 (dense만/hybrid만 맞힘, LLM 대비 고침/망침)
    compare.threshold(res)    # top_score 분포와 MIN_SCORE 재보정용 통계

    # 5) 서술형 보조 지표 (API 호출 없음, GPU로 임베딩만)
    compare.proxy("/content/data/validation_qa.jsonl")

소요 시간: 200문항 × 3회 × generate.SLEEP(4초) ≈ 40분 이상.
재개: out_dir에 eval_llm / eval_dense / eval_hybrid .jsonl 이 모드별로 따로 저장되며,
      중간에 끊겨도 같은 인자로 run()을 다시 실행하면 이어서 한다.
      (generate.evaluate는 out_path 안의 결과를 재사용하므로 파일을 합치면 안 된다)
"""

import functools
import json
import os
import random

import numpy as np

import generate
import search


def _log(msg):
    print(f"[compare] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. 실행: LLM 단독 1회 + dense RAG + hybrid RAG
# ---------------------------------------------------------------------------
def run(qa_path, out_dir, api_key, n=200):
    """→ {"llm": rows, "dense": rows, "hybrid": rows}  (generate.evaluate 결과 행)"""
    os.makedirs(out_dir, exist_ok=True)
    res = {}

    # LLM 단독은 검색을 쓰지 않지만, 어느 경우든 가짜 검색이 켜지지 않도록 search_fn을 넘긴다
    generate.setup(api_key=api_key, search_fn=search.search)
    res["llm"] = generate.evaluate(qa_path, n=n, out_path=os.path.join(out_dir, "eval_llm.jsonl"),
                                   modes=("llm",))

    for name in ("dense", "hybrid"):
        generate.setup(api_key=api_key,
                       search_fn=functools.partial(search.search, mode=name))
        res[name] = generate.evaluate(qa_path, n=n,
                                      out_path=os.path.join(out_dir, f"eval_{name}.jsonl"),
                                      modes=("rag",))
    return res


# ---------------------------------------------------------------------------
# 2. 문항 단위 비교
# ---------------------------------------------------------------------------
def _correct_map(rows):
    """{(ds, qa_id): 정답 여부}"""
    return {(r["ds"], r["qa_id"]): bool(r["correct"]) for r in rows}


def paired(res):
    """같은 문항에서 dense / hybrid / LLM 단독의 정답 여부를 짝지어 센다.
    답 번호 파싱 실패(pred=None)는 오답으로 센다."""
    llm, dense, hybrid = (_correct_map(res[k]) for k in ("llm", "dense", "hybrid"))
    keys = sorted(set(llm) & set(dense) & set(hybrid))
    print(f"\n공통 문항 {len(keys)}개 (llm {len(llm)}, dense {len(dense)}, hybrid {len(hybrid)})")
    print("  ※ 답 번호 파싱 실패는 오답으로 센다")

    out = {
        "n": len(keys),
        "dense_only": sum(dense[k] and not hybrid[k] for k in keys),
        "hybrid_only": sum(hybrid[k] and not dense[k] for k in keys),
        "both": sum(dense[k] and hybrid[k] for k in keys),
        "neither": sum(not dense[k] and not hybrid[k] for k in keys),
    }
    print(f"  dense만 맞힘 {out['dense_only']} / hybrid만 맞힘 {out['hybrid_only']} / "
          f"둘 다 맞힘 {out['both']} / 둘 다 틀림 {out['neither']}")

    for name, m in (("dense", dense), ("hybrid", hybrid)):
        fixed = sum(m[k] and not llm[k] for k in keys)     # LLM 오답 → RAG 정답
        broke = sum(llm[k] and not m[k] for k in keys)     # LLM 정답 → RAG 오답
        out[f"{name}_fixed"], out[f"{name}_broke"] = fixed, broke
        print(f"  {name:6s} LLM 오답을 고침 {fixed} / LLM 정답을 망침 {broke}")
    return out


# ---------------------------------------------------------------------------
# 3. top_score 분포 (generate.MIN_SCORE 재보정용)
# ---------------------------------------------------------------------------
def threshold(res, min_score=generate.MIN_SCORE):
    """dense / hybrid 각각의 top_score(검색 상위 k개 중 최고 코사인) 분포를 본다.
    top_score < min_score 인 문항은 실서비스에서는 답변이 보류될 문항이므로,
    아래 '미만 그룹' 정답률은 '보류하지 않고 답했다면'의 값이다."""
    out = {}
    print(f"\nMIN_SCORE = {min_score}")
    for name in ("dense", "hybrid"):
        rows = [r for r in res[name] if r.get("top_score") is not None]
        if not rows:
            print(f"  {name}: top_score 없음 (예전 결과 파일?)")
            continue
        scores = np.array([r["top_score"] for r in rows], dtype=float)
        low = [r for r in rows if r["top_score"] < min_score]
        high = [r for r in rows if r["top_score"] >= min_score]

        def acc(rs):
            return f"{sum(r['correct'] for r in rs) / len(rs):.1%} ({len(rs)}문항)" if rs else "- (0문항)"

        qs = np.percentile(scores, [10, 25, 50, 75, 90])
        out[name] = {"n": len(rows), "low_ratio": len(low) / len(rows),
                     "low_acc": acc(low), "high_acc": acc(high),
                     "quantiles": dict(zip((10, 25, 50, 75, 90), qs.round(3).tolist()))}
        print(f"  [{name}] 문항 {len(rows)}개, 미만 비율 {len(low) / len(rows):.1%}")
        print(f"    정답률  미만 {acc(low)} / 이상 {acc(high)}")
        print("    분위수  " + "  ".join(f"{p}%={v:.3f}" for p, v in zip((10, 25, 50, 75, 90), qs)))
    return out


# ---------------------------------------------------------------------------
# 4. 서술형 보조 지표: 정답 문장 ↔ 검색 상위 5개 청크의 BGE-M3 코사인 최대값 평균
# ---------------------------------------------------------------------------
def proxy(qa, modes=("dense", "bm25", "hybrid"), n=300, seed=0):
    """서술형(q_type != "1") 문항의 정답 문장과 검색 결과 청크의 유사도.

    주의: dense에 유리한 지표다. 검색(dense)과 이 평가가 같은 BGE-M3 임베딩을 쓰므로
    dense 검색은 이 값을 직접 최적화하는 셈이고, BM25/hybrid는 불리하게 나온다.
    정답률의 대체 지표가 아니라 참고용으로만 본다.

    qa: validation_qa.jsonl 경로 또는 dict 리스트
    """
    if isinstance(qa, str):
        with open(qa, encoding="utf-8") as f:
            qa = [json.loads(l) for l in f]
    pool = [d for d in qa if str(d["q_type"]) != "1"]
    sample = random.Random(seed).sample(pool, min(n, len(pool)))   # 전역 random 상태는 건드리지 않음

    out = {}
    print(f"\n서술형 {len(sample)}문항, 상위 5개 청크와의 코사인 최대값 평균")
    for mode in modes:
        if mode in ("bm25", "hybrid") and search._bm25 is None:
            print(f"  {mode:6s} 건너뜀 (BM25 미로드: search.load(use_bm25=True) 필요)")
            continue
        vals = []
        for d in sample:
            chunks = search.search(d["question"][:500], k=5, mode=mode)   # evaluate와 같은 질의 길이
            if not chunks:
                continue
            v = search._model.encode([d["answer"]] + [c["text"] for c in chunks],
                                     normalize_embeddings=True, convert_to_numpy=True)
            v = v.astype(np.float32)
            vals.append(float(np.max(v[1:] @ v[0])))
        out[mode] = float(np.mean(vals)) if vals else None
        print(f"  {mode:6s} {out[mode]:.4f}  (사용 {len(vals)}문항, 검색 결과 없음 {len(sample) - len(vals)}문항)"
              if vals else f"  {mode:6s} 결과 없음")
    return out
