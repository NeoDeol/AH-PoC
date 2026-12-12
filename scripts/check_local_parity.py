"""로컬 검색 결과가 기존 실행 결과와 같은지 비교한다 (Gemini 호출 없음).

기준: eval/out/runs/stability/{hybrid_morph,dense}.json  (구어체 40그룹 160문항, Gemini 없이 search.search만 쓴 실행)
비교: 문항별 상위 5건 청크 id 겹침, 같은 청크의 코사인 차이 최대값, 1위 청크 일치 여부.
GPU(fp16)와 CPU(fp32) 인코딩 차이로 점수가 소수점 셋째 자리에서 달라지거나 동점 근처 순위가 바뀔 수 있어
완전 일치가 아니라 겹침으로 본다.

사용 (저장소 루트, AHPOC_DATA_DIR 설정 후):
    python scripts/check_local_parity.py --n 40
출력: 화면 요약 + {AHPOC_DATA_DIR}/derived/parity/parity_<시각>.json (청크 id·점수만, 원문 없음)
"""

import argparse
import json
import statistics
import time
from datetime import datetime

import local_env

RUNS_ALL = {"hybrid_morph": "hybrid", "dense": "dense", "bm25_morph": "bm25"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="비교할 문항 수 (앞에서부터)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--configs", default="hybrid_morph,dense", help="쉼표 구분: hybrid_morph,dense,bm25_morph")
    a = ap.parse_args()

    st = json.load(open(local_env.ROOT / "eval/stability_set.json", encoding="utf-8"))
    items = []
    for g in st["groups"]:
        for vi, text in enumerate([g["base"]] + g["variants"]):
            items.append((f"s{g['gid']}:{vi}", text))
    items = items[: a.n]

    t0 = time.time()
    search = local_env.load_search()
    load_sec = time.time() - t0
    print(f"[parity] 로드 {load_sec:.0f}초, RSS {local_env.rss_mb()} MB", flush=True)

    out = {"created": datetime.now().isoformat(timespec="seconds"), "load_sec": round(load_sec, 1),
           "rss_mb": local_env.rss_mb(), "n": len(items), "k": a.k, "configs": {}}
    for run_name in a.configs.split(","):
        mode = RUNS_ALL[run_name]
        ref = json.load(open(local_env.ROOT / f"eval/out/runs/stability/{run_name}.json", encoding="utf-8"))
        ref_res = ref["results"]
        overlaps, top1, dmax, lats, rows = [], 0, [], [], []
        for qkey, text in items:
            t = time.time()
            got = search.search(text, k=a.k, mode=mode)
            lats.append(time.time() - t)
            exp = ref_res[qkey][: a.k]
            gi = [c["id"] for c in got]
            ei = [c["id"] for c in exp]
            ov = len(set(gi) & set(ei)) / a.k
            overlaps.append(ov)
            top1 += bool(gi and ei and gi[0] == ei[0])
            es = {c["id"]: c["score"] for c in exp}
            d = [abs(c["score"] - es[c["id"]]) for c in got if c["id"] in es]
            dmax.append(max(d) if d else None)
            rows.append({"q": qkey, "overlap": ov, "top1": bool(gi and ei and gi[0] == ei[0]),
                         "got": [(c["id"], c["score"]) for c in got], "ref": [(c["id"], c["score"]) for c in exp]})
        dvals = [x for x in dmax if x is not None]
        summ = {
            "mode": mode,
            "ref_created": ref.get("created"), "ref_env": ref.get("env"),
            "mean_overlap@k": round(statistics.mean(overlaps), 4),
            "full_match": sum(o == 1.0 for o in overlaps),
            "top1_match": top1,
            "max_abs_dscore": round(max(dvals), 4) if dvals else None,
            "latency_p50": round(statistics.median(lats), 3),
            "rows": rows,
        }
        out["configs"][run_name] = summ
        print(f"[parity] {run_name}: 평균 겹침@{a.k} {summ['mean_overlap@k']:.3f}, 완전 일치 {summ['full_match']}/{len(items)}, "
              f"1위 일치 {top1}/{len(items)}, 최대 |Δ점수| {summ['max_abs_dscore']}, 지연 p50 {summ['latency_p50']}초", flush=True)

    p = local_env.derived_dir("parity") / f"parity_{datetime.now():%Y%m%d_%H%M%S}.json"
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[parity] 저장: {p}")


if __name__ == "__main__":
    main()
