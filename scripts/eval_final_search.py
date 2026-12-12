"""최종 평가 2-1 검색 평가 v2 (2026-12-12): eval_search.py를 그대로 쓰되 결과 폴더만 저장소 밖으로 돌린다.

    $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path
    python scripts/eval_final_search.py <eval_search 하위 명령과 인자 그대로>
    예) python scripts/eval_final_search.py expand-gen
        python scripts/eval_final_search.py run --data-dir $env:AHPOC_DATA_DIR --bm25-cache $env:AHPOC_DATA_DIR\\bm25_index ...

- eval_search.OUT_DIR(기본 eval/out)를 $AHPOC_DATA_DIR/derived/eval_final/search_out 으로 바꾼다.
  기존 eval/out의 보고서·run 파일을 덮어쓰지 않기 위해서다. 처음 실행할 때 eval/out을 그 폴더로 복사한다
  (청크 판정 캐시·gate_sets.json·v1 확장 캐시 재사용. faith_n30은 복사하지 않음).
- 실행할 때마다 실행 조건(run_conditions)을 search_out/conditions_<하위 명령>.json 에 남기고,
  질의 확장 캐시(generate.EXPAND_CACHE_TTL)를 끈 것을 로그로 확인한다.
- Gemini 토큰은 usage_ledger 장부(태그 20261212_eval)에 기록한다.
"""

import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("AHPOC_USAGE_TAG", "20261212_eval")
os.environ.setdefault("AHPOC_USAGE_STOP_KRW", "1e15")
os.environ.setdefault("AHPOC_USAGE_CAP_KRW", "1e15")

from scripts import local_env, run_conditions  # noqa: E402


def out_dir():
    d = local_env.derived_dir("eval_final") / "search_out"
    if not d.exists():
        src = ROOT / "eval" / "out"
        shutil.copytree(src, d, ignore=shutil.ignore_patterns("faith_n30", "faith", "__pycache__"))
        print(f"[준비] eval/out → {d} 복사 (기존 결과는 그대로 둔다)")
    return d


def main(argv):
    import eval_search as es
    import generate
    from scripts import usage_ledger

    d = out_dir()
    es.OUT_DIR = d
    es.GATE_SETS_PATH = d / "gate_sets.json"
    es.CHECK_V1 = d / "human_check_dev.csv"
    es.CHECK_V2 = d / "human_check_dev_v2.csv"
    es.CHECK_V2_KEY = d / "human_check_dev_v2_key.csv"
    print(f"[확인] eval_search.OUT_DIR = {es.OUT_DIR}")
    run_conditions.ensure_cache_off(generate)
    run_conditions.load_case_labels()
    try:
        usage_ledger.install(generate, task="search_eval_" + (argv[0] if argv else "none"))
    except Exception as e:  # noqa: BLE001 — 장부 실패가 평가를 막지 않게
        print("[경고] 사용량 장부 설치 실패:", type(e).__name__)
    try:
        es.main(argv)
    finally:
        search = sys.modules.get("search")
        cond = run_conditions.collect(generate, search if getattr(search, "_index", None) is not None else None,
                                      {"command": " ".join(argv[:1])})
        (d / f"conditions_{argv[0] if argv else 'none'}.json").write_text(
            json.dumps(cond, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
