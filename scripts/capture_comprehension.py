"""이해도 테스트(3단계) 자극 만들기: 실제 백엔드(/api/chat)로 한국어 질문에 답하게 하고, 응답 전문을 저장한다.

    $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path
    python scripts/capture_comprehension.py                    # 후보 질문 전부
    python scripts/capture_comprehension.py --qids stab2,stab19

- 저장: $AHPOC_DATA_DIR/derived/comprehension/live/<qid>.json (청크 원문이 들어 있으므로 저장소 밖)
- 화면에는 근거 번호·출처·유형·영역·인용 여부와 답변 앞부분만 출력한다.
- 시나리오 조건: 인용된 근거에 증례(T3)와 증례가 아닌 근거가 모두 있어야 한다 ("가능" 표시).
- 같은 응답 하나로 두 화면(분리 표시 있음/없음)을 그린다 (캡처는 scratch의 CDP 스크립트, 이 스크립트는 응답만 만든다).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("AHPOC_USAGE_TAG", "20261212_eval")
os.environ.setdefault("AHPOC_USAGE_STOP_KRW", "1e15")
os.environ.setdefault("AHPOC_USAGE_CAP_KRW", "1e15")

from scripts import local_env, run_conditions  # noqa: E402

CANDIDATES = ("stab2", "stab19", "stab37", "stab13", "stab35", "stab6", "stab33", "stab21", "stab30", "stab12",
              "stab27", "stab25")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qids", default=",".join(CANDIDATES))
    a = ap.parse_args()
    groups = {f"stab{g['gid']}": g["base"] for g in
              json.loads((ROOT / "eval" / "stability_set.json").read_text(encoding="utf-8"))["groups"]}
    out = local_env.derived_dir("comprehension/live")
    local_env.load_search()
    import generate
    from fastapi.testclient import TestClient

    from backend import app as app_mod
    from scripts import usage_ledger

    app_mod.init()
    usage_ledger.install(generate, task="comprehension_capture")
    run_conditions.ensure_cache_off(generate)
    (out / "conditions.json").write_text(json.dumps(run_conditions.collect(generate, sys.modules.get("search")),
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    client = TestClient(app_mod.app)
    for qid in a.qids.split(","):
        q = groups[qid]
        r = client.post("/api/chat", json={"message": q, "lang": "ko", "session_id": f"comp-{qid}-{time.time():.0f}"})
        d = r.json()
        (out / f"{qid}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        cited = [s for s in d.get("sources") or [] if s.get("cited")]
        groups_ = {s.get("evidence_group") for s in cited}
        ok = {"case", "confirmed"} <= groups_
        print(json.dumps({"qid": qid, "q": q, "status": r.status_code, "가능": ok,
                          "notices": [n["type"] for n in (d.get("emergency") or {}).get("notices") or []],
                          "cited": [(s["num"], s.get("src"), s.get("evidence_type"), s.get("evidence_group")) for s in cited],
                          "answer_head": (d.get("answer") or "")[:60].replace("\n", " ")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
