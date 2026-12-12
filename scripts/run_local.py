"""백엔드를 이 PC(로컬)에서 실행한다. Colab 노트북(colab_backend.ipynb)은 그대로 두고, Colab 전용 부분(Drive 마운트·
cloudflared 터널·Secrets)만 뺀 같은 순서: search.load → app.init → uvicorn(같은 프로세스의 스레드).

  $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path      # 데이터 폴더 (저장소 밖)
  python scripts/run_local.py                             # http://127.0.0.1:8000 (Ctrl+C로 종료)
  python scripts/run_local.py --smoke                     # 띄운 뒤 4개 언어 중 2문항을 실제로 물어 보고 종료 (Gemini 비용 발생)

프론트: frontend/.env.local 에 VITE_API_BASE_URL=http://127.0.0.1:8000 을 두고 `npm run dev`.
필요 메모리: 약 3.6GB (CPU, BGE-M3 fp32). GPU가 없으면 질문 1개에 검색 수 초가 걸린다.
"""

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import local_env  # noqa: E402

SMOKE = [
    # (메시지, 화면 언어) — 응급(E1) 1개 + 일반 의학 질문 1개
    ("I can't breathe and my lips are turning blue", "en"),
    ("二甲双胍有哪些副作用？", "zh"),
]


def wait_ready(url, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--case-labels", default=None,
                    help="증례 라벨 파일 (기본: AHPOC_DATA_DIR/case_labels.json. 없으면 학술지는 모두 T2)")
    ap.add_argument("--smoke", action="store_true", help="실행 후 SMOKE 질문을 보내 응답 모양만 확인하고 종료")
    args = ap.parse_args()

    t0 = time.perf_counter()
    local_env.load_search()
    print(f"검색 준비 {time.perf_counter() - t0:.0f}초, RSS {local_env.rss_mb()}MB", flush=True)

    from backend import app as app_mod

    app_mod.init(case_labels_path=args.case_labels)
    from backend.evidence import case_label_count

    n_docs, n_case = case_label_count()  # init()의 INFO 로그는 이 스크립트에서 보이지 않으므로 직접 출력
    print(f"증례 라벨: 문서 {n_docs}건, 증례 {n_case}건" + ("" if n_docs else " (파일 없음 → 학술지 근거는 모두 T2)"), flush=True)
    ledger = None
    if args.smoke:  # 스모크 테스트의 generate 호출 토큰을 비용 장부에 남긴다 (진료과 추천은 별도 클라이언트라 장부에 안 잡힘)
        import generate
        import usage_ledger

        ledger = usage_ledger.install(generate, task="run_local_smoke")

    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app_mod.app, host=args.host, port=args.port, log_level="info"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    base = f"http://{args.host}:{args.port}"
    if not wait_ready(base + "/docs"):
        sys.exit("서버가 뜨지 않았습니다")
    print(f"서버 실행 중: {base}", flush=True)

    if not args.smoke:
        try:
            th.join()
        except KeyboardInterrupt:
            server.should_exit = True
        return

    ok = True
    for msg, lang in SMOKE:
        t1 = time.perf_counter()
        d = post(base + "/api/chat", {"message": msg, "session_id": f"smoke-{lang}", "lang": lang})
        dt = time.perf_counter() - t1
        level = (d.get("emergency") or {}).get("level")
        cited = sum(1 for s in d.get("sources") or [] if s.get("cited"))
        # 응답 원문은 출력하지 않는다 (모양만): 언어, 응급 등급, 보류 여부, 인용 수, 진료과
        print(f"- lang={lang}: 응답 lang={d.get('lang', 'ko')}, 등급={level}, 보류={d.get('insufficient')}, "
              f"인용={cited}, 진료과={(d.get('hospital') or {}).get('department')}, {dt:.1f}초", flush=True)
        ok &= d.get("lang", "ko") == lang
    server.should_exit = True
    th.join(timeout=10)
    if ledger:
        print(f"스모크 비용(generate 호출만) {ledger.run_krw():.0f}원", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
