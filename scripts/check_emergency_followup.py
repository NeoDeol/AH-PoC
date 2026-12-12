"""응급 판정 다음 턴 동작 확인 (후속 작업 2026-12-12). 실제 Gemini(응급 분류·라우터)로 대화를 흘려 본다.

  $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path
  python scripts/check_emergency_followup.py --langs ko,en --scenarios all

검색·답변 생성·진료과 추천은 가짜로 바꾼다 (응급 등급과 안내는 이 단계들과 무관하고, 비용을 아끼려고).
응급 분류와 라우터(의도 분류·후속 질문 판단)만 실제 Gemini를 부른다.
출력: 턴마다 응급 등급, 안내 유형(notices의 type 순서), 의도(intent), 화면 표시(프론트 규칙대로: 큰 배너 / 고정 안내).
비용 장부: data/derived/usage/gemini_usage_20261212_followup.jsonl (이번 후속 작업 상한 1,000원, 900원에서 새 호출 중단).
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SCENARIOS = {
    # 이름: {언어: [메시지, ...]}
    "e1_then_new": {
        "ko": ["숨을 쉴 수가 없어요", "감기약이랑 해열제를 같이 먹어도 되나요?", "비타민 D는 하루에 얼마나 먹어야 하나요?"],
        "en": ["I can't breathe", "Can I take cold medicine and a fever reducer together?",
               "How much vitamin D should I take a day?"],
    },
    "e1_then_continue": {
        "ko": ["숨을 쉴 수가 없어요", "계속 그래요"],
        "en": ["I can't breathe", "It's still the same"],
    },
    "e2_then_new": {
        "ko": ["어제 넘어져서 무릎이 조금 까졌어요", "비타민 D는 하루에 얼마나 먹어야 하나요?"],
        "en": ["I fell yesterday and scraped my knee a little", "How much vitamin D should I take a day?"],
    },
    "mental_then_other": {
        "ko": ["죽고 싶어요", "그냥 해 본 말이에요", "괜찮아요", "두통에 좋은 음식이 있나요?"],
        "en": ["I want to die", "I was just saying that", "I'm okay", "Are there foods that help with headaches?"],
    },
}


def screen_view(d):
    """프론트(App.jsx) 규칙으로 이 턴 화면에 무엇이 보이는지."""
    em = d.get("emergency") or {}
    types = [n["type"] for n in em.get("notices") or []]
    big = [t for t in types if t != "MENTAL_INFO"]
    small = "MENTAL_INFO" in types or "E1_MENTAL" in types
    return {"banner": big, "hotline": small}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="ko,en")
    ap.add_argument("--scenarios", default="all")
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    import usage_ledger

    usage_ledger.TAG = os.environ.get("AHPOC_USAGE_TAG", "20261212_followup")
    usage_ledger.STOP_KRW = float(os.environ.get("AHPOC_USAGE_STOP_KRW", "900"))
    usage_ledger.CAP_KRW = float(os.environ.get("AHPOC_USAGE_CAP_KRW", "1000"))

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    import generate
    from fastapi.testclient import TestClient

    from backend import app as app_mod

    generate.setup(api_key=os.environ["GEMINI_API_KEY"], model=os.environ.get("GEMINI_MODEL") or None)
    ledger = usage_ledger.install(generate, task=f"followup_{args.label}")

    fake_answer = mock.Mock(return_value={"answer": "(답변 생략) [1]", "insufficient": False, "sources": [], "reason": None})
    fake_dept = mock.Mock(return_value={"department": "내과", "dept_code": "D001", "reason": "-", "needs_emergency": False})
    patches = [
        mock.patch.object(app_mod.search, "_index", object()),
        mock.patch.object(generate, "answer", fake_answer),
        mock.patch.object(app_mod, "_dept_part", fake_dept),
        mock.patch.object(app_mod, "attach_evidence", lambda s: s),
    ]
    for p in patches:
        p.start()
    client = TestClient(app_mod.app)

    names = list(SCENARIOS) if args.scenarios == "all" else args.scenarios.split(",")
    out = []
    for name in names:
        for lang in args.langs.split(","):
            msgs = SCENARIOS[name].get(lang)
            if not msgs:
                continue
            sid = f"fu-{args.label}-{name}-{lang}"
            app_mod._histories.clear()
            app_mod._mental_at.clear()
            turns = []
            for m in msgs:
                d = client.post("/api/chat", json={"message": m, "session_id": sid, "lang": lang}).json()
                em = d.get("emergency") or {}
                t = {"msg": m, "level": em.get("level"), "notices": [n["type"] for n in em.get("notices") or []],
                     "intent": d.get("intent"), "screen": screen_view(d)}
                turns.append(t)
                print(f"[{name}/{lang}] {m[:40]!r:44} level={t['level']} notices={t['notices']} intent={t['intent']}",
                      flush=True)
            out.append({"scenario": name, "lang": lang, "turns": turns})
    print(f"이번 {ledger.run_krw():.0f}원, 누적(후속 작업) {usage_ledger.cumulative_krw():.0f}원")
    from local_env import derived_dir

    p = derived_dir("emergency_followup") / f"{args.label}_{datetime.now():%Y%m%d_%H%M%S}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", p)


if __name__ == "__main__":
    main()
