"""답변 평가(도움됨 / 아쉬움) 저장. 질문·답변 원문, 세션 ID, IP는 저장하지 않는다.

    save(id, "up", lang="ko", intent="medical", insufficient=False)
    python -m backend.feedback [파일]      # 집계 보기 (저장소 루트에서)

저장 위치: 환경변수 AHPOC_FEEDBACK_PATH → Colab에 Drive가 연결돼 있으면 MyDrive/AH-PoC/feedback.jsonl → 저장소의 feedback.jsonl (git 제외)
한 줄에 평가 하나를 덧붙인다. 같은 id가 여러 번 있으면 마지막 것만 센다 (바꾸기·취소).
"""

import json
import os
import sys
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DRIVE_DIR = Path("/content/drive/MyDrive/AH-PoC")
MAX_BYTES = 5_000_000  # 터널 주소가 공개되므로 파일이 끝없이 커지지 않게 한다
_lock = threading.Lock()


def path():
    if os.environ.get("AHPOC_FEEDBACK_PATH"):
        return Path(os.environ["AHPOC_FEEDBACK_PATH"])
    return (DRIVE_DIR if DRIVE_DIR.is_dir() else ROOT) / "feedback.jsonl"


def save(id, rating, lang=None, intent=None, insufficient=False):
    p = path()
    row = {"time": datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M"), "id": id, "rating": rating,
           "lang": lang, "intent": intent, "insufficient": bool(insufficient)}
    with _lock:
        if p.exists() and p.stat().st_size > MAX_BYTES:
            raise OSError("평가 파일이 너무 큼")
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load(p=None):
    """→ 유효한 평가 목록 (id마다 마지막 것, 취소는 제외)"""
    p = Path(p) if p else path()
    last = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                last[r["id"]] = r
            except (ValueError, KeyError, TypeError):
                continue  # 쓰다 끊긴 줄
    return [r for r in last.values() if r.get("rating") in ("up", "down")]


def summary(rows):
    out = []
    for name, sel in [("전체", rows)] + [(f"언어 {l}", [r for r in rows if r.get("lang") == l])
                                       for l in sorted({r.get("lang") or "" for r in rows}) if l]:
        c = Counter(r["rating"] for r in sel)
        rate = f"{c['up'] / len(sel):.0%}" if sel else "-"
        out.append(f"{name}: 도움됨 {c['up']} / 아쉬움 {c['down']} (도움됨 비율 {rate})")
    return "\n".join(out)


if __name__ == "__main__":
    print(summary(load(sys.argv[1] if len(sys.argv) > 1 else None)))
