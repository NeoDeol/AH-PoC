"""다국어 야간 작업(2026-12-12)의 Gemini 사용량 장부 + 원화 예산 상한.

- 호출마다 usage_metadata 의 입력·출력 토큰 수, 용도(task/role), 소요 시간만 기록한다. 프롬프트·응답·질문 원문은 기록하지 않는다.
- 장부 위치: {AHPOC_DATA_DIR}/derived/usage/gemini_usage_<tag>.jsonl (저장소 밖). 여러 스크립트·여러 번 실행해도 누적된다.
- 비용 추정: 작업 지시서의 실측 단가 (입력 91,212토큰에 649원 ≈ 7.1원/1k토큰)를 입력·출력 모두에 적용한다 (보수적).
  출력 단가가 따로 확인되면 KRW_PER_1K_OUT 만 바꾸면 된다.
- 누적 추정 비용이 STOP_KRW(2,500원) 이상이면 새 Gemini 호출을 하지 않는다 (BudgetExceeded). 상한은 3,000원.

사용:
    from scripts import usage_ledger
    ledger = usage_ledger.install(generate, task="emergency")   # generate._call 을 계량 버전으로 교체
    ...
    print(ledger.summary())
"""

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import gemini_usage  # noqa: E402
from scripts.local_env import derived_dir  # noqa: E402

KRW_PER_1K_IN = 649 / 91.212  # ≈ 7.115원 (작업 지시서의 실측 단가)
KRW_PER_1K_OUT = KRW_PER_1K_IN  # 출력 단가 미확인 → 입력과 같게 (보수적: 실제 출력 단가가 더 비싸면 바꿀 것)
STOP_KRW = float(os.environ.get("AHPOC_USAGE_STOP_KRW", "2500"))  # 이 이상이면 새 호출 중단
CAP_KRW = float(os.environ.get("AHPOC_USAGE_CAP_KRW", "3000"))  # 이번 작업 전체 상한
TAG = os.environ.get("AHPOC_USAGE_TAG", "20261212")  # 작업별 장부 (예: 20261212_followup)


def krw(tin, tout):
    return tin / 1000 * KRW_PER_1K_IN + tout / 1000 * KRW_PER_1K_OUT


def ledger_path():
    return derived_dir("usage") / f"gemini_usage_{TAG}.jsonl"


def read_rows():
    p = ledger_path()
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def cumulative_krw():
    return sum(krw(r["in"], r["out"]) for r in read_rows())


class LedgerMeter(gemini_usage.Meter):
    """gemini_usage.install 이 쓰는 Meter. 호출마다 장부 파일에 한 줄씩 추가한다.
    install(budget_usd=...) 비교에 쓰이는 total_cost()는 이 클래스에서 '장부 전체의 누적 원화'를 돌려준다."""

    def __init__(self, task):
        super().__init__()
        self.task = task
        self.path = ledger_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, model, role, tin, tout, dt):
        super().add(model, role, tin, tout, dt)
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": self.task, "model": model, "role": role,
               "in": tin, "out": tout, "dt": round(dt, 3)}
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def total_cost(self):  # 원화, 장부 전체 누적 (이번 실행 포함: add()가 먼저 파일에 쓴다)
        return cumulative_krw()

    def run_krw(self):
        return sum(krw(r["in"], r["out"]) for r in self.rows)


def install(generate, task):
    """generate._call 교체. 누적 STOP_KRW 이상이면 다음 호출에서 gemini_usage.BudgetExceeded."""
    if cumulative_krw() >= STOP_KRW:
        raise gemini_usage.BudgetExceeded(f"누적 추정 {cumulative_krw():.0f}원 ≥ {STOP_KRW}원: 새 실험을 시작하지 않습니다")
    meter = LedgerMeter(task)
    gemini_usage.install(generate, meter, budget_usd=STOP_KRW)  # 단위는 원 (LedgerMeter.total_cost 참고)
    return meter


def report_table():
    """보고서용 표 (task별 호출 수·토큰·추정 비용·누적)."""
    agg = defaultdict(lambda: {"calls": 0, "in": 0, "out": 0, "dt": 0.0})
    order = []
    for r in read_rows():
        if r["task"] not in agg:
            order.append(r["task"])
        a = agg[r["task"]]
        a["calls"] += 1
        a["in"] += r["in"]
        a["out"] += r["out"]
        a["dt"] += r["dt"]
    lines = ["| 작업 | 호출 | 입력 토큰 | 출력 토큰 | 추정 비용(원) | 누적(원) |", "|---|---:|---:|---:|---:|---:|"]
    cum = 0.0
    for t in order:
        a = agg[t]
        c = krw(a["in"], a["out"])
        cum += c
        lines.append(f"| {t} | {a['calls']} | {a['in']:,} | {a['out']:,} | {c:,.0f} | {cum:,.0f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report_table())
    print(f"\n누적 추정 {cumulative_krw():,.0f}원 (중단 기준 {STOP_KRW}원, 상한 {CAP_KRW}원)")
