"""Gemini 호출별 토큰 수(usage_metadata) 집계 + 추정 비용.

generate._call 을 같은 재시도 규칙의 계량 버전으로 바꿔 끼운다 (generate.py는 수정하지 않는다).
기록하는 것은 모델·용도(role)·토큰 수·소요 시간뿐이다. 프롬프트·응답·질문 원문은 어디에도 저장하지 않는다.

요금(USD / 100만 토큰)은 제3자 사이트가 인용한 값이다. 결제 전에 공식 가격표로 확인할 것.
  - gemini-3.5-flash-lite : 입력 0.30, 출력 2.50
  - gemini-3.8-flash      : 입력 0.75, 출력 3.75  (2026-12-31까지 할인가, 2027-01-01부터 두 배)
  - gemini-3.1-pro        : 입력 2.00, 출력 12.00 (프롬프트 20만 토큰 이하)
  - gemini-4-carbon       : 입력 4.00, 출력 20.00
3.8 Flash(인상 날짜 포함)와 4 Carbon은 2026-12-30에 공식 가격표(ai.google.dev/gemini-api/docs/pricing)에서 확인했다.
출력 요금에는 thinking 토큰이 포함된다 (usage_metadata.thoughts_token_count).
"""

import threading
import time
from collections import defaultdict

PRICES = {  # 모델 이름 일부 → (입력, 출력) USD / 100만 토큰. 긴 이름부터 맞춘다
    "flash-lite": (0.30, 2.50),
    "3.8-flash": (0.75, 3.75),
    "3.6-flash": (0.75, 3.75),
    "3.1-pro": (2.00, 12.00),
    "4-carbon": (4.00, 20.00),
}
PRICE_CHANGES = {"3.8-flash": ("2027-01-01", (1.50, 7.50))}  # 이 날짜(이 컴퓨터 시각)부터 새 요금
RETRY_MARKS = ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "timeout", "timed out", "Timeout")


def quota_kind(exc):
    """429 한도 초과의 종류: "credit"(선결제 잔액 소진) | "day"(PerDay) | "minute"(PerMinute) | "other"(구분 없음) | None(한도 초과 아님).
    "credit": 포럼 보고에 나온 형태는 HTTP 429 RESOURCE_EXHAUSTED + 메시지 "Your prepayment credits are depleted ..."
    (Google 공식 문서에서는 확인하지 못했다). 잔액이 남았는데도 나오는 결제 동기화 오류 보고가 많으므로 잔액 화면을 같이 확인할 것.
    예외 메시지는 판정에만 쓰고 출력하지 않는다."""
    msg = str(exc)
    low = msg.lower()
    if "prepayment" in low and "depleted" in low:
        return "credit"
    if "RESOURCE_EXHAUSTED" not in msg and "429" not in msg[:12]:
        return None
    if "PerDay" in msg:
        return "day"
    if "PerMinute" in msg:
        return "minute"
    return "other"


def price_of(model):
    for key in sorted(PRICES, key=len, reverse=True):
        if key in model:
            since, new = PRICE_CHANGES.get(key, (None, None))
            return new if since and time.strftime("%Y-%m-%d") >= since else PRICES[key]
    return None  # 모르는 모델: 비용은 "?"로 표시한다


def cost_usd(model, tin, tout):
    p = price_of(model)
    return None if p is None else (tin * p[0] + tout * p[1]) / 1_000_000


class Meter:
    """호출 기록. 스레드 안전."""

    def __init__(self):
        self.lock = threading.Lock()
        self.rows = []  # {"model","role","in","out","dt"}
        self.missing = 0  # usage_metadata 가 없는 응답 수

    def add(self, model, role, tin, tout, dt):
        with self.lock:
            self.rows.append({"model": model, "role": role, "in": tin, "out": tout, "dt": dt})

    def total_cost(self):
        return sum(cost_usd(r["model"], r["in"], r["out"]) or 0 for r in self.rows)

    def by_model(self):
        agg = defaultdict(lambda: {"calls": 0, "in": 0, "out": 0, "dt": 0.0})
        for r in self.rows:
            a = agg[r["model"]]
            a["calls"] += 1
            a["in"] += r["in"]
            a["out"] += r["out"]
            a["dt"] += r["dt"]
        return dict(agg)

    def by_role(self):
        agg = defaultdict(lambda: {"calls": 0, "in": 0, "out": 0})
        for r in self.rows:
            a = agg[(r["model"], r["role"])]
            a["calls"] += 1
            a["in"] += r["in"]
            a["out"] += r["out"]
        return dict(agg)

    def summary_lines(self, n_items=None, item_label="문항"):
        """요약 출력용 줄들. n_items 가 있으면 문항당 평균 토큰도 넣는다."""
        if not self.rows:
            return ["- 토큰 사용량: 기록 없음 (Gemini 호출 없음)"]
        out = ["- 토큰 사용량 (질문 원문은 기록하지 않고 토큰 수만 집계, 비용은 위 요금표 기준 추정):"]
        for model, a in sorted(self.by_model().items()):
            c = cost_usd(model, a["in"], a["out"])
            per = f", {item_label}당 평균 입력 {a['in'] / n_items:.0f}·출력 {a['out'] / n_items:.0f}" if n_items else ""
            out.append(
                f"  · {model}: 호출 {a['calls']}회, 입력 {a['in']:,} / 출력 {a['out']:,} 토큰{per}, "
                f"추정 ${c:.4f}" if c is not None else f"  · {model}: 호출 {a['calls']}회, 입력 {a['in']:,} / 출력 {a['out']:,} 토큰, 요금표 없음"
            )
        out.append(f"  · 합계 추정 ${self.total_cost():.4f}")
        if self.missing:
            out.append(f"  · ※ usage_metadata 가 없는 응답 {self.missing}건 (토큰·비용에서 빠짐)")
        return out


def role_of(generate, system):
    s = system or ""
    for name, role in (("SYS_QUERY", "expand"), ("SYS_ROUTE", "route"), ("SYS_MCQ", "answer"),
                       ("SYS_RAG", "answer"), ("SYS_LLM", "answer")):
        base = getattr(generate, name, None)
        if base and s.startswith(base):
            return role
    return "classify" if s.startswith("당신은 의학 정보 챗봇의 응급") else "other"


def install(generate, meter, model_for=None, pace=None, sleep=time.sleep, budget_usd=None):
    """generate._call 을 계량 버전으로 교체한다. 원래 함수를 돌려준다 (복구용).

    model_for(role) → 이 용도에 쓸 모델 (None이면 generate.MODEL)
    pace(model)     → 호출 직전에 기다릴 초 (분당 한도 맞추기)
    budget_usd      → 누적 추정 비용이 넘으면 BudgetExceeded 를 던진다
    """
    from google.genai import types

    orig = generate._call

    def metered(prompt, system, retries=3, json_mode=False):
        role = role_of(generate, system)
        model = (model_for(role) if model_for else None) or generate.MODEL
        if budget_usd is not None and meter.total_cost() >= budget_usd:
            raise BudgetExceeded(f"추정 비용이 ${budget_usd}를 넘어 중단합니다")
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            response_mime_type="application/json" if json_mode else None,
        )
        for i in range(retries):
            if pace:
                sleep(pace(model))
            t0 = time.perf_counter()
            try:
                r = generate._client.models.generate_content(model=model, contents=prompt, config=cfg)
            except Exception as e:
                msg = str(e)
                # PerDay·선결제 잔액 소진은 재시도해도 소용없다 (generate._call 보다 보수적인 쪽: 바로 실패)
                if quota_kind(e) in ("day", "credit") or not any(c in msg for c in RETRY_MARKS) or i == retries - 1:
                    raise
                sleep(5 * 2**i)
                continue
            dt = time.perf_counter() - t0
            u = getattr(r, "usage_metadata", None)
            if u is None:
                with meter.lock:
                    meter.missing += 1
            else:
                tin = int(getattr(u, "prompt_token_count", 0) or 0)
                tout = int(getattr(u, "candidates_token_count", 0) or 0) + int(getattr(u, "thoughts_token_count", 0) or 0)
                meter.add(model, role, tin, tout, dt)
            return (r.text or "").strip()

    generate._call = metered
    return orig


class BudgetExceeded(Exception):
    pass
