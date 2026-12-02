"""
AH-PoC  FastAPI 서버 (React ↔ Colab 연결)

엔드포인트
    GET  /api/health     → {search_loaded, generate_ready}
    POST /api/chat       → {answer, insufficient, sources, hospital, intent, emergency}
    POST /api/hospitals  → find_nearby() 결과 그대로

실행 (저장소 루트에서)
    로컬(UI 개발용. 검색 데이터가 없으므로 /api/chat은 "검색 모듈 미로드" 안내를 돌려준다):
        uvicorn backend.app:app --port 8000
    Colab: colab_backend.ipynb 참고.
        search.load() → 키를 os.environ에 설정 → app.init(키) → uvicorn을 같은 프로세스의 스레드로 실행.
        (별도 프로세스로 띄우면 search(약 6GB)를 한 번 더 로드해 RAM이 모자란다)

설계 메모
    - import 시점에는 무거운 로드를 하지 않는다. 모델·인덱스는 search.load()가, Gemini 클라이언트는 init()이 만든다.
    - backend.recommend_dept / hospital / recommend_hospital 은 import 시점에 API 키를 읽는다
      (recommend_dept는 키가 없으면 ValueError). 그래서 엔드포인트 안에서 지연 import한다.
      → 키를 os.environ에 넣은 뒤 첫 호출 때 import되고, 실패한 import는 다음 호출에서 다시 시도된다.
    - API 키는 코드/저장소에 쓰지 않는다. 로컬은 .env, Colab은 노트북 변수 → os.environ.

/api/chat 흐름 (응급 판정 → 의도 분류 → 갈래)
    입력 → emergency.assess() (키워드 ∪ Gemini. docs/emergency_criteria_v1.md)
       ├─ E1_MENTAL (1-자) → 위기 안내만 반환 (라우터·검색·답변·진료과 추천 생략. 1-다-2 등 E1과 같이 걸리면 E1 안내가 먼저)
       ├─ E1 → 일반 흐름을 계속하되 off_topic/smalltalk·보류 상황 A·B 문구는 내보내지 않고, 진료과는 응급의학과로 고정
       └─ E2 / NONE → 일반 흐름 (E2는 약한 안내를 붙임)
    입력 + 최근 대화 → generate.route() (Gemini 1회)
       ├─ smalltalk  → 짧은 응답만 (검색 X, 진료과 X)
       ├─ medical    → 검색 + 답변 ∥ 진료과 추천
       ├─ followup   → 이전 대화를 반영해 다시 쓴 질문으로 검색 + 답변 ∥ 진료과 추천
       └─ off_topic  → "의학 관련 질문만 도와드려요" 안내
       (분류 실패·시간 초과 → medical로 진행. 이때 확장이 NONE(보류 상황 A)이면 무관 질문일 수 있어 진료과 추천은 숨긴다)
    보류 문구 (generate.answer의 reason): not_answerable → 상황 A, low_score·no_evidence → 상황 B. 진료과 추천은 함께 표시
    응답의 emergency 필드: {level, flags, items, notices:[{type,text}]} 또는 null(NONE).
    EMERGENCY_NOTICE_IN_ANSWER가 켜져 있으면 notices 문구를 answer 맨 앞에도 붙인다 (프론트가 emergency 필드를 그리기 전까지의 임시 처리).
    개인정보: 사용자 입력 원문은 디스크·로그에 남기지 않는다. 후속 질문용으로 메모리에만 HISTORY_TTL(30분) 동안 보관한다.
    예외 로그에는 예외 종류만 남긴다 (예외 메시지·traceback에 입력이 섞일 수 있음).
    최근 대화: 요청에 history가 있으면 그것을 쓰고, 없으면(현재 프론트는 {message}만 보냄)
    서버가 클라이언트별로 최근 대화를 기억해 둔다 (_history_for / _remember 참고).
"""

import logging
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import List, Literal, Optional

# 루트의 generate.py / search.py 를 import 하기 위해 저장소 루트를 경로에 추가한다.
# (노트북에서 `import search`로 로드한 것과 같은 모듈 객체를 공유해야 search._index가 보인다)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

import generate
import search

from . import emergency
from .evidence import attach_evidence, load_case_labels

logger = logging.getLogger("ah-poc.app")

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
# cloudflared 터널은 약 100초 뒤 연결을 끊는다 → 파트별로 응답 대기 시간을 제한한다.
ANSWER_TIMEOUT = 40  # 답변 생성(검색 + Gemini) 최대 대기(초)
DEPT_TIMEOUT = 20  # 진료과 추천 최대 대기(초)
ROUTE_TIMEOUT = 12  # 의도 분류 최대 대기(초). 넘으면 의학 질문으로 보고 원 입력으로 진행
# (분류 12 + 답변 40 = 52초 < 터널 제한 약 100초)

# 서버 측 대화 기억 (프론트가 history를 보내지 않을 때)
HISTORY_KEEP = 10  # 클라이언트별로 기억하는 최근 메시지 수 (사용자+도우미)
HISTORY_TTL = 30 * 60  # 마지막 요청 후 이 시간(초)이 지나면 대화를 잊는다 (새 대화로 간주)
HISTORY_MAX_CLIENTS = 500  # 메모리 보호: 넘으면 가장 오래된 클라이언트부터 지운다
# generate.py의 Gemini 호출 1회 제한 시간(기본 30초)을 서버에서는 줄인다.
# 15초면 첫 호출이 실패해도 재시도(5초 대기 + 15초)까지 ANSWER_TIMEOUT 안에 끝난다.
# (GEMINI_TIMEOUT_MS 환경변수는 진료과 추천도 쓰므로 건드리지 않고 generate에만 적용)
GENERATE_TIMEOUT_MS = 15_000

# 임시: 프론트가 emergency 필드를 그리기 전까지, 안내 문구(notices)를 answer 맨 앞에도 붙인다.
# C가 emergency 필드를 반영하면 끈다 (환경변수 EMERGENCY_NOTICE_IN_ANSWER=0 또는 이 값을 False로).
EMERGENCY_NOTICE_IN_ANSWER = os.environ.get("EMERGENCY_NOTICE_IN_ANSWER", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

NOTICE_SEP = chr(10) * 2  # 안내 문구와 본문 사이 빈 줄

MSG_NOT_LOADED = (
    "검색 모듈이 아직 로드되지 않았습니다. 서버 준비가 끝난 뒤 다시 시도해 주세요."
)
MSG_ANSWER_FAILED = (
    "답변을 생성하는 중 오류가 발생했습니다. 잠시 후 다시 시도해 주세요."
)
MSG_ANSWER_TIMEOUT = "답변 생성 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요."

# 두 파트를 동시에 돌리기 위한 공용 풀. 요청마다 `with ThreadPoolExecutor()`를 만들면
# 종료 시 shutdown(wait=True)로 멈춘 호출을 기다려 timeout이 무의미해진다.
# 한계: 파이썬 스레드는 강제 종료할 수 없어, 시간 초과된 호출은 백그라운드에서 끝까지 돌 수 있다
# (그동안 풀의 작업자 1개를 차지한다).
_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ah-poc")

app = FastAPI(title="AH-PoC API")

# 프론트(Vite)가 터널 주소를 브라우저에서 직접 호출 → localhost 계열 origin만 허용.
# Vite가 5173이 아닌 다른 포트(5174 등)로 떠도 동작하도록 포트는 와일드카드.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# 초기화 (노트북 / 로컬에서 명시적으로 호출)
# ---------------------------------------------------------------------------
def init(api_key=None, model=None, case_labels_path=None):
    """Gemini 클라이언트를 만들고 generate가 실제 검색(search.search)을 쓰도록 연결한다.

    api_key          : 생략하면 환경변수 GEMINI_API_KEY (로컬은 루트의 .env에서 읽음)
    model            : 생략하면 환경변수 GEMINI_MODEL, 그것도 없으면 generate.MODEL
    case_labels_path : evidence.load_case_labels()에 넘길 case_labels.json (없으면 학술지는 모두 T2)
    search.load()는 호출하지 않는다 — 노트북에서 먼저 실행해 둘 것.
    """
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")  # 이미 설정된 환경변수는 덮어쓰지 않는다
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError(
            "GEMINI_API_KEY가 없습니다. init(api_key=...) 또는 환경변수/.env로 설정하세요."
        )
    os.environ["GEMINI_API_KEY"] = key  # backend.recommend_dept가 읽는다

    generate.TIMEOUT_MS = (
        GENERATE_TIMEOUT_MS  # setup()이 클라이언트를 만들 때 이 값을 쓴다
    )
    generate.setup(
        api_key=key,
        search_fn=search.search,
        model=model or os.environ.get("GEMINI_MODEL") or None,
    )

    if case_labels_path:
        n = load_case_labels(case_labels_path)
        logger.info("증례 판정 %d건 로드", n)


# ---------------------------------------------------------------------------
# 요청 모델
# ---------------------------------------------------------------------------
class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=2000)
    # 선택: 프론트가 최근 대화를 보내면 그것을 쓴다 (오래된 것 → 최근 순).
    # 보내지 않으면 서버가 기억한 대화를 쓴다.
    history: Optional[List[Turn]] = Field(default=None, max_length=50)
    # 선택: 대화 구분용 ID. 없으면 접속 IP로 구분한다.
    session_id: Optional[str] = Field(default=None, max_length=100)


class HospitalsRequest(BaseModel):
    # 프론트가 /api/chat의 hospital 객체를 펼쳐서 보낸다
    department: str
    dept_code: Optional[str] = None
    reason: str = ""
    needs_emergency: bool = False
    lat: Optional[float] = Field(default=None, ge=-90, le=90)
    lon: Optional[float] = Field(default=None, ge=-180, le=180)


# ---------------------------------------------------------------------------
# 엔드포인트
# ---------------------------------------------------------------------------
def _search_kind():
    """generate가 실제 검색("real")을 쓰는지. generate.setup에 search_fn이 빠지면 오류 없이 가짜 검색이 된다.
    generate._search_kind 가 있으면 그 값을, 없는 버전이면 _search_fn이 가짜 검색인지로 판단한다."""
    kind = getattr(generate, "_search_kind", None)
    if kind:
        return kind
    fn = getattr(generate, "_search_fn", None)
    return (
        "real"
        if fn is not None and fn is not getattr(generate, "_fake_search", None)
        else "fake"
    )


@app.get("/api/health")
def health():
    return {
        "search_loaded": search._index is not None,
        "generate_ready": generate._client is not None,
        "search_kind": _search_kind(),  # "real" 이 아니면 가짜 검색으로 답하는 중
    }


# ---------------------------------------------------------------------------
# 서버 측 대화 기억
# ---------------------------------------------------------------------------
# 한계: 현재 프론트는 대화 ID를 보내지 않으므로 접속 IP로 구분한다.
#   - 같은 IP(같은 공유기 등)의 사용자는 대화가 섞일 수 있다 (PoC 시연용으로는 충분)
#   - 브라우저를 새로고침해도 HISTORY_TTL 동안은 이전 대화를 기억한다
#     (분류기는 지시어가 있는 후속 질문일 때만 이전 대화를 쓰므로 영향은 작다)
_histories = {}  # key → {"turns": deque, "at": 마지막 사용 시각}
_hist_lock = threading.Lock()


def _client_key(req: ChatRequest, request: Request):
    if req.session_id:
        return f"sid:{req.session_id}"
    # cloudflared 터널을 거치면 실제 브라우저 IP는 헤더에 있다
    ip = request.headers.get("cf-connecting-ip") or (
        request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    )
    if not ip and request.client:
        ip = request.client.host
    return f"ip:{ip or 'unknown'}"


def _sweep_expired(store, now):
    """만료된 항목을 모두 지운다 (호출하는 쪽이 해당 저장소의 락을 잡고 있어야 한다).
    같은 키를 다시 쓰지 않는 세션의 원문이 메모리에 계속 남지 않게 한다."""
    for k in [k for k, v in store.items() if now - (v["at"] if isinstance(v, dict) else v) > HISTORY_TTL]:
        del store[k]


def _history_for(key):
    now = time.monotonic()
    with _hist_lock:
        _sweep_expired(_histories, now)
        entry = _histories.get(key)
        if entry is None:
            return []
        return list(entry["turns"])


def _remember(key, user_text, assistant_text=None):
    now = time.monotonic()
    with _hist_lock:
        _sweep_expired(_histories, now)
        entry = _histories.get(key)
        if entry is None:
            entry = {"turns": deque(maxlen=HISTORY_KEEP), "at": now}
            _histories[key] = entry
        entry["turns"].append({"role": "user", "content": user_text})
        if assistant_text:
            entry["turns"].append({"role": "assistant", "content": assistant_text})
        entry["at"] = now
        if len(_histories) > HISTORY_MAX_CLIENTS:
            for k in sorted(_histories, key=lambda k: _histories[k]["at"])[
                : len(_histories) - HISTORY_MAX_CLIENTS
            ]:
                del _histories[k]


# E1_MENTAL 다음 턴 처리용: 원문 없이 "마지막 E1_MENTAL 판정 시각"만 대화 기록과 같은 키로, 같은 기간(HISTORY_TTL) 보관한다.
_mental_at = {}  # key → time.monotonic() 값
_mental_lock = threading.Lock()


def _mental_recent(key):
    """이 세션에서 HISTORY_TTL 안에 E1_MENTAL 판정이 있었는가 (만료된 표시는 모두 지운다)."""
    now = time.monotonic()
    with _mental_lock:
        _sweep_expired(_mental_at, now)
        return key in _mental_at


def _mark_mental(key):
    now = time.monotonic()
    with _mental_lock:
        _sweep_expired(_mental_at, now)
        _mental_at[key] = now
        if len(_mental_at) > HISTORY_MAX_CLIENTS:
            for k in sorted(_mental_at, key=_mental_at.get)[: len(_mental_at) - HISTORY_MAX_CLIENTS]:
                del _mental_at[k]


PREV_MAX_CHARS = 500  # 응급 판정에 이어 붙이는 직전 사용자 메시지의 최대 길이 (뒤쪽을 쓴다)


def _prev_user_text(history):
    """대화 기록에서 가장 최근 사용자 메시지 1개 (없으면 "")."""
    for t in reversed(history or []):
        if t.get("role") == "user" and t.get("content"):
            return str(t["content"])[-PREV_MAX_CHARS:]
    return ""


def _log_error(what, exc):
    """예외 종류만 남긴다. 예외 메시지·traceback에는 사용자 입력(질문 일부, 위치 등)이 섞일 수 있다."""
    logger.error("%s (%s)", what, type(exc).__name__)


def _route(message, history):
    """의도 분류. 클라이언트가 없거나 실패/시간 초과면 의학 질문 + 원 입력 (예전 흐름).
    실패로 의학 질문 처리한 경우는 "fallback": True (generate.route 안의 실패도 같은 표시를 붙인다)."""
    fallback = {"intent": "medical", "query": message, "reply": "", "fallback": True}
    if generate._client is None:
        return fallback
    fut = _pool.submit(generate.route, message, history)
    try:
        return fut.result(timeout=ROUTE_TIMEOUT)
    except FutureTimeout:
        logger.warning("의도 분류 시간 초과 (%ss) → 의학 질문으로 처리", ROUTE_TIMEOUT)
    except Exception as e:
        _log_error("의도 분류 실패 → 의학 질문으로 처리", e)
    return fallback


def _answer_part(message, emergency_flag=False):
    result = generate.answer(message, emergency=emergency_flag)  # mode="rag"
    # 보류일 때 generate는 (관련 없는) 검색 청크를 그대로 담아 보내므로 근거로 내보내지 않는다
    sources = [] if result["insufficient"] else attach_evidence(result["sources"])
    return {
        "answer": result["answer"],
        "insufficient": bool(result["insufficient"]),
        "sources": sources,
        "reason": result.get("reason"),  # 보류 이유 (응답에는 내보내지 않고 chat()이 E1 처리에 쓴다)
    }


def _dept_part(message):
    from .recommend_dept import (
        recommend_dept,
    )  # 지연 import: 키 설정 이후에 처음 import

    return recommend_dept(message)


def _emergency_field(a):
    """응답의 emergency 필드. 안내할 것이 없으면(NONE이고 MENTAL_INFO도 아니면) None(null)."""
    notices = a.notices
    if not notices:
        return None
    return {
        "level": a.level,  # 가장 높은 등급: "E1_MENTAL" | "E1" | "E2" | "NONE" (MENTAL_INFO만 있으면 NONE)
        "flags": list(a.flags),  # 표시할 등급들 (표시 순서). 예: ["E1", "E1_MENTAL"]
        "items": list(a.items),  # 별표 1 항목 ID
        "notices": notices,  # [{"type": 등급 또는 "MENTAL_INFO", "text": 문구}] 표시 순서
    }


def _with_notices(a, body):
    """EMERGENCY_NOTICE_IN_ANSWER가 켜져 있으면 안내 문구를 body 앞에 붙인다 (body가 비어 있으면 안내만)."""
    if not (EMERGENCY_NOTICE_IN_ANSWER and a.notices):
        return body
    # 응급 안내(E1/E1_MENTAL/E2)는 본문 앞, MENTAL_INFO(상담 번호 안내)는 본문 뒤
    head = [n["text"] for n in a.notices if n["type"] != emergency.MENTAL_INFO]
    tail = [n["text"] for n in a.notices if n["type"] == emergency.MENTAL_INFO]
    return NOTICE_SEP.join(head + ([body] if body else []) + tail)


def _scrub(text, where):
    """"응급이 아니다" 단정 문장 제거. 로그에는 검출 사실(위치, 개수)만 남긴다."""
    cleaned, n = emergency.remove_not_emergency_claims(text)
    if n:
        logger.warning("응급 단정 표현 제거 where=%s count=%d", where, n)
    return cleaned


def _scrub_hospital(hospital):
    if hospital and hospital.get("reason"):
        hospital = {**hospital, "reason": _scrub(hospital["reason"], "dept_reason")}
    return hospital


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    """① 응급 판정 → ② 의도 분류 → ③ 갈래별 처리.
    의학 질문이면 답변 생성과 진료과 추천을 동시에 돌린다. 한쪽이 실패/시간 초과여도 다른 쪽 결과는 돌려준다."""
    key = _client_key(req, request)
    history = (
        [t.model_dump() for t in req.history] if req.history is not None else _history_for(key)
    )

    # ① 응급 판정 (키워드 ∪ Gemini, 직렬). 로그에는 등급·항목 ID·판정 경로만 남긴다.
    # 직전 사용자 메시지 1개와 이어 붙여 판정한다 ("계속 그래요" 같은 짧은 후속 입력이 응급 문맥을 잃지 않도록).
    # 서버가 기억하는 대화(메모리 30분)에서만 가져오며, E1_MENTAL 턴은 기록하지 않으므로 이어 붙지 않는다.
    prev = _prev_user_text(history)
    a = emergency.assess(f"{prev} {req.message}" if prev else req.message)
    # 직전 턴이 E1_MENTAL이었다면(30분 이내) 방법·수단·복용량·고통을 묻는 후속 질문도 E1_MENTAL로 올리고,
    # 그 밖의 질문은 일반 흐름 + 상담 번호 안내(MENTAL_INFO)로 보낸다. 로그에는 after_mental 여부만 남긴다.
    after = _mental_recent(key)
    if after:
        a, _ = emergency.after_mental(a, req.message)
    logger.info(
        "emergency level=%s items=%s paths=%s mental_info=%s with_prev=%s after_mental=%s",
        a.level,
        ",".join(a.items),
        ",".join(a.paths),
        a.mental_info,
        bool(prev),
        after,
    )
    emerg = _emergency_field(a)

    # E1_MENTAL(1-자): 위기 안내만. 라우터·검색·답변·진료과 추천은 실행하지 않는다 (일반 답변이 방법·용량 정보를 담을 위험).
    # 1-다-2 등 E1과 같이 걸리면 E1 안내가 먼저 나가고(notices 순서), 진료과는 응급의학과로 고정한다.
    # 이 턴은 대화 기록에도 남기지 않는다.
    if emergency.E1_MENTAL in a.flags:
        _mark_mental(key)  # 시각만 갱신한다 (원문은 저장하지 않는다)
        return {
            "answer": _with_notices(a, ""),
            "insufficient": False,
            "sources": [],
            "hospital": emergency.fixed_emergency_hospital() if emergency.E1 in a.flags else None,
            "intent": "emergency",
            "emergency": emerg,
        }

    is_e1 = a.level == emergency.E1

    # ② 의도 분류
    r = _route(req.message, history)
    if is_e1 and r["intent"] in ("smalltalk", "off_topic"):
        # E1이면 off_topic·잡담 문구를 내보내지 않는다 → 의학 질문으로 처리
        r = {"intent": "medical", "query": req.message, "reply": ""}
    intent, query = r["intent"], r["query"] or req.message
    route_failed = bool(r.get("fallback"))
    logger.info("intent=%s route_failed=%s", intent, route_failed)  # 질문 내용은 로그에 남기지 않는다

    # 인사·잡담 / 의학과 무관 → 검색·진료과 추천 없이 짧게 응답
    if intent in ("smalltalk", "off_topic"):
        _remember(key, req.message, r["reply"])
        return {
            "answer": _with_notices(a, r["reply"]),
            "insufficient": False,
            "sources": [],
            "hospital": None,
            "intent": intent,
            "emergency": emerg,
        }

    # 의학 질문 / 후속 질문 → (다시 쓴) 질문으로 검색 + 답변 ∥ 진료과 추천
    start = time.monotonic()
    search_ready = search._index is not None
    fut_answer = _pool.submit(_answer_part, query, is_e1) if search_ready else None
    # E1: 진료과는 응급의학과·응급실로 고정 (Gemini 호출 생략)
    fut_dept = None if is_e1 else _pool.submit(_dept_part, query)
    hospital = emergency.fixed_emergency_hospital() if is_e1 else None

    # 진료과 추천 (실패 → hospital=None)
    if fut_dept is not None:
        try:
            hospital = fut_dept.result(timeout=DEPT_TIMEOUT)
        except FutureTimeout:
            logger.warning("진료과 추천 시간 초과 (%ss)", DEPT_TIMEOUT)
        except Exception as e:
            _log_error("진료과 추천 실패", e)

    # 답변 (실패 → 오류 안내 + insufficient=True + sources=[])
    ok = False
    if fut_answer is None:
        out = {"answer": MSG_NOT_LOADED, "insufficient": True, "sources": []}
    else:
        remaining = max(0.0, ANSWER_TIMEOUT - (time.monotonic() - start))
        try:
            out = fut_answer.result(timeout=remaining)
            ok = True
        except FutureTimeout:
            logger.warning("답변 생성 시간 초과 (%ss)", ANSWER_TIMEOUT)
            out = {"answer": MSG_ANSWER_TIMEOUT, "insufficient": True, "sources": []}
        except Exception as e:
            _log_error("답변 생성 실패", e)
            out = {"answer": MSG_ANSWER_FAILED, "insufficient": True, "sources": []}

    # E1: 보류 문구는 내보내지 않는다. A("병원에 직접 문의하세요"), B("증상이 계속되면 진료를 받아 보세요") 모두
    # 응급 안내와 어긋나므로 본문을 비우고 안내(notices)만 남긴다. (오류·시간 초과 안내는 보류가 아니므로 그대로 둔다)
    if is_e1 and ok and out.get("reason") in ("not_answerable", "low_score", "no_evidence"):
        out = {"answer": "", "insufficient": True, "sources": [], "reason": out["reason"]}

    # 라우터 실패 + 확장 NONE(보류 상황 A): 라우터가 off_topic으로 걸렀어야 할 무관 질문일 수 있으므로
    # 진료과 추천은 숨기고 A 문구만 낸다. 라우터가 정상이면 "소아과 추천" 같은 병원 행정 질문은 진료과 추천이 유용해 그대로 둔다.
    # (E1은 위에서 본문을 비우고 응급의학과로 고정했으므로 적용하지 않는다)
    if route_failed and not is_e1 and ok and out.get("reason") == "not_answerable":
        logger.info("라우터 실패 + 확장 NONE → 진료과 추천 숨김")
        hospital = None

    # "응급이 아니다" 단정 표현 제거 (Gemini가 만든 답변·진료과 추천 이유)
    body = _scrub(out["answer"], "answer")
    hospital = _scrub_hospital(hospital)

    # 대화 기억: 후속 질문은 다시 쓴 질문을 남겨야 다음 후속 질문도 주제를 따라간다.
    # 오류 안내는 대화 내용이 아니므로 답변으로 남기지 않는다. (안내 문구는 본문이 아니므로 기억하지 않는다)
    _remember(key, query, body if ok else None)

    return {
        "answer": _with_notices(a, body),
        "insufficient": out["insufficient"],
        "sources": out["sources"],
        "hospital": hospital,
        "intent": intent,
        "emergency": emerg,
    }


@app.post("/api/hospitals")
def hospitals(req: HospitalsRequest):
    dept = {
        "department": req.department,
        "dept_code": req.dept_code,
        "reason": req.reason,
        "needs_emergency": req.needs_emergency,
    }
    try:
        from .recommend_hospital import (
            find_nearby,
        )  # 지연 import: 키 설정 이후에 처음 import

        return find_nearby(dept, req.lat, req.lon)
    except Exception as e:
        _log_error("병원 검색 실패", e)  # traceback의 요청 URL에 위치(lat/lon)가 섞일 수 있어 종류만 남긴다
        raise HTTPException(
            status_code=502,
            detail="병원 정보를 가져오지 못했습니다. 잠시 후 다시 시도해 주세요.",
        )
