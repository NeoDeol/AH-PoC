"""
AH-PoC  FastAPI 서버 (React ↔ Colab 연결)

엔드포인트
    GET  /api/health     → {search_loaded, generate_ready}
    POST /api/chat       → {answer, insufficient, sources, hospital, intent}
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

/api/chat 흐름 (의도 분류 → 갈래)
    입력 + 최근 대화 → generate.route() (Gemini 1회)
       ├─ smalltalk  → 짧은 응답만 (검색 X, 진료과 X)
       ├─ medical    → 검색 + 답변 ∥ 진료과 추천
       ├─ followup   → 이전 대화를 반영해 다시 쓴 질문으로 검색 + 답변 ∥ 진료과 추천
       └─ off_topic  → "의학 관련 질문만 도와드려요" 안내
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


def _history_for(key):
    now = time.monotonic()
    with _hist_lock:
        entry = _histories.get(key)
        if entry is None or now - entry["at"] > HISTORY_TTL:
            return []
        return list(entry["turns"])


def _remember(key, user_text, assistant_text=None):
    now = time.monotonic()
    with _hist_lock:
        entry = _histories.get(key)
        if entry is None or now - entry["at"] > HISTORY_TTL:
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


def _route(message, history):
    """의도 분류. 클라이언트가 없거나 실패/시간 초과면 의학 질문 + 원 입력 (예전 흐름)."""
    fallback = {"intent": "medical", "query": message, "reply": ""}
    if generate._client is None:
        return fallback
    fut = _pool.submit(generate.route, message, history)
    try:
        return fut.result(timeout=ROUTE_TIMEOUT)
    except FutureTimeout:
        logger.warning("의도 분류 시간 초과 (%ss) → 의학 질문으로 처리", ROUTE_TIMEOUT)
    except Exception:
        logger.exception("의도 분류 실패 → 의학 질문으로 처리")
    return fallback


def _answer_part(message):
    result = generate.answer(message)  # mode="rag"
    # 보류일 때 generate는 (관련 없는) 검색 청크를 그대로 담아 보내므로 근거로 내보내지 않는다
    sources = [] if result["insufficient"] else attach_evidence(result["sources"])
    return {
        "answer": result["answer"],
        "insufficient": bool(result["insufficient"]),
        "sources": sources,
    }


def _dept_part(message):
    from .recommend_dept import (
        recommend_dept,
    )  # 지연 import: 키 설정 이후에 처음 import

    return recommend_dept(message)


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    """① 의도 분류 → ② 갈래별 처리.
    의학 질문이면 답변 생성과 진료과 추천을 동시에 돌린다. 한쪽이 실패/시간 초과여도 다른 쪽 결과는 돌려준다."""
    key = _client_key(req, request)
    history = (
        [t.model_dump() for t in req.history] if req.history is not None else _history_for(key)
    )

    r = _route(req.message, history)
    intent, query = r["intent"], r["query"] or req.message
    logger.info("intent=%s query=%r", intent, query if intent == "followup" else "")

    # 인사·잡담 / 의학과 무관 → 검색·진료과 추천 없이 짧게 응답
    if intent in ("smalltalk", "off_topic"):
        _remember(key, req.message, r["reply"])
        return {
            "answer": r["reply"],
            "insufficient": False,
            "sources": [],
            "hospital": None,
            "intent": intent,
        }

    # 의학 질문 / 후속 질문 → (다시 쓴) 질문으로 검색 + 답변 ∥ 진료과 추천
    start = time.monotonic()
    search_ready = search._index is not None
    fut_answer = _pool.submit(_answer_part, query) if search_ready else None
    fut_dept = _pool.submit(_dept_part, query)

    # 진료과 추천 (실패 → hospital=None)
    hospital = None
    try:
        hospital = fut_dept.result(timeout=DEPT_TIMEOUT)
    except FutureTimeout:
        logger.warning("진료과 추천 시간 초과 (%ss)", DEPT_TIMEOUT)
    except Exception:
        logger.exception("진료과 추천 실패")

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
        except Exception:
            logger.exception("답변 생성 실패")
            out = {"answer": MSG_ANSWER_FAILED, "insufficient": True, "sources": []}

    # 대화 기억: 후속 질문은 다시 쓴 질문을 남겨야 다음 후속 질문도 주제를 따라간다.
    # 오류 안내는 대화 내용이 아니므로 답변으로 남기지 않는다.
    _remember(key, query, out["answer"] if ok else None)

    return {**out, "hospital": hospital, "intent": intent}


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
    except Exception:
        logger.exception("병원 검색 실패")
        raise HTTPException(
            status_code=502,
            detail="병원 정보를 가져오지 못했습니다. 잠시 후 다시 시도해 주세요.",
        )
