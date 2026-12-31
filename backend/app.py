"""
AH-PoC  FastAPI 서버 (React ↔ Colab 연결)

엔드포인트
    GET  /api/health     → {search_loaded, generate_ready}
    POST /api/chat       → {answer, insufficient, sources, hospital, intent, emergency}
                           sources[i].evidence_group: "confirmed"(T1·T2·T4~T7) | "case"(T3 개별 증례) — 2026-12-12 추가 필드
                           hospital.departments: 추천 진료과 1~3개 [{department, dept_code, reason}] (관련성 순. 첫 번째 = hospital.department)
                           omitted: 원문과 맞지 않는 수치·약물명이 있어 답변에서 뺀 문장 수 (0이면 필드 없음)
    POST /api/followups  → {questions} 이어서 물어볼 질문 0~3개. 답변을 보여 준 뒤 따로 부른다 (followups.py)
    POST /api/visit-card → {lang, items, questions} 진료 준비 카드 (visit_card.py)
    POST /api/feedback   → {ok} 도움됨/아쉬움 저장. 질문·답변 원문은 받지 않는다 (feedback.py)
    POST /api/hospitals  → find_nearby() 결과 그대로. 좌표(lat, lon) 대신 region {sido, sigungu}로도 검색 (좌표가 있으면 좌표 우선)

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
    EMERGENCY_NOTICE_IN_ANSWER=1이면 notices 문구를 answer 맨 앞에도 붙인다 (기본 0: 프론트가 emergency 필드를 직접 그림).
    개인정보: 사용자 입력 원문은 디스크·로그에 남기지 않는다. 후속 질문용으로 메모리에만 HISTORY_TTL(30분) 동안 보관한다.
    예외 로그에는 예외 종류만 남긴다 (예외 메시지·traceback에 입력이 섞일 수 있음).
    최근 대화: 요청에 history가 있으면 그것을 쓰고, 없으면(현재 프론트는 {message}만 보냄)
    서버가 클라이언트별로 최근 대화를 기억해 둔다 (_history_for / _remember 참고).
"""

import logging
import os
import re
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Annotated, List, Literal, Optional

# 루트의 generate.py / search.py 를 import 하기 위해 저장소 루트를 경로에 추가한다.
# (노트북에서 `import search`로 로드한 것과 같은 모듈 객체를 공유해야 search._index가 보인다)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

import generate
import multilang
import search

from multilang import translate_request

from . import emergency
from .evidence import attach_evidence, case_label_count, default_case_labels_path, load_case_labels

logger = logging.getLogger("ah-poc.app")

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
# cloudflared 터널은 약 100초 뒤 연결을 끊는다 → 파트별로 응답 대기 시간을 제한한다.
ANSWER_TIMEOUT = 40  # 답변 생성(검색 + Gemini) 최대 대기(초)
DEPT_TIMEOUT = 20  # 진료과 추천 최대 대기(초)
FOLLOWUPS_TIMEOUT = 15  # 이어서 물어볼 질문 최대 대기(초)
CARD_TIMEOUT = 40  # 진료 준비 카드 최대 대기(초)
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

# 안내 문구(notices)를 answer 맨 앞에도 붙일지. 기본은 끔(0): 프론트가 emergency 필드를 직접 그리므로
# 켜면 안내가 두 번 나온다. emergency 필드를 그리지 못하는 클라이언트용으로만 EMERGENCY_NOTICE_IN_ANSWER=1.
EMERGENCY_NOTICE_IN_ANSWER = os.environ.get("EMERGENCY_NOTICE_IN_ANSWER", "0").strip().lower() not in (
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
# 위기(E1_MENTAL) 직후 세션의 잡담 응답 (마무리 작업 2026-12-12): 라우터는 위기 턴을 대화 기록에서 못 보므로
# "죽고 싶어요" → "괜찮아요, 그냥 해 본 말이에요"에 "No problem! …" 같은 가벼운 잡담 문구를 냈다. 상담 번호는 MENTAL_INFO 안내가 따로 붙인다.
MSG_AFTER_MENTAL = "말씀해 주셔서 고마워요. 혹시 다시 힘든 마음이 들면 언제든 이야기해 주세요. 상담 전화는 24시간 열려 있어요. 건강에 관해 궁금한 점이 있으면 편하게 물어보세요."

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
    # 같은 질문의 검색어 확장(= 질의 번역) 결과를 대화 기억과 같은 기간만 메모리에 캐시한다 (원문은 저장하지 않음)
    generate.EXPAND_CACHE_TTL = HISTORY_TTL

    # 증례 라벨: 인자로 받은 경로 → 없으면 AHPOC_DATA_DIR/case_labels.json. 파일이 없으면 경고만 남기고 학술지는 모두 T2
    path = case_labels_path or default_case_labels_path()
    if path:
        load_case_labels(path)
        n_docs, n_case = case_label_count()
        logger.info("증례 라벨 %d건 로드 (증례 %d건, %s)", n_docs, n_case, path)
    else:
        logger.warning("증례 라벨 경로가 없습니다 (case_labels_path·AHPOC_DATA_DIR 없음) → 학술지 근거는 모두 T2로 표시합니다")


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
    # 선택: 화면 언어 (프론트의 언어 설정, 예: "ja"). 답변 언어는 질문에서 감지하고,
    # 한자만 있는 짧은 질문처럼 감지가 애매할 때만 이 값을 따른다.
    lang: Optional[str] = Field(default=None, max_length=20)


class RegionPick(BaseModel):
    # 위치 권한을 거부했거나 위치를 얻지 못했을 때 사용자가 고른 지역 (저장하지 않는다)
    sido: str = Field(min_length=1, max_length=30)
    sigungu: str = Field(default="", max_length=30)


class HospitalsRequest(BaseModel):
    # 프론트가 /api/chat의 hospital 객체를 펼쳐서 보낸다
    department: str
    dept_code: Optional[str] = None
    reason: str = ""
    needs_emergency: bool = False
    lat: Optional[float] = Field(default=None, ge=-90, le=90)
    lon: Optional[float] = Field(default=None, ge=-180, le=180)
    lang: Optional[str] = Field(default=None, max_length=20)  # 안내 문구(message) 언어. 병원 이름·주소는 번역하지 않는다
    region: Optional[RegionPick] = None  # 좌표 대신 지역으로 검색 (좌표가 있으면 좌표 우선)


class FollowupsRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=20000)
    lang: Optional[str] = Field(default=None, max_length=20)  # 답변 언어


class VisitCardRequest(BaseModel):
    # 이 화면에서 사용자가 직접 쓴 증상·질문 (오래된 것 → 최근 순). 저장하지 않는다
    messages: List[Annotated[str, Field(max_length=2000)]] = Field(min_length=1, max_length=10)
    lang: Optional[str] = Field(default=None, max_length=20)  # 사용자 언어. 한국어가 아니면 한국어를 함께 적는다


class FeedbackRequest(BaseModel):
    id: str = Field(pattern=r"^[A-Za-z0-9-]{8,64}$")  # 말풍선마다 만든 임의 ID (세션 ID 아님)
    rating: Literal["up", "down", "none"]  # none: 취소
    lang: Optional[Literal["ko", "en", "zh", "ja"]] = None
    intent: Optional[Literal["medical", "followup"]] = None
    insufficient: bool = False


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


# 응급 판정 다음 턴 처리용: 직전 턴의 최종 응급 항목 ID만 (원문 없음) 대화 기록과 같은 키·기간으로 메모리에 둔다.
# 이번 메시지가 직전 말을 잇는 것(후속 질문·짧은 말)일 때만 이 항목을 이어받는다. 새 질문이면 이번 메시지만으로 판정한다.
_emerg_items = {}  # key → {"at": time.monotonic(), "items": (항목 ID, ...)}
_emerg_lock = threading.Lock()
SHORT_FOLLOWUP_CHARS = 8  # 한글·한자·가나: 공백 뺀 글자 수가 이 이하면 "계속 그래요" 같은 이어지는 말로 본다
SHORT_FOLLOWUP_WORDS = 4  # 라틴 문자: 단어 수가 이 이하면 ("still the same", "it got worse")


def _is_short_followup(message):
    m = (message or "").strip()
    if re.search(r"[A-Za-z]", m) and not re.search(r"[\uac00-\ud7a3\u3040-\u30ff\u4e00-\u9fff]", m):
        return len(re.findall(r"[A-Za-z0-9']+", m)) <= SHORT_FOLLOWUP_WORDS
    return len(re.sub(r"[\s\W_]+", "", m)) <= SHORT_FOLLOWUP_CHARS


def _last_emergency_items(key):
    now = time.monotonic()
    with _emerg_lock:
        _sweep_expired(_emerg_items, now)
        entry = _emerg_items.get(key)
        return tuple(entry["items"]) if entry else ()


def _remember_emergency(key, items):
    """이번 턴 최종 항목 ID를 기억한다 (1-자는 _mental_at이 따로 다루므로 뺀다). 없으면 빈 값으로 덮어쓴다."""
    now = time.monotonic()
    with _emerg_lock:
        _sweep_expired(_emerg_items, now)
        _emerg_items[key] = {"at": now, "items": tuple(i for i in items if i != "1-자")}
        if len(_emerg_items) > HISTORY_MAX_CLIENTS:
            for k in sorted(_emerg_items, key=lambda k: _emerg_items[k]["at"])[: len(_emerg_items) - HISTORY_MAX_CLIENTS]:
                del _emerg_items[k]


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


# "한국어로 해석해줘" 처리용: 직전 응답(본문·근거·진료과·응급 판정)을 대화 기록과 같은 키·기간으로 메모리에만 둔다. 사용자 입력은 넣지 않는다.
# 번역한 턴은 여기에도 대화 기록에도 남기지 않는다 → 이어서 "영어로도"라고 하면 번역본이 아니라 처음 답변을 옮긴다.
_last_replies = {}  # key → {"at", "text", "lang", "sources", "insufficient", "omitted", "hospital", "assessment"}
_last_lock = threading.Lock()
MSG_TRANSLATE_NONE = "번역할 이전 답변이 없어요. 먼저 궁금한 증상이나 질병에 대해 물어봐 주세요."
MSG_TRANSLATE_FAILED = "답변을 번역하지 못했습니다. 잠시 후 다시 시도해 주세요."


def _remember_reply(key, lang, assessment, text="", sources=(), insufficient=False, omitted=0, hospital=None):
    now = time.monotonic()
    with _last_lock:
        _sweep_expired(_last_replies, now)
        _last_replies[key] = {"at": now, "text": text, "lang": lang, "sources": list(sources), "insufficient": insufficient,
                              "omitted": omitted, "hospital": hospital, "assessment": assessment}
        if len(_last_replies) > HISTORY_MAX_CLIENTS:
            for k in sorted(_last_replies, key=lambda k: _last_replies[k]["at"])[: len(_last_replies) - HISTORY_MAX_CLIENTS]:
                del _last_replies[k]


def _last_reply(key):
    now = time.monotonic()
    with _last_lock:
        _sweep_expired(_last_replies, now)
        return _last_replies.get(key)


def _translate_reply(last, target):
    """직전 응답을 target 언어로 → {"answer", "sources", "insufficient", "omitted", "hospital"}. 실패하면 예외."""
    from .translate import translate

    out = {k: last[k] for k in ("sources", "insufficient", "omitted", "hospital")}
    text, hospital, src = last["text"], last["hospital"], last["lang"]
    if target == src:
        return {"answer": text, **out}
    # 보류·오류 같은 고정 문구는 이미 있는 번역을 쓴다
    fixed = next((m for m in multilang.MESSAGES.values() if text and m.get(src) == text), None)
    if emergency.E1 in last["assessment"].flags and hospital:
        hospital = emergency.fixed_emergency_hospital(**_lang_kw(target))
        reasons = []
    else:
        reasons = [r for r in dict.fromkeys(
            [(hospital or {}).get("reason")] + [d.get("reason") for d in (hospital or {}).get("departments") or []]) if r]
    texts = ([text] if text and not fixed else []) + reasons
    done, removed = {}, 0
    if texts:
        translated, removed = translate(texts, target, [s.get("text") or "" for s in last["sources"]])
        done = dict(zip(texts, translated))
    if reasons:
        hospital = {**hospital, "reason": done.get(hospital.get("reason"), "")}
        if hospital.get("departments"):
            hospital["departments"] = [{**d, "reason": done.get(d.get("reason"), "")} for d in hospital["departments"]]
    answer = fixed[target] if fixed else _scrub(done.get(text, ""), "translation")
    return {**out, "answer": answer, "omitted": last["omitted"] + removed, "hospital": _scrub_hospital(hospital)}


def _translation_turn(req, key, lang, a_cur, after):
    """직전 답변을 다른 언어로 보여 달라는 요청이면 응답을, 아니면 None을 돌려준다."""
    if a_cur.level != emergency.NONE:  # 응급 표현이 있으면 번역 요청으로 보지 않는다
        return None
    ask = translate_request.parse(req.message)
    if ask is None:
        return None
    last = _last_reply(key)
    if last is None:
        if not ask.lang:
            return None
        return {"answer": _msg("translate.none", ask.lang, MSG_TRANSLATE_NONE), "insufficient": False, "sources": [],
                "hospital": None, "intent": "translate", "emergency": _emergency_field(a_cur, ask.lang), **_lang_kw(ask.lang)}
    target = translate_request.target(ask, last["lang"], lang, multilang.normalize(req.lang))
    if target is None:
        return None
    logger.info("intent=translate from=%s to=%s", last["lang"], target)
    a = emergency.merge(last["assessment"], a_cur)  # 직전 응답의 응급 안내도 그 언어로 다시 보여 준다
    emerg = _emergency_field(a, target)
    if emerg is not None and (after or emergency.E1_MENTAL in a.flags):
        emerg["mental_session"] = True
    try:
        out = _pool.submit(_translate_reply, last, target).result(timeout=ANSWER_TIMEOUT)
    except Exception as e:  # 시간 초과 포함
        _log_error("번역 실패", e)
        out = {"answer": _msg("translate.failed", target, MSG_TRANSLATE_FAILED), "insufficient": False, "sources": [], "hospital": None}
    omitted = out.pop("omitted", 0)
    return {**out, "answer": _with_notices(a, out["answer"], target), "intent": "translate", "emergency": emerg,
            **({"omitted": omitted} if omitted else {}), **_lang_kw(target)}


PREV_MAX_CHARS = 500  # 응급 판정에 이어 붙이는 직전 사용자 메시지의 최대 길이 (뒤쪽을 쓴다)


def _prev_user_text(history):
    """대화 기록에서 가장 최근 사용자 메시지 1개 (없으면 "")."""
    for t in reversed(history or []):
        if t.get("role") == "user" and t.get("content"):
            return str(t["content"])[-PREV_MAX_CHARS:]
    return ""


def _log_emergency(a, prev, after, continuation):
    logger.info(
        "emergency level=%s items=%s paths=%s mental_info=%s with_prev=%s continuation=%s after_mental=%s",
        a.level, ",".join(a.items), ",".join(a.paths), a.mental_info, bool(prev), continuation, after,
    )


def _log_error(what, exc):
    """예외 종류만 남긴다. 예외 메시지·traceback에는 사용자 입력(질문 일부, 위치 등)이 섞일 수 있다."""
    logger.error("%s (%s)", what, type(exc).__name__)


def _lang_kw(lang):
    """한국어(기본)면 {} → 하위 함수를 예전과 똑같이 호출한다 (한국어 흐름·기존 mock 테스트에 영향 없음).
    다른 언어면 {"lang": lang}."""
    return {} if (lang or multilang.DEFAULT) == multilang.DEFAULT else {"lang": lang}


def _msg(key, lang, ko_text):
    """고정 문구. 한국어는 이 파일의 기존 상수 그대로, 다른 언어는 multilang/messages.json."""
    return ko_text if (lang or multilang.DEFAULT) == multilang.DEFAULT else multilang.msg(key, lang)


# recommend_hospital.find_nearby 가 내는 한국어 안내 문구 → multilang 문구 키 (그 모듈은 고치지 않고 여기서 번역)
_HOSPITAL_MESSAGES = {
    "응급 상황이 의심됩니다. 즉시 119에 연락하거나 가까운 응급실을 방문하세요.": "hospital.emergency_suspected",
    "위치 정보가 없어 근처 병원을 찾을 수 없습니다.": "hospital.no_location",
    "증상만으로 진료과를 정하기 어려워 병원 검색을 생략했습니다.": "hospital.dept_undecided",
    "현재 위치의 행정구역을 확인할 수 없습니다.": "hospital.no_region",
    "근처에서 해당 진료과 병원을 찾지 못했습니다.": "hospital.none_found",
    "선택한 지역에서 해당 진료과 병원을 찾지 못했습니다.": "hospital.none_found_region",
}


def _route(message, history, lang=None):
    """의도 분류. 클라이언트가 없거나 실패/시간 초과면 의학 질문 + 원 입력 (예전 흐름).
    실패로 의학 질문 처리한 경우는 "fallback": True (generate.route 안의 실패도 같은 표시를 붙인다)."""
    fallback = {"intent": "medical", "query": message, "reply": "", "fallback": True}
    if generate._client is None:
        return fallback
    fut = _pool.submit(generate.route, message, history, **_lang_kw(lang))
    try:
        return fut.result(timeout=ROUTE_TIMEOUT)
    except FutureTimeout:
        logger.warning("의도 분류 시간 초과 (%ss) → 의학 질문으로 처리", ROUTE_TIMEOUT)
    except Exception as e:
        _log_error("의도 분류 실패 → 의학 질문으로 처리", e)
    return fallback


def _answer_part(message, emergency_flag=False, lang=None):
    result = generate.answer(message, emergency=emergency_flag, **_lang_kw(lang))  # mode="rag"
    # 보류일 때 generate는 (관련 없는) 검색 청크를 그대로 담아 보내므로 근거로 내보내지 않는다
    sources = [] if result["insufficient"] else attach_evidence(result["sources"])
    return {
        "answer": result["answer"],
        "insufficient": bool(result["insufficient"]),
        "sources": sources,
        "omitted": result.get("omitted", 0),  # 원문과 맞지 않아 뺀 문장 수
        "reason": result.get("reason"),  # 보류 이유 (응답에는 내보내지 않고 chat()이 E1 처리에 쓴다)
    }


def _dept_part(message, lang=None):
    from .recommend_dept import (
        recommend_dept,
    )  # 지연 import: 키 설정 이후에 처음 import

    return recommend_dept(message, **_lang_kw(lang))


def _emergency_field(a, lang=None):
    """응답의 emergency 필드. 안내할 것이 없으면(NONE이고 MENTAL_INFO도 아니면) None(null).
    notices 문구는 사용자 언어로 (lang 없음·한국어면 기존 한국어 문구 그대로)."""
    notices = a.notices_for(lang)
    if not notices:
        return None
    return {
        "level": a.level,  # 가장 높은 등급: "E1_MENTAL" | "E1" | "E2" | "NONE" (MENTAL_INFO만 있으면 NONE)
        "flags": list(a.flags),  # 표시할 등급들 (표시 순서). 예: ["E1", "E1_MENTAL"]
        "items": list(a.items),  # 별표 1 항목 ID
        "notices": notices,  # [{"type": 등급 또는 "MENTAL_INFO", "text": 문구}] 표시 순서
        # (E1_MENTAL 턴과 그 세션의 다음 턴에는 chat()이 "mental_session": true 를 더한다)
    }


def _with_notices(a, body, lang=None):
    """EMERGENCY_NOTICE_IN_ANSWER가 켜져 있으면 안내 문구를 body 앞에 붙인다 (body가 비어 있으면 안내만)."""
    notices = a.notices_for(lang)
    if not (EMERGENCY_NOTICE_IN_ANSWER and notices):
        return body
    # 응급 안내(E1/E1_MENTAL/E2)는 본문 앞, MENTAL_INFO(상담 번호 안내)는 본문 뒤
    head = [n["text"] for n in notices if n["type"] != emergency.MENTAL_INFO]
    tail = [n["text"] for n in notices if n["type"] == emergency.MENTAL_INFO]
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
    if hospital and hospital.get("departments"):  # 복수 진료과: 진료과마다 이유가 있다
        hospital = {**hospital, "departments": [
            {**d, "reason": _scrub(d.get("reason"), "dept_reason")} for d in hospital["departments"]
        ]}
    return hospital


@app.post("/api/chat")
def chat(req: ChatRequest, request: Request):
    """① 응급 판정 → ② 의도 분류 → ③ 갈래별 처리.
    의학 질문이면 답변 생성과 진료과 추천을 동시에 돌린다. 한쪽이 실패/시간 초과여도 다른 쪽 결과는 돌려준다."""
    key = _client_key(req, request)
    # 답변·안내 문구 언어: 이번 메시지에서 감지 (직전 대화·라우터가 다시 쓴 질문이 아니라). 애매하면 화면 언어(req.lang)
    lang = multilang.detect(req.message, hint=req.lang).lang
    logger.info("lang=%s", lang)  # 언어 코드만 남긴다
    history = (
        [t.model_dump() for t in req.history] if req.history is not None else _history_for(key)
    )

    # ① 응급 판정. 로그에는 등급·항목 ID·판정 경로만 남긴다.
    # a_cur : 이번 메시지만으로 판정 (키워드 ∪ Gemini). 새 질문이면 이것을 쓴다 → 응급이 아닌 새 질문에서는 응급 안내가 내려간다.
    # a_cont: 이번 메시지가 직전 말을 잇는 경우(라우터가 followup, 라우터 실패, 또는 "계속 그래요" 같은 짧은 말)에 쓴다.
    #         a_cur ∪ 직전 사용자 메시지와 이어 붙인 키워드 판정 ∪ 직전 턴의 응급 항목 ID (서버 메모리, 원문 없음).
    # (2026-12-12 후속 작업 전에는 항상 직전 메시지와 이어 붙여 판정해, 응급 다음의 새 질문에도 안내가 한 턴 더 남았다)
    prev = _prev_user_text(history)
    a_cur = emergency.assess(req.message)
    a_cont = a_cur
    if prev:
        prev_items = _last_emergency_items(key) if req.history is None else ()
        a_cont = emergency.merge(
            a_cur, emergency.assess(f"{prev} {req.message}", gemini_fn=None),
            extra_items=prev_items, extra_paths=("prev",) if prev_items else (),
        )
    # 직전에 E1_MENTAL이 있었던 세션: 방법·수단·복용량·고통을 묻는 후속 질문은 E1_MENTAL로 올리고,
    # 그 밖의 질문은 일반 흐름 + 상담 번호 안내(MENTAL_INFO)로 보낸다. 세션이 이어지는 동안 표시 시각을 갱신해
    # "괜찮아요" 같은 말이 와도 상담 번호 안내가 남게 한다. 로그에는 after_mental 여부만 남긴다.
    after = _mental_recent(key)
    if after:
        a_cur, _ = emergency.after_mental(a_cur, req.message)
        a_cont, _ = emergency.after_mental(a_cont, req.message)
        _mark_mental(key)

    # E1_MENTAL(1-자): 위기 안내만. 라우터·검색·답변·진료과 추천은 실행하지 않는다 (일반 답변이 방법·용량 정보를 담을 위험).
    # 1-다-2 등 E1과 같이 걸리면 E1 안내가 먼저 나가고(notices 순서), 진료과는 응급의학과로 고정한다.
    # 이 턴은 대화 기록에도 남기지 않는다.
    if emergency.E1_MENTAL in a_cont.flags:  # a_cont ⊇ a_cur: 어느 쪽이든 위기면 위기 안내 (안전 쪽)
        # 이번 메시지 자체가 위기 표현이면 이번 메시지 판정만 쓴다 (직전 턴의 E1 안내를 이어 붙이지 않는다)
        a = a_cur if emergency.E1_MENTAL in a_cur.flags else a_cont
        _log_emergency(a, prev, after, None)
        emerg = _emergency_field(a, lang)
        emerg["mental_session"] = True  # 프론트: 이 세션 동안 상담 번호를 작은 고정 안내로 남긴다
        _mark_mental(key)  # 시각만 갱신한다 (원문은 저장하지 않는다)
        _remember_reply(key, lang, a, hospital=emergency.fixed_emergency_hospital(**_lang_kw(lang)) if emergency.E1 in a.flags else None)
        return {
            "answer": _with_notices(a, "", lang),
            "insufficient": False,
            "sources": [],
            "hospital": emergency.fixed_emergency_hospital(**_lang_kw(lang)) if emergency.E1 in a.flags else None,
            "intent": "emergency",
            "emergency": emerg,
            **_lang_kw(lang),  # 한국어가 아니면 "lang": en | zh | ja
        }

    # "한국어로 해석해줘"처럼 직전 답변을 다른 언어로 보여 달라는 요청: 검색·답변 생성 없이 그 답변을 옮긴다
    translated = _translation_turn(req, key, lang, a_cur, after)
    if translated is not None:
        return translated

    # ② 의도 분류
    r = _route(req.message, history, lang)
    continuation = r["intent"] == "followup" or bool(r.get("fallback")) or _is_short_followup(req.message)
    a = a_cont if continuation else a_cur
    is_e1 = a.level == emergency.E1
    _log_emergency(a, prev, after, continuation)
    emerg = _emergency_field(a, lang)
    if after and emerg is not None:
        emerg["mental_session"] = True  # 직전에 E1_MENTAL이 있었던 세션 (프론트 고정 안내 유지)
    _remember_emergency(key, a.items)
    if is_e1 and r["intent"] in ("smalltalk", "off_topic"):
        # E1이면 off_topic·잡담 문구를 내보내지 않는다 → 의학 질문으로 처리
        r = {"intent": "medical", "query": req.message, "reply": ""}
    intent, query = r["intent"], r["query"] or req.message
    route_failed = bool(r.get("fallback"))
    logger.info("intent=%s route_failed=%s", intent, route_failed)  # 질문 내용은 로그에 남기지 않는다

    # 인사·잡담 / 의학과 무관 → 검색·진료과 추천 없이 짧게 응답
    if intent in ("smalltalk", "off_topic"):
        reply = r["reply"]
        if after:  # 위기 직후 세션: 잡담·무관(off_topic) 모두 고정 문구 ("그냥 해 본 말이에요"가 off_topic 거절 문구를 받지 않게)
            reply = _msg("smalltalk.after_mental", lang, MSG_AFTER_MENTAL)
        _remember(key, req.message, reply)
        _remember_reply(key, lang, a, reply)
        return {
            "answer": _with_notices(a, reply, lang),
            "insufficient": False,
            "sources": [],
            "hospital": None,
            "intent": intent,
            "emergency": emerg,
            **_lang_kw(lang),  # 한국어가 아니면 "lang": en | zh | ja
        }

    # 의학 질문 / 후속 질문 → (다시 쓴) 질문으로 검색 + 답변 ∥ 진료과 추천
    start = time.monotonic()
    search_ready = search._index is not None
    fut_answer = _pool.submit(_answer_part, query, is_e1, **_lang_kw(lang)) if search_ready else None
    # E1: 진료과는 응급의학과·응급실로 고정 (Gemini 호출 생략)
    fut_dept = None if is_e1 else _pool.submit(_dept_part, query, **_lang_kw(lang))
    hospital = emergency.fixed_emergency_hospital(**_lang_kw(lang)) if is_e1 else None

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
        out = {"answer": _msg("app.not_loaded", lang, MSG_NOT_LOADED), "insufficient": True, "sources": []}
    else:
        remaining = max(0.0, ANSWER_TIMEOUT - (time.monotonic() - start))
        try:
            out = fut_answer.result(timeout=remaining)
            ok = True
        except FutureTimeout:
            logger.warning("답변 생성 시간 초과 (%ss)", ANSWER_TIMEOUT)
            out = {"answer": _msg("app.answer_timeout", lang, MSG_ANSWER_TIMEOUT), "insufficient": True, "sources": []}
        except Exception as e:
            _log_error("답변 생성 실패", e)
            out = {"answer": _msg("app.answer_failed", lang, MSG_ANSWER_FAILED), "insufficient": True, "sources": []}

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
    _remember_reply(key, lang, a, body, out["sources"], out["insufficient"], out.get("omitted", 0), hospital)

    return {
        "answer": _with_notices(a, body, lang),
        "insufficient": out["insufficient"],
        "sources": out["sources"],
        "hospital": hospital,
        "intent": intent,
        "emergency": emerg,
        **({"omitted": out["omitted"]} if out.get("omitted") else {}),
        **_lang_kw(lang),  # 한국어가 아니면 "lang": en | zh | ja (한국어 응답 모양은 예전 그대로)
    }


@app.post("/api/followups")
def followups(req: FollowupsRequest):
    """없어도 되는 기능이라 실패하면 오류 대신 빈 목록을 준다 (화면에는 버튼이 안 나올 뿐이다)."""
    if generate._client is None:
        return {"questions": []}
    from .followups import suggest

    fut = _pool.submit(suggest, req.question, req.answer, req.lang)
    try:
        return {"questions": fut.result(timeout=FOLLOWUPS_TIMEOUT)}
    except Exception as e:  # 시간 초과 포함
        fut.cancel()
        _log_error("이어서 물어볼 질문 실패", e)
        return {"questions": []}


@app.post("/api/visit-card")
def visit_card(req: VisitCardRequest):
    if generate._client is None:
        raise HTTPException(status_code=503, detail="not_ready")
    from .visit_card import build

    fut = _pool.submit(build, req.messages, req.lang)
    try:
        return fut.result(timeout=CARD_TIMEOUT)
    except Exception as e:  # 시간 초과 포함
        fut.cancel()
        _log_error("진료 준비 카드 실패", e)
        raise HTTPException(status_code=502, detail="card_failed")  # 안내 문구는 프론트 i18n card.failed


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    from .feedback import save

    try:
        save(**req.model_dump())
    except OSError as e:
        _log_error("평가 저장 실패", e)
        raise HTTPException(status_code=500, detail="feedback_failed")
    return {"ok": True}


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

        # 지역을 고른 경우에만 region을 넘긴다 (좌표 검색의 호출 모양은 예전 그대로)
        kw = {"region": req.region.model_dump()} if req.region else {}
        result = find_nearby(dept, req.lat, req.lon, **kw)
    except Exception as e:
        _log_error("병원 검색 실패", e)  # traceback의 요청 URL에 위치(lat/lon)가 섞일 수 있어 종류만 남긴다
        raise HTTPException(
            status_code=502,
            detail=_msg("app.hospital_failed", req.lang and multilang.normalize(req.lang),
                        "병원 정보를 가져오지 못했습니다. 잠시 후 다시 시도해 주세요."),
        )
    # 안내 문구만 화면 언어로 바꾼다. 병원 이름·주소·전화는 번역하지 않는다
    lang = multilang.normalize(req.lang)
    if lang and lang != multilang.DEFAULT and isinstance(result, dict) and result.get("message") in _HOSPITAL_MESSAGES:
        result = {**result, "message": multilang.msg(_HOSPITAL_MESSAGES[result["message"]], lang)}
    return result
