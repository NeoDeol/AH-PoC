"""
AH-PoC  B. 생성 모듈

검색 결과(청크)를 근거로 Gemini가 답변을 생성한다.
근거가 부족하면 답변을 보류하고, LLM 단독 vs RAG 정답률을 비교한다.

사용법 (Colab):
    import generate
    generate.setup()                          # 가짜 검색으로 먼저 개발
    generate.setup(search_fn=search.search)   # A의 search.load() 이후 실제 검색으로 교체

    generate.answer("당뇨병 초기 증상은?")              # RAG
    generate.answer("당뇨병 초기 증상은?", mode="llm")  # LLM 단독

    # 챗봇 앞단: 의도 분류 + 후속 질문 재작성 (history는 최근 대화)
    generate.route("그럼 어떻게 해야 해?", history=[
        {"role": "user", "content": "당뇨병 초기 증상은?"},
        {"role": "assistant", "content": "다음, 다뇨, 다식이 대표적입니다 [1]."},
    ])  # → {"intent": "followup", "query": "당뇨병 초기에는 어떻게 관리해야 하나요?", "reply": ""}

    generate.evaluate("/content/data/validation_qa.jsonl", n=20,
                      out_path="/content/drive/MyDrive/AH-PoC/eval_b.jsonl")

반환 형식 (계획서 §6):
    answer() → {"answer", "sources", "insufficient", "top_score", "queries"}
    - sources: search() 결과 청크에 번호 "num"(1부터)과 "cited"(답변에서 인용됐는지)를 붙인 것
               C 역할이 이 청크로 evidence_type()을 계산하고 화면에 표시한다
"""

import json
import os
import random
import re
import time

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
MODEL = "gemini-3.5-flash-lite"
K = 5
MIN_SCORE = 0.60  # 상위 k개 중 최고 코사인 점수가 이보다 낮으면 답변 보류
# (2026-11-28 보정: 의학 질문 0.64~0.73, 무관한 질문 0.45~0.54)
TIMEOUT_MS = int(
    os.environ.get("GEMINI_TIMEOUT_MS", "30000")
)  # Gemini 호출 1회 제한 시간 (계획서 30초)
SLEEP = 4  # 평가 시 호출 간격(초). 무료 한도(분당 호출 수)에 걸리면 늘린다
INSUFFICIENT = "제공된 자료에서 확인할 수 없습니다."
EXPAND_QUERY = True  # answer()에서 질문을 한국어·영어 검색어로 바꿔 함께 검색 (원천 문서 66%가 영문)

SYS_RAG = f"""당신은 일반인에게 의학 정보를 설명하는 도우미입니다.
규칙:
1. 아래 [자료]에 있는 내용만 근거로 답합니다. 자료에 없는 내용은 추측하지 않습니다.
2. 근거로 쓴 문장 끝에 자료 번호를 [1], [2]처럼 붙입니다.
3. 자료가 질문의 일부에만 해당하면 그 부분만 답하고, 자료로 확인되지 않는 부분은 확인되지 않는다고 밝힙니다.
   질문이 묻는 것(증상, 원인, 치료 등)에 자료가 직접 답하지 않으면 다른 내용으로 대신 채우지 않습니다.
   자료로 답할 수 있는 내용이 전혀 없으면 다른 말 없이 정확히 "{INSUFFICIENT}"라고 답합니다.
4. 사용자가 증상을 말하면 특정 병으로 단정하지 않습니다. 자료에 나온 원인을 "~일 수 있습니다"처럼 가능성으로 설명하고,
   병명 하나만 있는 것처럼 말하지 않습니다.
5. 자료에 위험 신호(예: 호흡곤란, 의식 저하)가 나오면 그런 증상이 있을 때는 즉시 119나 응급실을 이용하라고 안내합니다.
6. 진단을 내리거나 약 용량을 처방하지 않고, 필요하면 진료를 권합니다.
7. 영문 자료도 한국어로 풀어서 설명합니다.
8. 질문과 직접 관련 없는 자료 내용은 답에 넣지 않습니다.
9. 5문장 이내로 쉽게 답합니다."""

SYS_LLM = """당신은 일반인에게 의학 정보를 설명하는 도우미입니다.
진단을 내리거나 약 용량을 처방하지 않고, 필요하면 진료를 권합니다.
5문장 이내로 쉽게 답합니다."""

SYS_QUERY = """사용자의 건강 질문을 의학 문서 검색용 검색어로 바꿉니다.
- ko: 핵심 의학 용어 위주의 한국어 검색어 (구어체는 의학 용어로. 예: "열이나" → "발열")
- en: 같은 내용의 영어 검색어
- 질문에 없는 병명을 추측해서 넣지 않습니다.
JSON으로만 답합니다: {"ko": "...", "en": "..."}"""

MSG_OFF_TOPIC = "저는 의학·건강 관련 질문만 도와드릴 수 있어요. 증상이나 질병, 치료에 대해 물어봐 주세요."
MSG_SMALLTALK = "안녕하세요! 궁금한 증상이나 질병, 건강 정보에 대해 물어봐 주세요."
INTENTS = ("smalltalk", "medical", "followup", "off_topic")
HISTORY_TURNS = 6  # 분류에 넘기는 최근 메시지 수 (사용자+도우미 합쳐서, 3턴)

SYS_ROUTE = """당신은 의학 정보 챗봇의 앞단에서 사용자 입력을 분류하는 라우터입니다.
[이전 대화]와 [현재 입력]을 보고 현재 입력을 아래 4가지 중 하나로 분류합니다.

- smalltalk : 인사, 감사, 작별, 챗봇에 대한 짧은 잡담 (예: "안녕", "고마워", "넌 누구야?")
- medical   : 그 자체로 이해되는 의학·건강 질문이나 증상 호소 (예: "당뇨병 초기 증상은?", "머리가 아프고 열이 나")
- followup  : 이전 대화를 봐야 뜻이 통하는 후속 질문 (예: "그럼 어떻게 해야 해?", "그게 무슨 뜻이야?", "아이도 그래?")
- off_topic : 의학·건강과 무관한 요청 (예: "비트코인 시세", "파이썬 코드 짜줘", "오늘 날씨")

규칙:
1. 증상·통증·몸 상태를 말하면 짧거나 구어체여도 medical입니다 (예: "배 아파", "어지러워").
2. 인사와 의학 질문이 섞이면 의학 쪽으로 분류합니다 (예: "고마워, 그럼 두통은?" → followup 또는 medical).
3. "그거", "그럼", "그게" 같은 지시어가 이전 대화의 의학 주제를 가리키면 followup입니다.
   이전 대화가 없거나 가리키는 대상이 없으면 medical로 분류하고 입력을 그대로 둡니다.
4. 애매하면 medical로 분류합니다.

query 작성:
- medical  : 현재 입력을 그대로 씁니다.
- followup : 이전 대화를 반영해, 대화 없이도 이해되는 독립된 한국어 질문 한 문장으로 다시 씁니다.
             이전 대화에 나온 병명·증상은 넣되, 대화에 없는 병명을 추측해서 넣지 않습니다.
             (예: 이전에 당뇨병 초기 증상을 이야기했고 "그럼 어떻게 해야 해?" → "당뇨병 초기에는 어떻게 관리해야 하나요?")
- smalltalk, off_topic : 빈 문자열.

reply 작성:
- smalltalk : 한국어로 1~2문장의 짧고 친근한 응답. 의학 정보는 넣지 않고, 건강 관련 질문을 하도록 안내합니다.
- 나머지    : 빈 문자열.

JSON으로만 답합니다: {"intent": "...", "query": "...", "reply": "..."}"""

SYS_MCQ = """다음은 의학 객관식 문제입니다. [자료]가 주어지면 참고하되, 최종 판단은 스스로 합니다.
설명 없이 마지막 줄에 "정답: 번호" 형식으로만 답합니다."""

# ---------------------------------------------------------------------------
# 전역 상태
# ---------------------------------------------------------------------------
_client = None
_search_fn = None
_search_kind = (
    "fake"  # "real" | "fake" — 평가 결과에 기록해 가짜 검색 결과가 섞이지 않게 한다
)


def _log(msg):
    print(f"[generate] {msg}", flush=True)


def _fake_search(question, k=5):
    """A의 search()가 준비되기 전 개발용. 반환 형식만 실제와 같다."""
    fake = [
        {
            "text": "당뇨병의 대표적인 초기 증상은 다음(多飮), 다뇨(多尿), 다식(多食)이며, "
            "체중 감소와 피로감이 동반될 수 있습니다.",
            "src": "대한의학회",
            "lang": "ko",
            "score": 0.71,
            "c_id": "fake_1",
            "ds": "esstl",
        },
        {
            "text": "Common symptoms of type 2 diabetes include increased thirst, frequent "
            "urination, blurred vision and slow-healing sores.",
            "src": "medlineplus",
            "lang": "en",
            "score": 0.66,
            "c_id": "fake_2",
            "ds": "prof",
        },
        {
            "text": "고혈압 환자는 하루 소금 섭취를 6g 이하로 제한하는 것이 권장됩니다.",
            "src": "guide_kr",
            "lang": "ko",
            "score": 0.40,
            "c_id": "fake_3",
            "ds": "esstl",
        },
    ]
    return fake[:k]


def setup(api_key=None, search_fn=None, model=None):
    """
    api_key   : 생략하면 환경변수 → Colab Secrets 순으로 GEMINI_API_KEY를 찾음
                (VS Code에서 Colab을 쓰면 Secrets를 읽을 수 없으므로 환경변수나 직접 전달)
    search_fn : search.search 를 넘기면 실제 검색, 생략하면 가짜 검색
    """
    global _client, _search_fn, _search_kind, MODEL
    from google import genai
    from google.genai import types

    if api_key is None:
        api_key = os.environ.get("GEMINI_API_KEY")
    if api_key is None:
        from google.colab import userdata  # Secrets는 선택 사항

        api_key = userdata.get("GEMINI_API_KEY")
    _client = genai.Client(
        api_key=api_key, http_options=types.HttpOptions(timeout=TIMEOUT_MS)
    )
    _search_fn = search_fn or _fake_search
    _search_kind = "real" if search_fn else "fake"
    if model:
        MODEL = model
    _log(
        f"모델 {MODEL}, 검색 {'실제' if search_fn else '가짜'}, 제한 시간 {TIMEOUT_MS / 1000:.0f}초"
    )
    if not search_fn:
        _log(
            "※ 가짜 검색입니다. RAG 평가 전에 setup(search_fn=search.search)로 바꾸세요"
        )


# ---------------------------------------------------------------------------
# Gemini 호출 (429 한도 초과 / 503 과부하 / 시간 초과 시 재시도)
# ---------------------------------------------------------------------------
def _call(prompt, system, retries=3, json_mode=False):
    from google.genai import types

    cfg = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0,
        response_mime_type="application/json" if json_mode else None,
    )
    for i in range(retries):
        try:
            r = _client.models.generate_content(
                model=MODEL, contents=prompt, config=cfg
            )
            return (r.text or "").strip()
        except Exception as e:
            msg = str(e)
            retry = any(
                c in msg
                for c in (
                    "429",
                    "500",
                    "503",
                    "RESOURCE_EXHAUSTED",
                    "UNAVAILABLE",
                    "timeout",
                    "timed out",
                    "Timeout",
                )
            )
            if not retry or i == retries - 1:
                raise
            wait = 5 * 2**i
            _log(f"호출 실패 ({msg[:60]}...) → {wait}초 후 재시도")
            time.sleep(wait)


def _format_chunks(chunks, max_chars=1500):
    return "\n\n".join(
        f"[{n}] (출처: {c['src']})\n{c['text'][:max_chars]}"
        for n, c in enumerate(chunks, 1)
    )


# ---------------------------------------------------------------------------
# 검색어 확장: 질문 → 한국어 의학 용어 검색어 + 영어 검색어
# ---------------------------------------------------------------------------
def expand_query(question):
    """→ [원 질문, ko, en] (중복·빈 값 제외). 실패하면 [원 질문]만 (답변은 계속 진행)"""
    queries = [question]
    try:
        raw = _call(question, SYS_QUERY, retries=1, json_mode=True)
        d = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
        for key in ("ko", "en"):
            q = str(d.get(key) or "").strip()
            if q and q not in queries:
                queries.append(q)
    except Exception as e:
        _log(f"검색어 확장 실패 → 원 질문만 사용 ({str(e)[:60]})")
    return queries


def _retrieve(question, k=K):
    """→ (청크 k개, 원 질문 기준 최고 점수, 사용한 검색어들)

    검색어마다 search를 돌려 합치고, 같은 청크는 가장 높은 점수를 남긴 뒤 점수순으로 k개를 고른다.
    (하이브리드의 BM25가 끌어온 무관한 청크보다 의미가 가까운 청크가 위로 온다)
    MIN_SCORE 판단은 보정 기준과 같도록 '원 질문'의 최고 점수로 한다.
    """
    first = _search_fn(question, k=k)
    top = max((c["score"] for c in first), default=0.0)
    if not EXPAND_QUERY or top < MIN_SCORE:  # 의학과 무관한 질문은 확장 호출을 아낀다
        return first, top, [question]

    queries = expand_query(question)
    merged = {}
    for q, chunks in [(question, first)] + [
        (q, _search_fn(q, k=k)) for q in queries[1:]
    ]:
        for c in chunks:
            key = c.get("id", c["c_id"])
            if key not in merged or c["score"] > merged[key]["score"]:
                merged[key] = dict(c, query=q)
    best = sorted(merged.values(), key=lambda c: -c["score"])[:k]
    return best, top, queries


# ---------------------------------------------------------------------------
# 의도 분류 + 후속 질문 재작성 (라우터)
# ---------------------------------------------------------------------------
def _format_history(history, max_chars=500):
    """[{"role": "user"|"assistant", "content": str}, ...] → 프롬프트용 문자열 (최근 HISTORY_TURNS개)"""
    lines = []
    for h in (history or [])[-HISTORY_TURNS:]:
        role = "사용자" if h.get("role") == "user" else "도우미"
        text = re.sub(r"\s+", " ", str(h.get("content") or "")).strip()
        if text:
            lines.append(f"{role}: {text[:max_chars]}")
    return "\n".join(lines)


def route(message, history=None):
    """사용자 입력을 분류하고, 후속 질문이면 독립된 질문으로 다시 쓴다.

    history: 최근 대화 [{"role": "user"|"assistant", "content": "..."}] (오래된 것 → 최근 순)
    → {"intent", "query", "reply"}
       intent: "smalltalk" | "medical" | "followup" | "off_topic"
       query : 검색·진료과 추천에 쓸 독립된 질문 (medical/followup만. 나머지는 "")
       reply : smalltalk / off_topic 일 때 화면에 보낼 짧은 응답
    분류에 실패하면 medical + 원 입력으로 돌려준다 (예전 흐름과 같아짐).
    """
    if _client is None:
        raise RuntimeError("먼저 generate.setup()을 실행하세요")

    fallback = {"intent": "medical", "query": message, "reply": ""}
    hist = _format_history(history)
    prompt = f"[이전 대화]\n{hist or '(없음)'}\n\n[현재 입력]\n{message}"
    try:
        raw = _call(prompt, SYS_ROUTE, retries=2, json_mode=True)
        d = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except Exception as e:
        _log(f"의도 분류 실패 → 의학 질문으로 처리 ({str(e)[:60]})")
        return fallback

    intent = str(d.get("intent") or "").strip().lower()
    if intent not in INTENTS:
        return fallback
    query = str(d.get("query") or "").strip()
    reply = str(d.get("reply") or "").strip()

    if intent == "followup" and not hist:  # 이전 대화가 없으면 재작성할 근거가 없다
        intent = "medical"
    if intent == "medical":
        query = message
    elif intent == "followup":
        query = query or message
    elif intent == "smalltalk":
        query, reply = "", reply or MSG_SMALLTALK
    else:  # off_topic: 문구는 고정 (모델이 무관한 질문에 답해 버리지 않도록)
        query, reply = "", MSG_OFF_TOPIC
    return {"intent": intent, "query": query, "reply": reply}


# ---------------------------------------------------------------------------
# 답변 생성
# ---------------------------------------------------------------------------
def answer(question, mode="rag", k=K):
    """mode: "rag" | "llm" → {"answer", "sources", "insufficient", "top_score", "queries"}
    top_score: 원 질문 검색 상위 k개 중 최고 코사인 (llm 모드는 None). MIN_SCORE 재보정용
    queries  : 실제 검색에 쓴 검색어 (EXPAND_QUERY가 켜져 있으면 원 질문 + 한국어 + 영어)"""
    if _client is None:
        raise RuntimeError("먼저 generate.setup()을 실행하세요")

    if mode == "llm":
        return {
            "answer": _call(question, SYS_LLM),
            "sources": [],
            "insufficient": False,
            "top_score": None,
            "queries": [],
        }

    # 하이브리드는 RRF 순서라 1위가 최고 점수가 아닐 수 있으므로 top은 max로 구한다
    chunks, top, queries = _retrieve(question, k)
    sources = [dict(c, num=n, cited=False) for n, c in enumerate(chunks, 1)]

    if top < MIN_SCORE:  # 1차: 검색 점수로 보류
        return {
            "answer": INSUFFICIENT,
            "sources": sources,
            "insufficient": True,
            "top_score": top,
            "queries": queries,
            "reason": f"max score {top:.3f} < {MIN_SCORE}",
        }

    prompt = f"[자료]\n{_format_chunks(chunks)}\n\n[질문]\n{question}"
    text = _call(prompt, SYS_RAG)
    insufficient = INSUFFICIENT.rstrip(".") in text  # 2차: Gemini가 보류

    # [1], [2, 3], [2,3,4] 형식 모두 인식
    cited = {
        int(x)
        for grp in re.findall(r"\[([\d,\s]+)\]", text)
        for x in re.findall(r"\d+", grp)
    }
    for s in sources:
        s["cited"] = s["num"] in cited
    return {
        "answer": text,
        "sources": sources,
        "insufficient": insufficient,
        "top_score": top,
        "queries": queries,  # 실제로 검색한 검색어 (디버깅용, 화면에는 안 나감)
    }


# ---------------------------------------------------------------------------
# 객관식 평가: LLM 단독 vs RAG
# ---------------------------------------------------------------------------
_CIRCLED = {"①": 1, "②": 2, "③": 3, "④": 4, "⑤": 5}


def parse_choice(text):
    """'정답: 3', '③', '3) ...', '3번' 등에서 보기 번호를 뽑는다. 실패하면 None"""
    if not text:
        return None
    text = str(text).strip()
    m = re.search(r"정답\s*(?:은|는)?\s*[:：]?\s*([1-5①-⑤])", text)
    if not m:
        m = re.match(r"\s*([1-5①-⑤])(?:\s*[\)\.번]|\s|$)", text)
    if not m:
        return None
    g = m.group(1)
    return _CIRCLED.get(g) or int(g)


def _stem(question):
    """검색용: 문제에서 보기 부분을 떼어 낸다 (보기가 검색을 흐리지 않도록)"""
    m = re.search(r"\n\s*(?:①|1\s*[\)\.])", question)
    return question[: m.start()] if m else question


def answer_mcq(question, mode="rag", k=K):
    """→ (예측 번호, 원문, 검색 최고 점수 또는 None)"""
    top = None
    if mode == "rag":
        chunks = _search_fn(_stem(question)[:500], k=k)
        top = max((c["score"] for c in chunks), default=0.0)
        prompt = f"[자료]\n{_format_chunks(chunks, 1000)}\n\n[문제]\n{question}"
    else:
        prompt = f"[문제]\n{question}"
    raw = _call(prompt, SYS_MCQ)
    return parse_choice(raw), raw, top


def evaluate(qa_path, n=20, seed=0, out_path=None, modes=("llm", "rag")):
    """객관식(q_type 1) n문항을 뽑아 모드별 정답률 계산. out_path가 있으면 이어서 실행 가능"""
    qa = [json.loads(l) for l in open(qa_path, encoding="utf-8")]
    mcq = [d for d in qa if str(d["q_type"]) == "1"]
    random.seed(seed)
    sample = random.sample(mcq, min(n, len(mcq)))

    done = {}
    if out_path and os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            r = json.loads(l)
            # 가짜 검색으로 낸 RAG 결과는 재사용하지 않는다 (search 필드가 없는 예전 파일 → 가짜로 간주)
            if r["mode"] == "rag" and r.get("search", "fake") != _search_kind:
                continue
            done[(r["qa_id"], r["mode"])] = r

    rows = []
    for i, d in enumerate(sample, 1):
        gold = parse_choice(d["answer"])
        for mode in modes:
            key = (d["qa_id"], mode)
            if key in done:
                rows.append(done[key])
                continue
            pred, raw, top = answer_mcq(d["question"], mode)
            r = {
                "qa_id": d["qa_id"],
                "ds": d["ds"],
                "domain": d["domain"],
                "mode": mode,
                "gold": gold,
                "pred": pred,
                "correct": gold is not None and pred == gold,
                "search": _search_kind if mode == "rag" else None,
                "top_score": top,  # MIN_SCORE 보정용 (compare.threshold)
                "raw": raw,
            }
            rows.append(r)
            if out_path:
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            time.sleep(SLEEP)
        _log(f"{i}/{len(sample)}")

    print(
        f"\n객관식 {len(sample)}문항 (정답 파싱 실패 {sum(parse_choice(d['answer']) is None for d in sample)}개)"
    )
    if "rag" in modes and _search_kind == "fake":
        print("  ※ RAG는 가짜 검색 결과입니다 — 정답률을 해석하지 마세요")
    for mode in modes:
        rs = [r for r in rows if r["mode"] == mode]
        acc = sum(r["correct"] for r in rs) / max(len(rs), 1)
        miss = sum(r["pred"] is None for r in rs)
        print(f"  {mode:4s} 정답률 {acc:.1%}  (답 번호 파싱 실패 {miss}개)")
    return rows
