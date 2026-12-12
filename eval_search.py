"""
AH-PoC  검색 평가 하네스

두 가지 평가셋
    quality   : 검증 QA(scps/validation_qa)에서 고정 시드로 뽑은 300문항 (dev 100 / test 200)
                관련성은 Gemini가 판정(0/1/2). 정답 문장 토큰 재현율·임베딩 코사인은 쓰지 않는다(순환 평가 방지).
    stability : 구어체 증상 질의 40개 × 변형(어순 교체·어미 변경·유의어) → 변형끼리 결과가 얼마나 같은지

하위 명령 (AH-PoC 폴더에서 실행)
    python eval_search.py sample     --qa-dir ../scps/validation_qa             # eval/questions.json (키만 저장)
    python eval_search.py stability-gen                                         # eval/stability_set.json (Gemini 1~2회)
    python eval_search.py run        --data-dir ../scps --bm25-cache ../scps/bm25_index_v1 \
                                     --qa-dir ../scps/validation_qa --set quality --configs dense,bm25,hybrid
    python eval_search.py run        ... --set stability --configs dense,bm25,hybrid,gen_retrieve
    python eval_search.py judge      --qa-dir ../scps/validation_qa --split dev   # 풀의 새 청크만 판정
    python eval_search.py report     --qa-dir ../scps/validation_qa --split dev --ref hybrid
    python eval_search.py report     --set stability
    python eval_search.py export-csv --qa-dir ../scps/validation_qa --split dev --n 40

규칙
    - 튜닝은 dev에서만, 최종 보고는 test로만.
    - 판정 캐시 키 = (sha1(질문), sha1(청크 텍스트)). c_id/id는 청크 방식이 바뀌면 달라지므로 쓰지 않는다.
      판정 모델·프롬프트 버전이 바뀌면 캐시 파일이 따로 생긴다.
    - 풀 = 판정할 split에 대해 저장된 모든 구성(run 파일)의 상위 10개 합집합. 새 구성은 run 후 judge만 다시 돌리면 된다.
    - Recall@10 은 '풀 기준'(풀에 있는 관련 청크 중 상위 10에 든 비율)이라 풀을 이루는 구성 집합에 따라 달라진다.
    - QA 원문은 저장소에 올리지 않는다(questions.json에는 키만). 결과물은 eval/out/ (git 제외).
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / "eval"
OUT_DIR = EVAL_DIR / "out"
QUESTIONS_PATH = EVAL_DIR / "questions.json"
STABILITY_PATH = EVAL_DIR / "stability_set.json"

SEED = 42
K_EVAL = 10           # 구성마다 저장하는 상위 결과 수 (풀 깊이)
K_MAIN = 5            # nDCG@5, P@5
QUERY_MAX_CHARS = 500  # generate.answer_mcq / compare.py 와 같은 질의 길이
JUDGE_PROMPT_VER = "j1"
JUDGE_TEXT_CHARS = 1500  # 청크 최대 길이 1,494자 → 사실상 전문
BOOTSTRAP = 2000

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _log(msg):
    print(f"[eval] {msg}", flush=True)


def sha1(s):
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _read_json(path, default=None):
    if not Path(path).exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def peak_rss_mb():
    """프로세스 피크 메모리(MB). Windows: peak working set, Linux/Colab: ru_maxrss"""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)
        if peak:
            return round(peak / 2**20)
    except Exception:
        pass
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except Exception:
        return None


def env_info():
    info = {"platform": platform.platform(), "python": platform.python_version()}
    try:
        import torch

        info["cuda"] = torch.cuda.is_available()
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        info["cuda"] = None
    try:
        import psutil

        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    return info


# ---------------------------------------------------------------------------
# 검증 QA 로드 (파일명이 깨져 있어도 동작하도록 파일명은 쓰지 않는다)
# ---------------------------------------------------------------------------
def load_qa(qa_dir):
    """→ {"esstl:1103": {"qa_id", "ds", "q_type", "domain", "question", "answer"}}"""
    qa = {}
    for root, _, files in os.walk(qa_dir):
        parts = Path(root).as_posix().lower()
        ds = "esstl" if "esstl" in parts else ("prof" if "prof" in parts else None)
        if ds is None:
            continue
        for fn in files:
            if not fn.lower().endswith(".json"):
                continue
            with open(os.path.join(root, fn), encoding="utf-8-sig") as f:
                d = json.load(f)
            key = f"{ds}:{d['qa_id']}"
            if key in qa:
                raise ValueError(f"중복 QA 키: {key}")
            qa[key] = {
                "qa_id": d["qa_id"],
                "ds": ds,
                "q_type": int(d["q_type"]),
                "domain": d.get("domain"),
                "question": d["question"],
                "answer": str(d["answer"]),
            }
    if not qa:
        raise FileNotFoundError(f"QA 파일을 찾지 못함: {qa_dir}")
    return qa


def query_of(rec):
    """검색 질의: 객관식은 보기를 뗀 지문(generate._stem), 길이는 500자로 제한"""
    import generate

    q = rec["question"]
    if rec["q_type"] == 1:
        q = generate._stem(q)
    return q.strip()[:QUERY_MAX_CHARS]


def load_split(split, qa_dir):
    """→ [(qkey, query, rec)]"""
    qs = _read_json(QUESTIONS_PATH)
    if qs is None:
        raise FileNotFoundError("eval/questions.json 이 없음 → 먼저 `sample` 실행")
    keys = qs["dev"] + qs["test"] if split == "all" else qs[split]
    qa = load_qa(qa_dir)
    return [(k, query_of(qa[k]), qa[k]) for k in keys]


def _set_hash(set_name):
    """안정성셋/무관 질문 세트의 내용 해시 (품질셋은 키만 쓰므로 None). run 결과가 현재 세트 기준인지 확인하는 데 쓴다."""
    if set_name == "stability":
        return sha1("|".join(t for _, t, _ in load_stability()))
    if set_name == "offtopic":
        return sha1("|".join(t for _, t, _ in load_offtopic()))
    if set_name == "holdout":
        return sha1("|".join(t for _, t, _ in load_holdout()))
    return None


HOLDOUT_PATH = EVAL_DIR / "offtopic_holdout.json"


def load_holdout():
    """수정 프롬프트 확인용 세트 → [(f"h:<id>", text, label)]  label = none(NONE이어야 함) | health(NONE이면 안 됨)"""
    return [(f"h:{x['id']}", x["text"], x["label"]) for x in _read_json(HOLDOUT_PATH)["items"]]


def load_offtopic():
    """무관 질문 세트 → [(f"o:<id>", text, kind)]  kind = nonmed(비의학) | near(의학 유사)"""
    return [(f"o:{x['id']}", x["text"], x["kind"]) for x in _read_json(EVAL_DIR / "offtopic_set.json")["items"]]


def load_set(name, qa_dir):
    """run/report 가 쓰는 평가셋: quality(300문항) | stability(구어체 40그룹) | offtopic(무관 질문 40개)"""
    if name == "quality":
        return load_split("all", qa_dir)
    if name == "stability":
        return load_stability()
    if name == "offtopic":
        return load_offtopic()
    if name == "holdout":
        return load_holdout()
    raise ValueError(f"알 수 없는 평가셋: {name}")


def load_stability():
    st = _read_json(STABILITY_PATH)
    if st is None:
        raise FileNotFoundError("eval/stability_set.json 이 없음 → 먼저 `stability-gen` 실행")
    items = []
    for g in st["groups"]:
        for vi, text in enumerate([g["base"]] + g["variants"]):
            items.append((f"s{g['gid']}:{vi}", text, None))
    return items


# ---------------------------------------------------------------------------
# sample: 고정 시드 300문항 (q_type 1/2/3 × ds 층화) → dev 100 / test 200
# ---------------------------------------------------------------------------
def cmd_sample(a):
    qa = load_qa(a.qa_dir)
    rng = random.Random(a.seed)
    strata = [(qt, ds) for qt in (1, 2, 3) for ds in ("esstl", "prof")]
    per = a.n // len(strata)
    dev_total = a.n_dev
    dev, test, detail = [], [], {}
    for si, (qt, ds) in enumerate(strata):
        pool = sorted((k for k, r in qa.items() if r["q_type"] == qt and r["ds"] == ds),
                      key=lambda k: int(k.split(":")[1]))
        pick = rng.sample(pool, per)
        # dev를 층마다 고르게: 남은 dev 수를 남은 층 수로 나눠 올림
        n_dev = -(-dev_total // (len(strata) - si))
        dev_total -= n_dev
        dev += pick[:n_dev]
        test += pick[n_dev:]
        detail[f"q{qt}_{ds}"] = {"pool": len(pool), "dev": n_dev, "test": per - n_dev}
    _write_json(QUESTIONS_PATH, {
        "seed": a.seed, "created": datetime.now().isoformat(timespec="seconds"),
        "note": "키만 저장 (QA 원문은 qa-dir에서 읽음). 튜닝은 dev, 최종 보고는 test",
        "strata": detail, "dev": dev, "test": test,
    })
    _log(f"dev {len(dev)} / test {len(test)} → {QUESTIONS_PATH}")
    for k, v in detail.items():
        _log(f"  {k}: {v}")


# ---------------------------------------------------------------------------
# Gemini (generate.py 의 호출 방식·키 설정 재사용)
# ---------------------------------------------------------------------------
def _load_env():
    """로컬 .env 는 선택이다 (Colab 에서는 환경변수 GEMINI_API_KEY 만으로 동작). python-dotenv 가 없어도 된다."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def setup_gemini(model=None, search_fn=None):
    import generate

    _load_env()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY 가 없음 (환경변수 또는 AH-PoC/.env)")
    generate.setup(api_key=key, search_fn=search_fn,
                   model=model or os.environ.get("GEMINI_MODEL") or None)
    return generate


def _parse_json(raw):
    return json.loads(raw[raw.find("{"): raw.rfind("}") + 1])


SYS_STAB = """의학 정보 챗봇의 검색 안정성 시험용 질의를 만듭니다.
일반인이 챗봇에 실제로 입력할 법한 구어체 한국어 건강 질문(주로 증상 호소, 일부는 질병·약·검사 질문)을 만들고,
각 질문마다 뜻이 완전히 같은 변형 3개를 만듭니다.
- 변형 1: 어순만 바꿈 (예: "열이 나고 기침이 난다" → "기침이 나고 열이 난다")
- 변형 2: 조사·어미·높임만 바꿈 (예: "열이 나고 기침이 난다" → "열 나고 기침 나요")
- 변형 3: 같은 뜻의 다른 구어 표현 (예: "열이 나고 기침이 난다" → "몸에 열이 있고 기침을 해요")
규칙: 정보를 더하거나 빼지 않습니다. 병명을 추측해 넣지 않습니다. 의학 전문용어로 바꾸지 않습니다.
여러 진료과(내과, 소아과, 산부인과, 응급, 피부, 이비인후, 정신건강, 비뇨 등)를 고르게 다룹니다.
JSON으로만 답합니다: {"groups": [{"base": "...", "variants": ["...", "...", "..."]}]}"""


MANUAL_STAB = [
    ("열이 나고 기침이 난다", ["기침이 나오고 열이 난다", "열 나고 기침 나요", "몸에 열이 있고 기침을 해요"]),
    ("머리가 아프고 어지러워요", ["어지럽고 머리가 아파요", "머리 아프고 어지러워", "머리가 지끈거리고 핑 돌아요"]),
    ("배가 아프고 설사를 해요", ["설사를 하고 배가 아파요", "배 아프고 설사해요", "배가 아프면서 묽은 변을 봐요"]),
]


def cmd_stability_gen(a):
    if STABILITY_PATH.exists() and not a.force:
        _log(f"이미 있음: {STABILITY_PATH} (다시 만들려면 --force)")
        return
    gen = setup_gemini(a.model)
    # 사용자가 실제로 겪은 사례 + 진단에 쓴 쌍은 손으로 고정
    groups = [{"gid": i, "base": b, "variants": v, "manual": True} for i, (b, v) in enumerate(MANUAL_STAB)]
    seen = {g["base"] for g in groups}
    per_call = 20
    for _ in range(8):
        if len(groups) >= a.n:
            break
        need = min(per_call, a.n - len(groups))
        avoid = "\n".join(f"- {g['base']}" for g in groups)
        prompt = f"질문 {need}개를 만드세요." + (f"\n이미 만든 질문과 겹치지 않게:\n{avoid}" if avoid else "")
        d = _parse_json(gen._call(prompt, SYS_STAB, retries=4, json_mode=True))
        for g in d.get("groups", []):
            base = str(g.get("base", "")).strip()
            vs = [str(v).strip() for v in g.get("variants", []) if str(v).strip()]
            if base and len(vs) == 3 and base not in seen:
                seen.add(base)
                groups.append({"gid": len(groups), "base": base, "variants": vs})
        _log(f"  응답 {len(d.get('groups', []))}개 → 누적 {len(groups)}개")
        time.sleep(a.sleep)
    _write_json(STABILITY_PATH, {
        "created": datetime.now().isoformat(timespec="seconds"), "model": gen.MODEL,
        "note": "Gemini 생성 후 고정. 사람이 검토해 뜻이 바뀐 변형은 고치거나 지울 것",
        "groups": groups[: a.n],
    })
    _log(f"{len(groups[:a.n])}그룹 → {STABILITY_PATH}")


# ---------------------------------------------------------------------------
# run: 구성별 상위 K_EVAL개 결과 + 지연 저장
# ---------------------------------------------------------------------------
# 구성 = (search.search() 에 넘길 인자, 필요한 BM25 토크나이저). 새 구성은 여기에 추가한다.
# 토크나이저가 다른 구성은 한 번의 run에 섞을 수 없다 (search는 BM25 인덱스를 하나만 올림).
CONFIGS = {
    "dense": ({"mode": "dense"}, None),
    "bm25": ({"mode": "bm25"}, "bm25s"),            # 예전 어절 단위
    "hybrid": ({"mode": "hybrid"}, "bm25s"),
    "bm25_morph": ({"mode": "bm25"}, "morph"),      # kiwi 형태소 (tokenizer.py)
    "hybrid_morph": ({"mode": "hybrid"}, "morph"),
    # 특수 구성: 현재 서비스 경로 그대로 (generate._retrieve: 원 질문 검색 → max cos ≥ MIN_SCORE면
    # Gemini 확장 검색어(ko/en)로도 검색해 코사인순 병합). Gemini 호출이 들어가 품질셋은 dev만 실행.
    "gen_retrieve": ({"mode": "hybrid"}, "bm25s"),
    "gen_retrieve_morph": ({"mode": "hybrid"}, "morph"),
    "gen_retrieve_dense": ({"mode": "dense"}, None),   # dense + Gemini 확장 (BM25 없음)
    # 확장 검색어 결과를 합치는 방식 비교 (--replay-queries 필수, Gemini 호출 없음)
    #   gen_retrieve_*  : 현재 방식. 검색어마다 top-5 → 같은 청크는 최고 코사인 → 코사인순
    #   gen_rrf_morph   : 검색어마다 top-10 → RRF로 합침 (검색어 간 코사인 척도 차이를 안 씀)
    #   gen_rerank_morph: 검색어마다 top-10 합집합 → 원 질문 기준 bge-reranker-v2-m3 점수순
    "gen_rrf_morph": ({"mode": "hybrid"}, "morph"),
    "gen_rerank_morph": ({"mode": "hybrid"}, "morph"),
}
MERGE = {"gen_rrf_morph": "rrf", "gen_rerank_morph": "rerank"}
MERGE_DEPTH = 10

# 순서 비교용 평가 구성 (서비스 코드는 그대로): 확장 → 검색 → 보류 판정.
#   서비스(generate._retrieve/answer): 원 질문 max cos로 보류를 먼저 정하고, 통과한 질의만 Gemini 확장.
#   이 구성: 모든 질의를 먼저 확장하고(확장 검색어는 expand-gen 캐시), 원 질문+확장 검색어로 검색한 청크를
#   코사인순으로 합친 뒤, 합친 상위 5개의 최고 코사인으로 보류를 판정한다.
EXPAND_FIRST = "gen_expandfirst_morph"
CONFIGS[EXPAND_FIRST] = ({"mode": "hybrid"}, "morph")


def _expansions_path(model):
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return OUT_DIR / f"expansions_{safe}.json"


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"[eval] ⚠ {msg}", flush=True)


_WARNED = set()


def _warn_v1_cache(model):
    """v1 프롬프트로 만든 확장 캐시(expansions_<모델>.json)는 읽지 않는다. 있으면 경고만 한다 (재생성은 expand-gen)."""
    if _expansions_path(model).exists():
        _warn_once(("v1", model), f"v1 프롬프트로 만든 확장 캐시 {_expansions_path(model).name} 는 v2 평가에 쓰지 않습니다 (무시). "
                                  f"지금 서비스 프롬프트로 다시 만들려면 `expand-gen` 을 실행하세요.")


def load_expansions(model):
    """→ {sha1(질문): [원 질문, ko, en] | [] (NONE) | [원 질문] (확장 응답 이상)}  generate.expand_query 반환값과 같은 형식.
    지금 서비스 프롬프트(generate.SYS_QUERY) 해시로 만든 캐시(expand-gen)만 읽는다.
    v1 캐시 파일과 gen_retrieve_* run 에 저장된 예전 확장 검색어는 읽지 않는다 (v1 프롬프트 산출물)."""
    _warn_v1_cache(model)
    return {h: list(e["queries"]) for h, e in load_expansions_none(model, "svc").items()}


def _expand_first_retrieve(search, queries, kwargs, k=K_MAIN):
    """queries = [원 질문, 확장...] → (청크 k개, 합친 상위 k개의 최고 코사인)
    합치는 방식은 generate._retrieve와 같음 (같은 청크는 최고 코사인, 코사인순)."""
    merged = {}
    for qq in queries:
        for c in search.search(qq, k=k, **kwargs):
            key = c["id"]
            if key not in merged or c["score"] > merged[key]["score"]:
                merged[key] = dict(c, query=qq)
    best = sorted(merged.values(), key=lambda c: (-c["score"], c["id"]))[:k]
    return best, max((c["score"] for c in best), default=0.0)


# ---------------------------------------------------------------------------
# 확장 프롬프트 수정안 (평가 전용: generate.py 의 SYS_QUERY 는 바꾸지 않음)
#   현재 프롬프트는 '의학 질문이 아니면 어떻게 하라'는 지시가 없어서 Gemini 가 ① 의학 쪽 각도를 억지로 붙이거나
#   ("날씨" → "날씨 건강 영향") ② 거부 문구를 검색어 자리에 적는다 ("질문 내용이 의학적이지 않아 …", "Not a health related
#   question") → 그 문구가 검색어로 쓰여 무관 질문 점수가 올라감 (무관 질문 통과 6/40 → 14/40).
#   수정안: 의학·건강 질문이 아니면 정확히 NONE 만 답하게 하고, 그래도 거부 문구가 오면 코드에서 걸러 검색어로 쓰지 않는다.
#   NONE(또는 거부 문구) → 검색 없이 바로 보류 (구성 gen_expandfirst_none_morph).
# ---------------------------------------------------------------------------
EXPAND_FIRST_NONE = "gen_expandfirst_none_morph"
CONFIGS[EXPAND_FIRST_NONE] = ({"mode": "hybrid"}, "morph")
EXPAND_V2_VER = "x2"
SYS_QUERY_V2 = """사용자의 질문이 의학·건강 질문일 때만 의학 문서 검색용 검색어로 바꿉니다.
의학·건강 질문: 증상, 질병, 검사, 치료, 약, 부작용, 예방, 영양·건강관리, 임신·출산, 사람의 몸과 마음의 건강.

[의학·건강 질문이 아닌 경우]
일상 대화·인사, 날씨, 요리, 여행, 투자·금융, 프로그래밍, 쇼핑, 병원 예약·진료비·보험·의료 정책 같은 행정·제도 질문,
반려동물·동물의 건강, 의학 문서로 답할 수 없는 질문은 다른 말 없이 정확히 NONE 이라고만 답합니다.
설명, 사과, 거부 문구("의학적이지 않아…", "Not a health question")를 쓰지 않습니다. 검색어 자리에도 쓰지 않습니다.

[의학·건강 질문인 경우]
JSON으로만 답합니다: {"ko": "...", "en": "..."}
- ko: 핵심 의학 용어 위주의 한국어 검색어 (구어체는 의학 용어로. 예: "열이나" → "발열")
- en: 같은 내용의 영어 검색어
- 질문에 없는 병명을 추측해서 넣지 않습니다."""


# ---------------------------------------------------------------------------
# main 병합 후(2026-11-30): 서비스 generate.py 가 '확장 → 검색 → 보류' 순서·NONE 규칙·MIN_SCORE 0.50 으로 바뀌었다.
# 지금까지의 모든 평가 결과(gen_retrieve_*, v1 확장 캐시)는 예전 서비스 로직 기준이므로, 그 로직을 여기에 고정해 두고
# generate.py 가 바뀌어도 같은 방식으로 다시 돌릴 수 있게 한다. 임계값도 서비스 값이 아니라 평가에서 명시한 값을 쓴다.
# ---------------------------------------------------------------------------
LEGACY_MIN_SCORE = 0.60   # 2026-11-30 이전 run 이 쓴 값 (기록·재현용). 기본값은 서비스 generate.MIN_SCORE — 옛 값은 --min-score 0.60 으로 명시
SYS_QUERY_LEGACY = """사용자의 건강 질문을 의학 문서 검색용 검색어로 바꿉니다.
- ko: 핵심 의학 용어 위주의 한국어 검색어 (구어체는 의학 용어로. 예: "열이나" → "발열")
- en: 같은 내용의 영어 검색어
- 질문에 없는 병명을 추측해서 넣지 않습니다.
JSON으로만 답합니다: {"ko": "...", "en": "..."}"""   # 2026-11-30 이전 서비스 확장 프롬프트(JSON 출력). v1 확장 캐시·gen_retrieve_* 의 기준
NONE_SOURCE = "svc"   # NONE 규칙 평가가 쓰는 프롬프트: "svc" = 서비스 generate.SYS_QUERY + generate.parse_expansion 그대로, "v2" = 평가 전용 SYS_QUERY_V2


def resolve_min_score(a):
    """보류 임계값: --min-score 를 주면 그 값, 아니면 서비스 generate.MIN_SCORE (평가가 서비스와 같은 값을 쓰게)."""
    v = getattr(a, "min_score", None)
    if v is None:
        import generate

        v = generate.MIN_SCORE
    return v


def _legacy_expand(gen, question):
    """예전 generate.expand_query: → [원 질문, ko, en], 실패하면 [원 질문]"""
    queries = [question]
    try:
        raw = gen._call(question, SYS_QUERY_LEGACY, retries=1, json_mode=True)
        d = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        for key in ("ko", "en"):
            q = str(d.get(key) or "").strip()
            if q and q not in queries:
                queries.append(q)
    except Exception as e:
        _log(f"검색어 확장 실패 → 원 질문만 사용 ({str(e)[:60]})")
    return queries


def _retrieve_legacy(search_fn, question, k, min_score, expand_fn):
    """예전 generate._retrieve(원 질문 검색 → 최고 코사인 ≥ min_score 일 때만 확장 → 코사인순 병합)를 그대로 옮긴 것.
    → (청크 k개, 원 질문 기준 최고 점수, 사용한 검색어들)"""
    first = search_fn(question, k=k)
    top = max((c["score"] for c in first), default=0.0)
    if top < min_score:
        return first, top, [question]
    queries = expand_fn(question)
    if not queries:   # NONE(저장된 [])을 원 질문 검색으로 바꾸지 않는다: 서비스 v2(generate._retrieve)와 같게 검색 없이 보류
        return [], 0.0, []
    merged = {}
    for q, chunks in [(question, first)] + [(q, search_fn(q, k=k)) for q in queries[1:]]:
        for c in chunks:
            key = c.get("id", c["c_id"])
            if key not in merged or c["score"] > merged[key]["score"]:
                merged[key] = dict(c, query=q)
    best = sorted(merged.values(), key=lambda c: -c["score"])[:k]
    return best, top, queries


def _none_prompt_text(src=None):
    src = src or NONE_SOURCE
    if src == "svc":
        import generate
        return generate.SYS_QUERY
    return SYS_QUERY_V2


def prompt_ver(text):
    """확장 프롬프트 버전 = 프롬프트 전문의 sha1 앞 12자. 프롬프트가 바뀌면 캐시 파일 이름이 바뀌어 이전 캐시를 자동으로 쓰지 않는다."""
    return sha1(text)[:12]


def _expansions_none_path(model, src=None):
    src = src or NONE_SOURCE
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return OUT_DIR / f"expansions_{src}-{prompt_ver(_none_prompt_text(src))}_{safe}.json"


def _stale_expansion_files(model, src=None):
    """현재 프롬프트 해시가 아닌 같은 종류의 확장 캐시 파일들 (해시 없는 옛 이름 포함)"""
    src = src or NONE_SOURCE
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    cur = _expansions_none_path(model, src).name
    names = {x.name for x in OUT_DIR.glob(f"expansions_{src}-*_{safe}.json")}
    old = OUT_DIR / f"expansions_{src}_{safe}.json"
    if old.exists():
        names.add(old.name)
    if src == "v2":
        legacy = OUT_DIR / f"expansions_x2_{safe}.json"
        if legacy.exists():
            names.add(legacy.name)
    return sorted(names - {cur})


def load_expansions_none(model, src=None):
    """확장 캐시 {sha1(질문): {"status", "queries", "raw", "prompt"}}  (현재 프롬프트 해시 것만).
    status: ok | partial | none(queries = []) | refused_text(queries = []) | bad(응답 이상, queries = [원 질문]).
    이전 프롬프트로 만든 캐시 파일이나 항목은 경고만 하고 읽지 않는다 → expand-gen 이 다시 만든다."""
    src = src or NONE_SOURCE
    stale = _stale_expansion_files(model, src)
    if stale:
        _warn_once(("stale", model, src), f"이전 프롬프트로 만든 확장 캐시 {len(stale)}개 무시: {', '.join(stale)} "
                                          f"(현재 프롬프트 해시 {prompt_ver(_none_prompt_text(src))}). `expand-gen` 이 다시 만듭니다.")
    ver = prompt_ver(_none_prompt_text(src))
    data = _read_json(_expansions_none_path(model, src), {})
    keep = {h: e for h, e in data.items() if e.get("prompt") in (None, ver)}
    return keep


def _parse_none_source(src, question, raw):
    """응답 → (status, queries, extra). svc: 서비스의 generate.parse_expansion 결과를 그대로 (NONE → none, 형식 오류·거부 문구뿐 → bad
    = 서비스처럼 원 질문만 검색), v2: parse_expansion_v2"""
    if src == "svc":
        import generate
        parsed = generate.parse_expansion(raw, question)
        if parsed == []:
            return "none", [], {}   # NONE = 검색하지 않고 보류. 원 질문 검색([question])과 구분하려고 빈 목록으로 저장
        if parsed is None:
            return "bad", [question], {"refused": bool(generate._REFUSAL.search(raw or ""))}
        return "ok", list(parsed), {}
    status, queries = parse_expansion_v2(question, raw)
    return status, queries, {}


def parse_expansion_v2(question, raw):
    """Gemini 응답 → (status, queries). queries[0] 은 항상 원 질문. 거부 문구·NONE 은 검색어로 넣지 않는다."""
    r = (raw or "").strip()
    if r.strip("\"'`. \n").upper() == "NONE":
        return "none", []
    if not r:
        return "bad", [question]
    try:
        d = json.loads(r[r.find("{"): r.rfind("}") + 1])
    except Exception:
        return ("refused_text", []) if _REFUSAL.search(r) else ("bad", [question])
    out, dropped = [question], 0
    for key in ("ko", "en"):
        v = str(d.get(key) or "").strip() if isinstance(d, dict) else ""
        if not v:
            continue
        if v.strip(". ").upper() == "NONE" or _REFUSAL.search(v):
            dropped += 1
            continue
        if v not in out:
            out.append(v)
    if len(out) == 1:
        return ("refused_text", []) if dropped else ("bad", [question])
    return ("partial" if dropped else "ok"), out


def expansion_abstains(entry):
    """v2 확장 결과가 '의학 질문 아님' 신호인가 → 검색 없이 바로 보류"""
    return entry["status"] in ("none", "refused_text")


def _expand_first_none(search, entry, kwargs, k=K_MAIN):
    """확장 먼저(NONE이면 바로 보류) → (청크, 최고 코사인, 바로 보류 여부)"""
    if expansion_abstains(entry):
        return [], 0.0, True
    chunks, top = _expand_first_retrieve(search, list(entry["queries"]), kwargs, k)
    return chunks, top, False


def _merge_retrieve(search, q, queries, kwargs, strategy, ce=None, k=K_MAIN):
    lists = [search.search(qq, k=MERGE_DEPTH, **kwargs) for qq in queries]
    by_id = {}
    for lst in lists:
        for c in lst:
            by_id.setdefault(c["id"], c)
    if strategy == "rrf":
        fused = {}
        for lst in lists:
            for r, c in enumerate(lst):
                fused[c["id"]] = fused.get(c["id"], 0.0) + 1.0 / (search.RRF_K + r + 1)
        order = sorted(fused, key=lambda i: (-fused[i], i))
    else:
        ids = list(by_id)
        sc = ce.predict([(q, by_id[i]["text"]) for i in ids], batch_size=16, show_progress_bar=False)
        order = [i for _, i in sorted(zip((-float(s) for s in sc), ids))]
    return [by_id[i] for i in order[:k]]


def _is_gen(cfg):
    """서비스 경로(Gemini 확장) 구성: 품질셋은 dev만, 상위 5개만 저장"""
    return cfg.startswith("gen_")


def _run_path(set_name, cfg):
    return OUT_DIR / "runs" / set_name / f"{cfg}.json"


def cmd_run(a):
    import functools

    import search

    configs = a.configs.split(",")
    for c in configs:
        if c not in CONFIGS:
            raise ValueError(f"알 수 없는 구성: {c} (가능: {list(CONFIGS)})")
    sets = a.set.split(",")
    jobs = []  # (set, cfg)
    for s in sets:
        for c in configs:
            if a.force or not _run_path(s, c).exists():
                jobs.append((s, c))
    if not jobs:
        _log("모든 구성의 결과가 이미 있음 (--force로 다시 실행)")
        return
    todo = sorted({c for _, c in jobs})
    toks = {CONFIGS[c][1] for c in todo if CONFIGS[c][0]["mode"] in ("bm25", "hybrid")}
    if len(toks) > 1:
        raise ValueError(f"토크나이저가 다른 구성이 섞임 {toks} → run을 나눠 실행")
    tok = toks.pop() if toks else None
    exp_all = None
    if EXPAND_FIRST in todo:  # 무거운 로드 전에 확장 검색어가 다 있는지 확인
        exp_all = load_expansions(_default_model())
        miss = set()
        for s in sets:
            its = load_set(s, a.qa_dir)
            if s == "quality":
                dev = set(_read_json(QUESTIONS_PATH)["dev"])
                its = [it for it in its if it[0] in dev]
            miss |= {q for _, q, _ in its if sha1(q) not in exp_all}
        if miss:
            raise ValueError(f"{EXPAND_FIRST}: 확장 검색어가 없는 질의 {len(miss)}개 → "
                             f"먼저 `expand-gen` 실행 (Gemini 한도가 풀린 뒤)")
    exp_v2 = None
    if EXPAND_FIRST_NONE in todo:  # 수정 프롬프트(v2) 확장 검색어가 다 있어야 함 (expand-gen --prompt v2)
        exp_v2 = load_expansions_none(_default_model())
        miss = set()
        for s_ in sets:
            its = load_set(s_, a.qa_dir)
            if s_ == "quality":
                dev = set(_read_json(QUESTIONS_PATH)["dev"])
                its = [it for it in its if it[0] in dev]
            miss |= {q for _, q, _ in its if sha1(q) not in exp_v2}
        if miss:
            raise ValueError(f"{EXPAND_FIRST_NONE}: NONE 규칙용({NONE_SOURCE}) 확장 검색어가 없는 질의 {len(miss)}개 → "
                             f"먼저 `expand-gen --prompt {NONE_SOURCE}` 실행 (Gemini 호출)")
    t0 = time.time()
    search.load(a.data_dir, bm25_cache=a.bm25_cache, use_bm25=tok is not None,
                bm25_tokenizer=tok or None)
    load_sec = time.time() - t0
    rss_after_load = peak_rss_mb()

    import generate

    gen = None
    if any(_is_gen(c) for c in todo):
        gen = setup_gemini(a.model, search_fn=search.search)
    # --replay-queries CFG: Gemini 확장 검색어를 다시 만들지 않고 CFG run에 저장된 것을 그대로 쓴다
    # (구성 간 차이에서 확장 표현의 무작위성을 빼고, Gemini 호출도 하지 않음)
    replay = {}
    if a.replay_queries == "expansions":   # 확장 검색어 캐시(expand-gen) 기준으로 재생: 질의 텍스트로 찾으므로 평가셋이 바뀌어도 안전
        exp_r = load_expansions(gen.MODEL if gen else _default_model())
        for s in sets:
            its = load_set(s, a.qa_dir)
            if s == "quality":
                dev = set(_read_json(QUESTIONS_PATH)["dev"])
                its = [it for it in its if it[0] in dev]
            absent = [q for _, q, _ in its if sha1(q) not in exp_r]
            if absent:
                raise ValueError(f"[{s}] 확장 검색어 캐시에 없는 질의 {len(absent)}개 → `expand-gen` 먼저")
            replay[s] = {k: exp_r[sha1(q)] for k, q, _ in its}
    elif a.replay_queries:
        for s in sets:
            replay[s] = _read_json(_run_path(s, a.replay_queries))["queries_used"]
    orig_expand = gen.expand_query if gen else None
    ce = None
    if any(c in MERGE for c in todo):
        if not replay:
            raise ValueError("gen_rrf_morph / gen_rerank_morph 는 --replay-queries 가 필요함")
        if any(MERGE.get(c) == "rerank" for c in todo):
            from sentence_transformers import CrossEncoder
            ce = CrossEncoder(RERANKER, max_length=512, device="cpu")

    min_score = resolve_min_score(a)   # 기본 = 서비스 generate.MIN_SCORE, --min-score 로 덮어쓸 수 있다
    _log(f"보류 임계값 {min_score} (서비스 generate.MIN_SCORE = {generate.MIN_SCORE})"
         + ("" if min_score == generate.MIN_SCORE else " ⚠ 서비스와 다른 값으로 실행: 서비스 판정과 직접 비교하지 말 것"))
    set_items = {s: load_set(s, a.qa_dir) for s in sets}
    dev_keys = set(_read_json(QUESTIONS_PATH)["dev"]) if "quality" in sets else set()
    for set_name, cfg in jobs:
        kwargs = CONFIGS[cfg][0]
        items = set_items[set_name]
        if _is_gen(cfg) and set_name == "quality":
            items = [it for it in items if it[0] in dev_keys]
        _log(f"[{set_name}] {cfg}: {len(items)}개 질의")
        search.search(items[0][1], k=K_EVAL, **kwargs)  # 워밍업
        results, lat, gate, texts, queries_used = {}, {}, {}, {}, {}
        for n, (qkey, q, _) in enumerate(items, 1):
            t = time.perf_counter()
            none_flag = False
            if cfg in MERGE:
                first = search.search(q, k=K_MAIN, **kwargs)
                top = max((c["score"] for c in first), default=0.0)
                saved = replay[set_name].get(qkey)
                if saved is not None and len(saved) == 0:   # NONE: 검색 없이 보류 (원 질문 검색으로 바꾸지 않는다)
                    qs, chunks, top, none_flag = [], [], 0.0, True
                else:
                    qs = list(saved) if (saved and top >= min_score) else [q]
                    chunks = _merge_retrieve(search, q, qs, kwargs, MERGE[cfg], ce)
                queries_used[qkey] = qs
            elif cfg == EXPAND_FIRST:
                qs = list(exp_all[sha1(q)])   # [] = NONE → 검색 없이 보류 ([원 질문] = 확장 응답 이상 → 원 질문만 검색)
                none_flag = not qs
                chunks, top = _expand_first_retrieve(search, qs, kwargs)
                queries_used[qkey] = qs
            elif cfg == EXPAND_FIRST_NONE:
                ent = exp_v2[sha1(q)]
                chunks, top, none_flag = _expand_first_none(search, ent, kwargs)
                qs = ["NONE"] if none_flag else list(ent["queries"])
                queries_used[qkey] = qs
            elif _is_gen(cfg):   # 예전 순서(원 질문 점수로 먼저 보류 → 통과한 질의만 확장): 서비스 코드가 바뀌어도 그대로 재현
                if replay:
                    saved = replay[set_name].get(qkey)
                    expand_fn = lambda qq, s=saved: list(s) if s is not None else [qq]   # 저장된 [] (NONE)을 원 질문으로 바꾸지 않는다
                else:
                    expand_fn = lambda qq: _legacy_expand(gen, qq)
                chunks, top, qs = _retrieve_legacy(functools.partial(search.search, **kwargs), q, K_MAIN, min_score, expand_fn)
                queries_used[qkey] = qs
            else:
                chunks = search.search(q, k=K_EVAL, **kwargs)
                top = max((c["score"] for c in chunks[:K_MAIN]), default=0.0)
            lat[qkey] = time.perf_counter() - t
            if _is_gen(cfg) and cfg not in (EXPAND_FIRST, EXPAND_FIRST_NONE) and len(qs) > 1 and not replay:
                time.sleep(a.sleep)  # Gemini 호출 간격 (지연 측정에는 넣지 않음)
            gate[qkey] = {"top": round(float(top), 4), "insufficient": bool(top < min_score)}
            if cfg == EXPAND_FIRST_NONE or none_flag:
                gate[qkey]["none"] = bool(none_flag)   # 확장 단계에서 '의학 질문 아님'으로 바로 보류한 질의
            results[qkey] = []
            for c in chunks:
                h = sha1(c["text"])
                results[qkey].append({"id": int(c["id"]), "c_id": c["c_id"], "h": h,
                                      "score": c["score"], "rrf": c.get("rrf")})
                if set_name == "quality":
                    texts[h] = c["text"]
            if n % 50 == 0:
                _log(f"  {n}/{len(items)}")
        lv = np.array(list(lat.values()))
        _write_json(_run_path(set_name, cfg), {
            "config": cfg, "kwargs": kwargs, "bm25_tokenizer": CONFIGS[cfg][1], "set": set_name,
            "k_saved": K_MAIN if _is_gen(cfg) else K_EVAL,
            "tokenizer_version": search._tok.version if search._tok else None,
            "created": datetime.now().isoformat(timespec="seconds"),
            "data_dir": str(a.data_dir), "env": env_info(),
            "load_sec": round(load_sec, 1), "rss_after_load_mb": rss_after_load,
            "peak_rss_mb": peak_rss_mb(), "min_score": min_score, "service_min_score": generate.MIN_SCORE,
            "latency": {"p50": round(float(np.percentile(lv, 50)), 4),
                        "p95": round(float(np.percentile(lv, 95)), 4),
                        "mean": round(float(lv.mean()), 4)},
            "results": results, "lat": {k: round(v, 4) for k, v in lat.items()},
            "gate": gate, "queries_used": queries_used, "texts": texts,
            "replayed_queries_from": a.replay_queries if _is_gen(cfg) else None,
            "set_hash": _set_hash(set_name),   # 안정성셋·무관 질문 세트가 바뀌면 낡은 결과를 알아보기 위한 표시
        })
        _log(f"  저장: {_run_path(set_name, cfg)}  (p50 {np.percentile(lv, 50):.3f}s, p95 {np.percentile(lv, 95):.3f}s)")


def load_runs(set_name, configs=None):
    d = OUT_DIR / "runs" / set_name
    runs = {}
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        r = _read_json(p)
        if configs is None or r["config"] in configs:
            runs[r["config"]] = r
    if configs:
        missing = [c for c in configs if c not in runs]
        if missing:
            raise FileNotFoundError(f"run 결과 없음: {missing} → 먼저 `run`")
    return runs


# ---------------------------------------------------------------------------
# judge: 질문 1개당 1회 호출로 풀의 새 청크를 0/1/2 판정
# ---------------------------------------------------------------------------
SYS_JUDGE = """당신은 의학 문헌 검색 결과의 관련성을 판정하는 평가자입니다.
[질문]에 답하는 데 각 [문서]가 얼마나 쓸모 있는지 0, 1, 2로 판정합니다.
- 2: 질문에 답하는 데 필요한 핵심 내용(정답의 근거)을 문서가 직접 담고 있음
- 1: 같은 주제이고 부분적·간접적으로 도움이 되지만, 이 문서만으로는 답의 근거가 되지 못함
- 0: 무관하거나, 주제만 스치듯 언급되어 답에 쓸모가 없음
[참고 정답]은 판정을 돕기 위한 것입니다. 단어가 겹치는지가 아니라, 문서 내용이 그 답을 뒷받침하는지로 판단합니다.
문서의 언어(한국어/영어)는 판정에 영향을 주지 않습니다.
모든 문서 번호에 대해 JSON으로만 답합니다: {"grades": [{"n": 1, "g": 0}, ...]}"""


def _judge_cache_path(model):
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return OUT_DIR / f"judge_{safe}_{JUDGE_PROMPT_VER}.jsonl"


def load_judgments(model):
    """→ {(qh, h): grade}"""
    p = _judge_cache_path(model)
    out = {}
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    out[(d["qh"], d["h"])] = int(d["g"])
    return out


def _judge_one(gen, rec, docs):
    """docs: [(h, text)] → {h: grade} (빠진 번호는 결과에 없음)"""
    body = "\n\n".join(f"[{n}]\n{t[:JUDGE_TEXT_CHARS]}" for n, (_, t) in enumerate(docs, 1))
    prompt = f"[질문]\n{rec['question']}\n\n[참고 정답]\n{rec['answer']}\n\n[문서]\n{body}"
    d = _parse_json(gen._call(prompt, SYS_JUDGE, retries=5, json_mode=True))
    out = {}
    for item in d.get("grades", []):
        try:
            n, g = int(item["n"]), int(item["g"])
        except Exception:
            continue
        if 1 <= n <= len(docs) and g in (0, 1, 2):
            out[docs[n - 1][0]] = g
    return out


def cmd_judge(a):
    model = a.model or _default_model()
    items = load_split(a.split, a.qa_dir)
    runs = load_runs("quality", a.configs.split(",") if a.configs else None)
    texts = {}
    for r in runs.values():
        texts.update(r["texts"])
    cache = load_judgments(model)
    cpath = _judge_cache_path(model)
    cpath.parent.mkdir(parents=True, exist_ok=True)
    pending = 0
    for qkey, _, rec in items:
        qh = sha1(rec["question"])
        pool = {c["h"] for r in runs.values() for c in r["results"].get(qkey, [])[:K_EVAL]}
        pending += any((qh, h) not in cache for h in pool)
    _log(f"판정 필요 질문 {pending}개 (질문당 Gemini 1회, 누락 시 1회 더) → 최소 {pending}회")
    if a.plan or not pending:
        return
    gen = setup_gemini(a.model)
    model = gen.MODEL
    calls = 0
    for n, (qkey, _, rec) in enumerate(items, 1):
        qh = sha1(rec["question"])
        pool = []
        for r in runs.values():
            for c in r["results"].get(qkey, [])[:K_EVAL]:
                if c["h"] not in pool:
                    pool.append(c["h"])
        missing = [h for h in pool if (qh, h) not in cache]
        if not missing:
            continue
        if a.max_calls and calls >= a.max_calls:
            _log(f"예산 {a.max_calls}회 소진 → 남은 질문은 다음에")
            break
        random.Random(f"{SEED}:{qkey}").shuffle(missing)  # 순서 편향·구성 정보 제거
        for attempt in range(2):
            docs = [(h, texts[h]) for h in missing]
            try:
                got = _with_rate_limit_retry(lambda: _judge_one(gen, rec, docs))
            except DailyLimit:
                _log("Gemini 일일 한도 초과 → 중단 (판정 캐시는 유지, 다음에 이어서)")
                _log(f"완료: 호출 {calls}회")
                return
            except NetworkDown as e:
                _log(f"네트워크가 끊겨 중단 ({e}) → 연결 후 같은 명령으로 이어서 실행 (판정 캐시는 유지, 실패한 질문은 저장 안 됨)")
                _log(f"완료: 호출 {calls}회")
                return
            calls += 1
            with open(cpath, "a", encoding="utf-8") as f:
                for h, g in got.items():
                    cache[(qh, h)] = g
                    f.write(json.dumps({"qh": qh, "h": h, "g": g, "qkey": qkey}) + "\n")
            missing = [h for h in missing if h not in got]
            time.sleep(a.sleep)
            if not missing:
                break
        if missing:
            _log(f"  {qkey}: {len(missing)}개 판정 누락 (다음 실행 때 다시 시도)")
        if n % 10 == 0:
            _log(f"  {n}/{len(items)} (호출 {calls}회)")
    _log(f"완료: 호출 {calls}회, 캐시 {len(cache)}건 → {cpath}")


# ---------------------------------------------------------------------------
# 지표
# ---------------------------------------------------------------------------
def _dcg(gains):
    return sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(gains))


def quality_metrics(ranked, pool_grades, rel_min=1):
    """ranked: 상위 결과의 등급 리스트(판정 없으면 0), pool_grades: 풀 전체 등급"""
    ideal = sorted(pool_grades, reverse=True)[:K_MAIN]
    idcg = _dcg(ideal)
    top5 = ranked[:K_MAIN]
    n_rel_pool = sum(g >= rel_min for g in pool_grades)
    rr = next((1.0 / (i + 1) for i, g in enumerate(ranked) if g >= rel_min), 0.0)
    return {
        "ndcg5": _dcg(top5) / idcg if idcg > 0 else 0.0,
        "p5": sum(g >= rel_min for g in top5) / K_MAIN,
        "p5_strict": sum(g >= 2 for g in top5) / K_MAIN,
        "mrr": rr,
        "recall10": (sum(g >= rel_min for g in ranked[:K_EVAL]) / n_rel_pool) if n_rel_pool else None,
    }


def bootstrap_ci(values, n=BOOTSTRAP, seed=SEED):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return (None, None, None)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return (float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def paired_ci(a_vals, b_vals, n=BOOTSTRAP, seed=SEED):
    pairs = [(x, y) for x, y in zip(a_vals, b_vals) if x is not None and y is not None]
    return bootstrap_ci([x - y for x, y in pairs], n, seed)


def _fmt(m, lo, hi, digits=3):
    if m is None:
        return "-"
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def report_quality(a):
    import generate  # noqa: F401  (query_of)

    items = load_split(a.split, a.qa_dir)
    configs = a.configs.split(",") if a.configs else None
    runs = load_runs("quality", configs)
    model = a.model or _default_model()
    cache = load_judgments(model)
    names = list(runs)
    per = {c: {m: [] for m in ("ndcg5", "p5", "p5_strict", "mrr", "recall10")} for c in names}
    qtypes, unjudged, no_rel, qkeys = [], {c: 0 for c in names}, 0, []
    for qkey, _, rec in items:
        qkeys.append(qkey)
        qh = sha1(rec["question"])
        pool = {}
        for r in runs.values():
            for c in r["results"].get(qkey, [])[:K_EVAL]:
                pool[c["h"]] = cache.get((qh, c["h"]))
        pool_grades = [g for g in pool.values() if g is not None]
        no_rel += not any(g >= 1 for g in pool_grades)
        qtypes.append(rec["q_type"])
        for c in names:
            ranked = []
            for x in runs[c]["results"].get(qkey, [])[:K_EVAL]:
                g = cache.get((qh, x["h"]))
                if g is None:
                    unjudged[c] += 1
                    g = 0
                ranked.append(g)
            for m, v in quality_metrics(ranked, pool_grades).items():
                if m == "recall10" and runs[c].get("k_saved", K_EVAL) < K_EVAL:
                    v = None  # 상위 5개만 저장된 구성(서비스 경로)은 Recall@10 계산 불가
                per[c][m].append(v)

    lines = [f"## 품질 ({a.split}, n={len(items)}, 판정 모델 {model}, 프롬프트 {JUDGE_PROMPT_VER})", ""]
    lines.append(f"풀에 관련 청크(≥1)가 하나도 없는 질문: {no_rel}개 (nDCG=0으로 계산, Recall에서는 제외)")
    if any(unjudged.values()):
        lines.append(f"⚠ 판정 안 된 결과(0으로 처리): {unjudged} → `judge` 다시 실행")
    lines += ["", "| 구성 | nDCG@5 | P@5 (≥1) | P@5 (=2) | MRR | Recall@10 (풀 기준) | p50 s | p95 s | 피크 RAM MB |",
              "|---|---|---|---|---|---|---|---|---|"]
    prov = lambda c: " †잠정" if unjudged[c] else ""
    for c in names:
        cells = [_fmt(*bootstrap_ci(per[c][m])) for m in ("ndcg5", "p5", "p5_strict", "mrr", "recall10")]
        lat = runs[c]["latency"]
        lines.append(f"| {c}{prov(c)} | " + " | ".join(cells) +
                     f" | {lat['p50']:.3f} | {lat['p95']:.3f} | {runs[c].get('peak_rss_mb')} |")
    ref = a.ref if a.ref in names else names[0]
    if any(unjudged.values()):
        lines += ["", "† 잠정치: 아직 판정 안 된 청크를 0점(무관)으로 계산했으므로 실제보다 낮게 나온다. "
                  + ", ".join(f"{c} {n}개" for c, n in unjudged.items() if n) + " → `judge` 후 다시 계산하면 확정."]
    lines += ["", f"### 쌍체 차이 (구성 − {ref}), 부트스트랩 95% CI", "",
              "| 구성 | ΔnDCG@5 | ΔP@5 | ΔMRR |", "|---|---|---|---|"]
    for c in names:
        if c == ref:
            continue
        cells = [_fmt(*paired_ci(per[c][m], per[ref][m])) for m in ("ndcg5", "p5", "mrr")]
        lines.append(f"| {c}{prov(c)}{' (기준 구성도 잠정)' if unjudged[ref] else ''} | " + " | ".join(cells) + " |")
    lines += ["", "### q_type별 nDCG@5 (1 객관식 지문 / 2 단답 / 3 서술)", "",
              "| 구성 | " + " | ".join(f"q{t} (n={qtypes.count(t)})" for t in (1, 2, 3)) + " |",
              "|---|---|---|---|"]
    for c in names:
        cells = []
        for t in (1, 2, 3):
            vals = [v for v, qt in zip(per[c]["ndcg5"], qtypes) if qt == t]
            cells.append(_fmt(*bootstrap_ci(vals)))
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    suspect = set(load_gold_suspect())
    sidx = [i for i, k in enumerate(qkeys) if k in suspect]
    if sidx:
        keep = [i for i in range(len(qkeys)) if i not in sidx]
        lines += ["", f"### gold 의심 질문 제외 시 nDCG@5 (제외 {', '.join(qkeys[i] for i in sidx)})", "",
                  "| 구성 | 전체 | 제외 후 |", "|---|---|---|"]
        for c in names:
            v = per[c]["ndcg5"]
            lines.append(f"| {c} | {np.mean(v):.3f} | {np.mean([v[i] for i in keep]):.3f} |")
    env = runs[names[0]]["env"]
    lines += ["", f"측정 환경: {env}  — 지연·RAM은 이 환경 기준 (Colab T4 수치는 별도 측정)", ""]
    lines += agreement_report_lines()
    return "\n".join(lines), {"per_query": per, "configs": names, "unjudged": unjudged}


def _rbo(a, b, p=0.9, depth=K_EVAL):
    """잘린 Rank-Biased Overlap, 동일 목록 = 1이 되도록 정규화"""
    s, seen_a, seen_b, norm = 0.0, set(), set(), 0.0
    for d in range(1, depth + 1):
        if d <= len(a):
            seen_a.add(a[d - 1])
        if d <= len(b):
            seen_b.add(b[d - 1])
        w = p ** (d - 1)
        s += w * len(seen_a & seen_b) / d
        norm += w
    return s / norm


def report_stability(a):
    st = _read_json(STABILITY_PATH)
    configs = a.configs.split(",") if a.configs else None
    runs = load_runs("stability", configs)
    lines = [f"## 안정성 (그룹 {len(st['groups'])}개 × 변형 {1 + len(st['groups'][0]['variants'])}개)", "",
             "| 구성 | Jaccard@5 | RBO@10 | 1위 일치 | top-5 집합 동일 | 보류 판정 뒤집힘 | 보류 비율 |",
             "|---|---|---|---|---|---|---|"]
    out = {}
    for c, r in runs.items():
        jac, rbo, top1, same, flips, insuff = [], [], [], [], [], []
        for g in st["groups"]:
            keys = [f"s{g['gid']}:{vi}" for vi in range(1 + len(g["variants"]))]
            ids = [[x["h"] for x in r["results"][k]] for k in keys]
            gates = [r["gate"][k]["insufficient"] for k in keys]
            insuff += gates
            flips.append(float(len(set(gates)) > 1))
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    A, B = set(ids[i][:K_MAIN]), set(ids[j][:K_MAIN])
                    jac.append(len(A & B) / len(A | B) if A | B else 1.0)
                    rbo.append(_rbo(ids[i], ids[j]))
                    top1.append(float(bool(ids[i]) and bool(ids[j]) and ids[i][0] == ids[j][0]))
                    same.append(float(A == B))
        row = {"jaccard5": bootstrap_ci(jac), "rbo10": bootstrap_ci(rbo), "top1": bootstrap_ci(top1),
               "same5": bootstrap_ci(same), "flip": bootstrap_ci(flips), "insufficient": float(np.mean(insuff))}
        out[c] = row
        lines.append(f"| {c} | " + " | ".join(_fmt(*row[m]) for m in ("jaccard5", "rbo10", "top1", "same5", "flip")) +
                     f" | {row['insufficient']:.2f} |")
    lines += ["", "Jaccard/RBO/1위/집합 동일: 같은 그룹 변형 쌍 평균 (높을수록 안정). "
              "뒤집힘: 그룹 안에서 '보류(max cos < MIN_SCORE)' 판정이 갈린 그룹 비율 (낮을수록 안정)."]
    return "\n".join(lines), out


# ---------------------------------------------------------------------------
# gate-diag: 보류 뒤집힘을 검색과 분리해서 진단
#   그룹마다 기준문(변형 0)의 top-5 청크를 고정하고, 4개 변형 모두에 같은 청크를 준다.
#   ① 점수 보류  : 고정 청크에 대한 max cos < MIN_SCORE  (검색 차이를 뺀 '질문 임베딩' 효과)
#   ② Gemini 보류: 같은 청크로 RAG 답변 → INSUFFICIENT 문구 포함 여부 (점수 보류는 건너뛰고 항상 호출)
#   ③ 노이즈     : 변형 0을 한 번 더 호출해 같은 입력에서 Gemini 판정이 갈리는 비율
# ---------------------------------------------------------------------------
def _gate_llm_path(model):
    return OUT_DIR / f"gate_llm_{model}.jsonl"


def cmd_gate_diag(a):
    import search

    st = _read_json(STABILITY_PATH)
    actual_cfgs = a.configs.split(",")
    runs = load_runs("stability", sorted(set(actual_cfgs + [a.fixed_from])))
    search.load(a.data_dir, use_bm25=False)
    import generate

    model = a.model or _default_model()
    thr = resolve_min_score(a)
    no_llm = a.no_llm
    cache = _gate_llm_cache(model)   # Gemini 호출은 gate-llm 이 하고 여기서는 공용 캐시만 읽는다 (없으면 '대기')

    groups = []
    for g in st["groups"]:
        nv = 1 + len(g["variants"])
        keys = [f"s{g['gid']}:{vi}" for vi in range(nv)]
        texts = [g["base"]] + g["variants"]
        fixed_ids = [x["id"] for x in runs[a.fixed_from]["results"][keys[0]][:K_MAIN]]
        V = np.stack([search._index.reconstruct(i) for i in fixed_ids])
        fh = _chunk_set_hash([search._texts[i] for i in fixed_ids])
        fixed_top, llm, llm_rep = [], [], None
        for vi, q in enumerate(texts):
            qv = search._encode(q)[0]
            fixed_top.append(round(float((V @ qv).max()), 4))
            if no_llm:
                continue
            llm.append(cache.get((sha1(q), fh, 0)))
            if vi == 0:
                llm_rep = cache.get((sha1(q), fh, 1))
        actual = {c: [runs[c]["gate"][k]["top"] for k in keys] for c in actual_cfgs}
        pending = (not no_llm) and (any(x is None for x in llm) or llm_rep is None)
        groups.append({"gid": g["gid"], "texts": texts, "fixed_top": fixed_top, "actual_top": actual,
                       "llm": llm, "llm_rep": llm_rep, "pending": pending})
    llm_groups = [gr for gr in groups if not gr["pending"]]
    if not no_llm:
        _log(f"Gemini 보류 판정: {len(llm_groups)}/{len(groups)}그룹 완료 (나머지는 gate-llm 으로 채운 뒤 다시)")

    def flips(vals_per_group):
        return bootstrap_ci([float(len(set(v)) > 1) for v in vals_per_group])

    lines = [f"## 보류 판정 진단 (그룹 {len(groups)}개 × 변형 {len(groups[0]['texts'])}개, MIN_SCORE {thr}, "
             f"고정 청크 = {a.fixed_from} 기준문 top-5, 모델 {model})", "",
             "### ① 점수 보류 — 검색 결과를 고정해도 뒤집히는가", "",
             "| 점수 출처 | 뒤집힘 그룹 비율 | 보류 비율 | 그룹 내 top 점수 폭 (중앙값) | 임계값±0.02 안 비율 |",
             "|---|---|---|---|---|"]

    def score_row(name, tops):
        allv = [t for ts in tops for t in ts]
        spread = float(np.median([max(ts) - min(ts) for ts in tops]))
        near = float(np.mean([abs(t - thr) < 0.02 for t in allv]))
        lines.append(f"| {name} | {_fmt(*flips([[t < thr for t in ts] for ts in tops]))} | "
                     f"{np.mean([t < thr for t in allv]):.2f} | {spread:.3f} | {near:.2f} |")

    excl = {str(x) for x in a.exclude.split(",") if x}
    sub = [gr for gr in groups if str(gr["gid"]) not in excl]
    tag = f" ({','.join(sorted(excl, key=int))}번 그룹 제외, n={len(sub)})"
    for c in actual_cfgs:
        score_row(f"실제 검색: {c}", [gr["actual_top"][c] for gr in groups])
        if excl:
            score_row(f"실제 검색: {c}{tag}", [gr["actual_top"][c] for gr in sub])
    score_row("고정 청크", [gr["fixed_top"] for gr in groups])
    if excl:
        score_row(f"고정 청크{tag}", [gr["fixed_top"] for gr in sub])

    lines += ["", "고정 청크에서 임계값을 바꾸면 (뒤집힘 / 보류 비율):", "",
              "| MIN_SCORE | " + " | ".join(f"{t:.2f}" for t in a.sweep) + " |",
              "|---|" + "---|" * len(a.sweep)]
    cells = []
    for t in a.sweep:
        f = np.mean([len({x < t for x in gr["fixed_top"]}) > 1 for gr in groups])
        r = np.mean([x < t for gr in groups for x in gr["fixed_top"]])
        cells.append(f"{f:.2f} / {r:.2f}")
    lines.append("| 고정 청크 | " + " | ".join(cells) + " |")

    if not no_llm and llm_groups:
        noise = [float(gr["llm"][0] != gr["llm_rep"]) for gr in llm_groups]
        both = [[(t < thr) or l for t, l in zip(gr["fixed_top"], gr["llm"])] for gr in llm_groups]
        lines += ["", f"### ② Gemini 보류 — 같은 청크, 다른 표현 ({len(llm_groups)}/{len(groups)}그룹)", "",
                  "| 판정 | 뒤집힘 그룹 비율 | 보류 비율 |", "|---|---|---|",
                  f"| Gemini 보류 (점수 무시, 항상 생성) | {_fmt(*flips([gr['llm'] for gr in llm_groups]))} | "
                  f"{np.mean([l for gr in llm_groups for l in gr['llm']]):.2f} |",
                  f"| 서비스 판정 (점수 보류 OR Gemini 보류) | {_fmt(*flips(both))} | "
                  f"{np.mean([x for b in both for x in b]):.2f} |"]
        sub_l = [gr for gr in llm_groups if str(gr["gid"]) not in excl]
        if excl:
            lines.append(f"| Gemini 보류{tag} | {_fmt(*flips([gr['llm'] for gr in sub_l]))} | "
                         f"{np.mean([l for gr in sub_l for l in gr['llm']]):.2f} |")
        lines += ["", "임계값 표는 진단용: 무관한 질문이 없어 '잘못 답하는 쪽' 비용은 보이지 않는다.",
                  "", f"③ 노이즈: 같은 입력(변형 0, 같은 청크)을 두 번 호출했을 때 Gemini 보류 판정이 다른 그룹 "
                  f"{_fmt(*bootstrap_ci(noise))}"]
    elif not no_llm:
        lines += ["", "### ② Gemini 보류: 아직 판정이 없음 (`gate-llm` 먼저)"]

    lines += ["", "### 뒤집힌 그룹 (고정 청크 기준)", "",
              "| gid | 변형별 고정 청크 max cos | Gemini 보류 | 기준문 |", "|---|---|---|---|"]
    for gr in groups:
        sflip = len({t < thr for t in gr["fixed_top"]}) > 1
        lflip = len(set(gr["llm"])) > 1 if gr["llm"] else False
        if sflip or lflip:
            lines.append(f"| {gr['gid']} | {' / '.join(f'{t:.3f}' for t in gr['fixed_top'])} | "
                         f"{' / '.join('보류' if l else '답' for l in gr['llm']) or '-'} | {gr['texts'][0][:40]} |")
    text = "\n".join(lines)
    print(text)
    (OUT_DIR / "report_gate_diag.md").write_text(text + "\n", encoding="utf-8")
    _write_json(OUT_DIR / "report_gate_diag.json", groups)
    _log(f"저장: {OUT_DIR / 'report_gate_diag.md'}")


# ---------------------------------------------------------------------------
# gate-eval: 보류 기준 후보 비교
#   양성(답해야 함) = dev 질문 중 풀에 관련 청크(≥1)가 있는 것
#   음성(보류해야 함) = eval/offtopic_set.json (nonmed: 비의학, near: 의학처럼 보이지만 근거 없음)
#   (a) 양성/음성을 가르는 정도: AUC (점수형 후보), 선택한 임계값에서 양성 보류율·음성 통과율
#   (b) 안정성셋에서 그룹 내 판정 뒤집힘 비율 (임계값은 안정성셋을 보지 않고 dev+무관 질문으로만 정함)
#   후보
#     maxcos    : 원 질문 dense top-1 코사인 (현재 기준. 0.60과 재선정 임계값 두 줄)
#     rerank    : bge-reranker-v2-m3 점수의 최댓값 (dense top-10 대상)
#     two_stage : maxcos가 lo 미만이면 보류, hi 이상이면 답변, 가운데는 Gemini(RAG 답변 프롬프트 그대로)가
#                 '자료에서 확인할 수 없음'이라고 하면 보류. lo = 양성 점수 5% 분위, hi = 음성 점수 95% 분위
# ---------------------------------------------------------------------------
OFFTOPIC_PATH = EVAL_DIR / "offtopic_set.json"
RERANKER = "BAAI/bge-reranker-v2-m3"


def _auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), list(pos) + list(neg)))


def _auc_ci(pos, neg, n=BOOTSTRAP, seed=SEED):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    vals = [_auc(pos[rng.integers(0, len(pos), len(pos))], neg[rng.integers(0, len(neg), len(neg))])
            for _ in range(n)]
    return _auc(pos, neg), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _best_threshold(pos, neg):
    """균형 정확도(= (양성 통과율 + 음성 보류율)/2)가 최대인 임계값 (점수 ≥ t 이면 답변)"""
    best = (-1, None)
    for t in sorted(set(pos) | set(neg)):
        ba = (np.mean(np.asarray(pos) >= t) + np.mean(np.asarray(neg) < t)) / 2
        if ba > best[0]:
            best = (ba, t)
    return best[1]


GATE_SETS_PATH = OUT_DIR / "gate_sets.json"


def _gate_sets(a):
    """gate-eval / gate-llm / expand-gen 공통 질의 집합.
    양성 = dev 질문 중 풀에 관련 청크(≥1)가 있는 것. 판정이 늘어도 집합이 흔들리지 않게 처음 계산한 키를 고정 저장한다.
    → pos_q, neg_q [(text, kind)], stab [(gid, [base, variants...])], all_q, no_rel"""
    items = load_split("dev", a.qa_dir)
    pinned = _read_json(GATE_SETS_PATH)
    if pinned is None:
        judg = load_judgments(_default_model())
        qruns = load_runs("quality")
        keys = []
        for qkey, q, rec in items:
            qh = sha1(rec["question"])
            hs = {c["h"] for r in qruns.values() for c in r["results"].get(qkey, [])[:K_EVAL]}
            if any((judg.get((qh, h)) or 0) >= 1 for h in hs):
                keys.append(qkey)
        pinned = {"created": datetime.now().isoformat(timespec="seconds"), "pos_keys": keys,
                  "note": "dev 중 관련 청크가 있는 질문 키 (처음 계산한 값 고정)"}
        _write_json(GATE_SETS_PATH, pinned)
    pk = set(pinned["pos_keys"])
    pos_q = [q for k, q, _ in items if k in pk]
    no_rel = len(items) - len(pos_q)
    neg_q = [(x["text"], x["kind"]) for x in _read_json(OFFTOPIC_PATH)["items"]]
    st = _read_json(STABILITY_PATH)
    stab = [(g["gid"], [g["base"]] + g["variants"]) for g in st["groups"]]
    all_q = list(dict.fromkeys(pos_q + [t for t, _ in neg_q] + [t for _, ts in stab for t in ts]))
    return pos_q, neg_q, stab, all_q, no_rel


def _chunk_set_hash(texts):
    return sha1("|".join(sha1(t) for t in texts))


def _gate_llm_cache(model):
    """공용 Gemini 보류 판정 캐시 (gate-diag·gate-eval·gate-llm이 같은 파일): {(질문 해시, 청크 집합 해시, 반복 번호): 보류 여부}
    보류 여부는 저장된 답변 원문을 서비스의 현재 규칙(generate.is_insufficient: 고정 문구가 있고 인용 번호가 없을 때만 보류)으로
    다시 판정한다. 서비스 규칙이 바뀌어도 Gemini 를 다시 부르지 않고 같은 기준으로 맞출 수 있다."""
    import generate

    cache, p = {}, _gate_llm_path(model)
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    ins = d["insufficient"]
                    if d.get("answer") is not None:
                        ins = generate.is_insufficient(d["answer"])
                    cache[(d["qh"], d["fh"], d["rep"])] = ins
    return cache


def cmd_gate_eval(a):
    import search

    model_j = _default_model()
    pos_q, neg_q, stab, all_q, no_rel = _gate_sets(a)

    # ---- 특징 계산 (캐시). 리랭커 점수는 max_length별로 따로 저장 ("rr" = 512, "rr768", "rr1024")
    feat_path = OUT_DIR / "gate_features.json"
    feats = _read_json(feat_path, {})
    rrk = "rr" if a.rr_max_len == 512 else f"rr{a.rr_max_len}"

    def ensure_search():
        if getattr(search, "_index", None) is None:
            search.load(a.data_dir, use_bm25=False)

    todo = [q for q in all_q if sha1(q) not in feats or rrk not in feats[sha1(q)]]
    if todo:
        ensure_search()
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(RERANKER, max_length=a.rr_max_len, device="cpu")
        _log(f"특징 계산 {len(todo)}개 질의 (리랭커 {RERANKER}, max_length {a.rr_max_len})")
        t0 = time.time()
        for n, q in enumerate(todo, 1):
            h = sha1(q)
            if h in feats:  # 검색 결과는 재사용, 리랭커 점수만 이 길이로 계산
                f = feats[h]
                docs = [search._texts[i] for i in f["ids"]]
            else:
                res = search.search(q, k=K_EVAL, mode="dense")
                f = feats[h] = {"cos": [r["score"] for r in res], "ids": [r["id"] for r in res],
                                "src": [r["src"] for r in res]}
                docs = [r["text"] for r in res]
            rr = ce.predict([(q, d) for d in docs], batch_size=10, show_progress_bar=False)
            f[rrk] = [round(float(x), 5) for x in rr]
            if n % 25 == 0:
                _log(f"  {n}/{len(todo)} ({time.time() - t0:.0f}초)")
                _write_json(feat_path, feats)
        _write_json(feat_path, feats)

    # ---- 확장 검색어 포함 max cos (xcos): 원 질문 + Gemini ko/en 검색어 각각의 dense top-5 최고 코사인
    #      확장 검색어는 gen_retrieve_morph run에 저장된 것을 먼저 쓰고(서비스는 0.60 이상일 때만 확장해서 저장분이
    #      그쪽에만 있음), 없는 질의는 Gemini로 만들어 eval/out/expansions_<모델>.json에 캐시한다.
    exp = load_expansions(model_j)   # 서비스 v2 캐시 (expand-gen). 없는 질의는 '대기'로 두고 expand-gen 을 먼저 하라고 알린다
    need_exp = [q for q in all_q if sha1(q) not in exp]
    if need_exp:
        _log(f"확장 검색어(v2) 없는 질의 {len(need_exp)}개 → `expand-gen` 으로 먼저 만드세요 (xcos 는 대기)")
    xtodo = [q for q in all_q if sha1(q) in exp and feats[sha1(q)].get("xq") != exp[sha1(q)]]
    if xtodo:
        ensure_search()
        for q in xtodo:
            f = feats[sha1(q)]
            best = max(f["cos"][:K_MAIN]) if exp[sha1(q)] else 0.0   # NONE([])은 검색하지 않으므로 서비스처럼 점수 0
            for qq in exp[sha1(q)][1:]:
                best = max(best, max(r["score"] for r in search.search(qq, k=K_MAIN, mode="dense")))
            f["xq"], f["xcos"] = exp[sha1(q)], best
        _write_json(feat_path, feats)

    def score(q, kind):
        f = feats[sha1(q)]
        if kind == "maxcos":
            return max(f["cos"][:K_MAIN])
        if kind == "xcos":
            return f.get("xcos")
        return max(f[rrk])

    # ---- 2단계 기준의 가운데 구간: Gemini 판정 (캐시, 일일 한도에 걸리면 멈추고 '대기'로 표시)
    pos_s = [score(q, "maxcos") for q in pos_q]
    neg_s = [score(t, "maxcos") for t, _ in neg_q]
    lo, hi = float(np.percentile(pos_s, 5)), float(np.percentile(neg_s, 95))
    if lo > hi:
        lo, hi = hi, lo
    # 가운데 구간 판정은 공용 캐시(gate-llm이 채움)에서 읽는다: 키 = (질문, 그 질문 dense top-5 청크 집합, 0)
    mid = [q for q in all_q if lo <= score(q, "maxcos") < hi]
    llm_cache = _gate_llm_cache(model_j)
    llm = {}
    if mid and llm_cache:
        texts_all, _ = search._load_chunks(os.path.join(a.data_dir, "chunks.jsonl.gz"))
        for q in mid:
            ids = feats[sha1(q)]["ids"][:K_MAIN]
            k_ = (sha1(q), _chunk_set_hash([texts_all[i] for i in ids]), 0)
            if k_ in llm_cache:
                llm[sha1(q)] = llm_cache[k_]
        del texts_all
    _log(f"2단계 가운데 구간 [{lo:.3f}, {hi:.3f}): {len(mid)}개 질의, Gemini 판정 {len(llm)}개 있음, "
         f"{len(mid) - len(llm)}개 대기 (남은 판정은 `gate-llm`으로)")

    # ---- 후보별 판정 함수: q → True(보류) / False(답변) / None(대기)
    rr_t = _best_threshold([score(q, "rerank") for q in pos_q], [score(t, "rerank") for t, _ in neg_q])
    cos_t = _best_threshold(pos_s, neg_s)

    def two_stage(q):
        s = score(q, "maxcos")
        if s < lo:
            return True
        if s >= hi:
            return False
        return llm.get(sha1(q))

    import generate as _g
    SVC_MS = _g.MIN_SCORE
    cands = [
        ("항상 답변 (참고)", None, lambda q: False),
        (f"maxcos ≥ {SVC_MS:.2f} (서비스 MIN_SCORE)", "maxcos", lambda q: score(q, "maxcos") < SVC_MS),
        (f"maxcos ≥ {cos_t:.3f} (재선정)", "maxcos", lambda q: score(q, "maxcos") < cos_t),
        (f"rerank@{a.rr_max_len} ≥ {rr_t:.3f}", "rerank", lambda q: score(q, "rerank") < rr_t),
        (f"2단계: maxcos <{lo:.3f} 보류 / ≥{hi:.3f} 답변 / 가운데 Gemini", None, two_stage),
    ]
    x_pos = [score(q, "xcos") for q in pos_q]
    x_neg = [score(t, "xcos") for t, _ in neg_q]
    x_ready = None not in x_pos + x_neg
    x_t = _best_threshold(x_pos, x_neg) if x_ready else SVC_MS
    cands.append((f"xcos (확장 검색어 포함) ≥ {x_t:.3f}" + ("" if x_ready else f" (임시 {SVC_MS:.2f})"),
                  "xcos" if x_ready else None,
                  lambda q: None if score(q, "xcos") is None else score(q, "xcos") < x_t))
    _log(f"xcos 준비: {sum(sha1(q) in exp for q in all_q)}/{len(all_q)} 질의 (나머지는 확장 검색어 대기)")
    excl = {str(x) for x in a.exclude.split(",") if x}

    def rate(vals):
        v = [x for x in vals if x is not None]
        return (f"{np.mean(v):.2f}" if v else "-") + (f" (대기 {len(vals) - len(v)})" if len(v) < len(vals) else "")

    def flip(groups):
        dec = [[fn(t) for t in ts] for _, ts in groups]
        done = [d for d in dec if None not in d]
        if not done:
            return "-"
        m, lo_, hi_ = bootstrap_ci([float(len(set(d)) > 1) for d in done])
        return f"{m:.2f} [{lo_:.2f}, {hi_:.2f}]" + (f" (n={len(done)})" if len(done) < len(dec) else "")

    lines = [f"## 보류 기준 비교", "",
             f"양성 = dev 질문 중 풀에 관련 청크가 있는 {len(pos_q)}개 (없는 {no_rel}개 제외) / "
             f"음성 = 무관 질문 {len(neg_q)}개 (비의학 {sum(k == 'nonmed' for _, k in neg_q)}, "
             f"의학 유사 {sum(k == 'near' for _, k in neg_q)}) / 안정성셋 {len(stab)}그룹",
             "임계값은 dev+무관 질문의 균형 정확도 최대로 정함(안정성셋은 보지 않음). "
             "음성이 40개뿐이라 임계값·통과율은 낙관적일 수 있음.", "",
             "| 기준 | AUC (전체 음성) | AUC (의학 유사만) | 양성 보류율 ↓ | 비의학 통과율 ↓ | 의학 유사 통과율 ↓ | "
             "구어체(안정성셋) 보류율 ↓ | 뒤집힘 ↓ | 뒤집힘 (--exclude 그룹 뺌) |",
             "|---|---|---|---|---|---|---|---|---|"]
    near = [t for t, k in neg_q if k == "near"]
    nonmed = [t for t, k in neg_q if k == "nonmed"]
    sub = [g for g in stab if str(g[0]) not in excl]
    for name, sk, fn in cands:
        if sk:
            ps = [score(q, sk) for q in pos_q]
            auc_all = _fmt(*_auc_ci(ps, [score(t, sk) for t, _ in neg_q]))
            auc_near = _fmt(*_auc_ci(ps, [score(t, sk) for t in near]))
        else:
            auc_all = auc_near = "-"
        lines.append(f"| {name} | {auc_all} | {auc_near} | {rate([fn(q) for q in pos_q])} | "
                     f"{rate([None if fn(t) is None else not fn(t) for t in nonmed])} | "
                     f"{rate([None if fn(t) is None else not fn(t) for t in near])} | "
                     f"{rate([fn(t) for _, ts in stab for t in ts])} | {flip(stab)} | {flip(sub)} |")
    lines += ["", f"2단계 가운데 구간에 든 질의: {len(mid)}개 (Gemini 판정 완료 {len(mid) - len([q for q in mid if sha1(q) not in llm])}개). "
              "가운데 구간 판정은 원 질문 dense top-5 청크로 서비스의 RAG 답변 프롬프트를 그대로 호출한 결과.",
              "", "점수 분포 (중앙값 [최소, 최대])", "",
              "| 점수 | 양성 | 비의학 | 의학 유사 | 안정성셋 |", "|---|---|---|---|---|"]
    for sk in ("maxcos", "rerank", "xcos"):
        def d(qs):
            v = [score(q, sk) for q in qs]
            v2 = [x for x in v if x is not None]
            if not v2:
                return "-"
            return f"{np.median(v2):.3f} [{min(v2):.3f}, {max(v2):.3f}]" + \
                   (f" (n={len(v2)}/{len(v)})" if len(v2) < len(v) else "")
        name = f"rerank@{a.rr_max_len}" if sk == "rerank" else sk
        lines.append(f"| {name} | {d(pos_q)} | {d(nonmed)} | {d(near)} | {d([t for _, ts in stab for t in ts])} |")
    text = "\n".join(lines)
    print(text)
    out = OUT_DIR / f"report_gate_eval_rr{a.rr_max_len}.md"
    out.write_text(text + "\n", encoding="utf-8")
    _log(f"저장: {out}")


def _is_daily_limit(e):
    s = str(e).lower()
    return "per day" in s or "perday" in s


class DailyLimit(Exception):
    """Gemini 일일 한도 소진 (내일 이어서)"""


class NetworkDown(Exception):
    """네트워크가 오래 끊김 (재시도를 다 썼음). 캐시는 그대로이니 같은 명령으로 이어서 실행"""


_NET_HINTS = ("connect", "network", "getaddrinfo", "name resolution", "temporary failure", "remoteprotocol",
              "readerror", "writeerror", "timeout", "timed out", "unreachable", "reset by peer", "broken pipe",
              "ssl", "eof occurred", "503", "500", "unavailable", "deadline")


def _is_network_error(e):
    s = (type(e).__name__ + " " + str(e)).lower()
    return any(h in s for h in _NET_HINTS)


def _with_rate_limit_retry(fn, tries=4, wait=65, net_tries=20, net_wait=30):
    """Gemini 호출 재시도.
    - 일일 한도('per day')      → DailyLimit (내일 이어서)
    - 분당 한도(429)            → wait초 기다렸다 같은 호출을 다시 (tries회)
    - 네트워크 오류/5xx/시간 초과 → 30초부터 2배씩(최대 120초) 늘려 가며 net_tries회(약 35분) 재시도,
                                  그래도 안 되면 NetworkDown (실패한 호출은 캐시에 저장하지 않으므로 재실행 시 다시 호출됨)"""
    rl, net = 0, 0
    while True:
        try:
            return fn()
        except Exception as e:
            if _is_daily_limit(e):
                raise DailyLimit(str(e)[:200])
            m = str(e)
            if "429" in m or "RESOURCE_EXHAUSTED" in m:
                rl += 1
                if rl < tries:
                    _log(f"  분당 한도로 추정 → {wait}초 대기 후 재시도 ({rl}/{tries - 1})")
                    time.sleep(wait)
                    continue
                raise
            if _is_network_error(e):
                net += 1
                if net >= net_tries:
                    raise NetworkDown(f"{type(e).__name__}: {m[:120]}")
                w = min(net_wait * 2 ** (net - 1), 120)
                _log(f"  네트워크/서버 오류({type(e).__name__}) → {w}초 후 재시도 ({net}/{net_tries - 1})")
                time.sleep(w)
                continue
            raise


# ---------------------------------------------------------------------------
# expand-gen: 확장 검색어(ko/en)를 모든 평가 질의에 대해 만들어 캐시 (재개 가능)
#   대상 = gate 질의 집합(양성·무관·안정성셋) + dev 100문항.  이미 있는 것(gen_retrieve_morph run 포함)은 건너뜀.
#   용도: ① xcos 기준(원 질문+확장 검색어 max cos) ② 확장→검색→보류 순서 구성(gen_expandfirst_morph)
# ---------------------------------------------------------------------------
def _expand_gen_v2(a):
    """NONE 규칙 평가용 확장 검색어를 별도 캐시에 생성. 재개 가능.
    --prompt svc: 서비스 generate.SYS_QUERY + generate.parse_expansion 그대로 (expansions_svc_<모델>.json)
    --prompt v2 : 평가 전용 SYS_QUERY_V2 (expansions_x2_<모델>.json)"""
    src = getattr(a, "prompt", None) or NONE_SOURCE
    prompt_text = _none_prompt_text(src)
    pos_q, neg_q, stab, all_q, _ = _gate_sets(a)
    dev_all = [q for _, q, _ in load_split("dev", a.qa_dir)]
    hold = [t for _, t, _ in load_holdout()] if HOLDOUT_PATH.exists() else []
    qs = list(dict.fromkeys(all_q + dev_all + hold))
    model = a.model or _default_model()
    exp = load_expansions_none(model, src)
    need = [q for q in qs if sha1(q) not in exp]
    grp = {"dev": set(dev_all), "무관": {t for t, _ in neg_q}, "안정성셋": {t for _, ts in stab for t in ts},
           "확인용(holdout)": set(hold)}
    lock = _read_json(HOLDOUT_PATH, {}).get("prompt_sha1") if hold else None
    cur_h = sha1(prompt_text)
    if lock and lock != cur_h:
        _log(f"⚠ 쓰려는 프롬프트({src})가 확인용 세트 잠금({lock[:12]})과 다름({cur_h[:12]}): 이 세트를 보고 고친 것이 아닌지 확인하세요. "
             f"의도한 변경이면 offtopic_holdout.json 의 prompt_sha1 을 갱신하고 기존 캐시를 지운 뒤 다시 생성")
    _log(f"[{src} 프롬프트] 질의 {len(qs)}개 중 캐시에 있음 {len(qs) - len(need)}개, 필요 {len(need)}개 "
         + "(" + ", ".join(f"{k} {sum(q in v for q in need)}" for k, v in grp.items()) + f") → Gemini 호출 {len(need)}회")
    if a.plan or not need:
        return
    gen = setup_gemini(a.model)
    calls, _why = fetch_expansions(gen, need, src, sleep=a.sleep, budget=a.budget)
    exp = load_expansions_none(gen.MODEL, src)
    from collections import Counter
    c = Counter(v["status"] for v in exp.values())
    _log(f"호출 {calls}회, 남은 질의 {len([q for q in qs if sha1(q) not in exp])}개, 상태 {dict(c)} → {_expansions_none_path(gen.MODEL, src)}")


def fetch_expansions(gen, need, src=None, sleep=4, budget=0, stop_on=()):
    """need 질의의 확장을 Gemini 로 만들어 캐시(프롬프트 해시가 붙은 파일)에 저장한다. 재개 가능: 성공할 때마다 저장하고,
    API 오류는 저장하지 않으므로 다시 실행하면 그 질의만 다시 부른다. NONE → queries [], 응답 이상 → [원 질문].
    stop_on: 이 예외가 나면 바로 중단 (예: 비용 상한). → (호출 수, 중단 이유 또는 None)"""
    src = src or NONE_SOURCE
    prompt_text = _none_prompt_text(src)
    cur_h = sha1(prompt_text)
    path = _expansions_none_path(gen.MODEL, src)
    exp = load_expansions_none(gen.MODEL, src)
    calls = fails = 0
    why = None
    for q in need:
        if sha1(q) in exp:
            continue
        if budget and calls >= budget:
            _log(f"예산 {budget}회 소진 → 남은 {len(need) - calls}개는 다음에")
            why = "budget"
            break
        calls += 1
        try:
            raw = _with_rate_limit_retry(lambda: gen._call(q, prompt_text, retries=2, json_mode=False))
        except stop_on as e:
            _log(f"중단: {str(e)[:80]}")
            why = "stop"
            break
        except DailyLimit:
            _log("Gemini 일일 한도 초과 → 중단 (저장된 만큼은 유지, 다음에 이어서)")
            why = "daily"
            break
        except NetworkDown as e:
            _log(f"네트워크가 끊겨 중단 ({e}) → 연결 후 같은 명령으로 이어서 실행")
            why = "network"
            break
        except Exception as e:
            fails += 1
            _log(f"  실패 {fails}: {type(e).__name__}")   # 메시지에는 입력이 섞일 수 있어 종류만 남긴다
            if fails >= 3:
                _log("연속 3회 실패 → 중단")
                why = "fails"
                break
            continue
        fails = 0
        status, queries, extra = _parse_none_source(src, q, raw)
        exp[sha1(q)] = dict({"status": status, "queries": queries, "raw": raw[:300], "prompt": cur_h[:12]}, **extra)
        _write_json(path, exp)
        time.sleep(sleep)
    return calls, why


def cmd_expand_gen(a):
    """확장 검색어 생성. 지금 서비스 프롬프트(generate.SYS_QUERY, JSON 모드 아님)와 서비스 파서(generate.parse_expansion)로 만든다.
    NONE 은 [] 로, 응답 이상은 [원 질문] 으로 구분해 저장. 캐시 파일 이름에 프롬프트 해시가 들어간다.
    (예전 v1 프롬프트·JSON 모드 확장은 폐기: 그 캐시는 읽지 않는다)"""
    return _expand_gen_v2(a)


# ---------------------------------------------------------------------------
# gate-llm: 'Gemini가 보류하는가' 호출을 한 번에 모아 실행 (gate-diag 와 gate-eval 2단계가 공유)
#   키 = (질문, 청크 집합, 반복 번호). 같은 키는 한 번만 호출하고 공용 캐시(gate_llm_<모델>.jsonl)에 저장.
#   ① 2단계 가운데 구간: 질의마다 '자기 dense top-5 청크'로 호출 (gate-eval이 읽음)
#   ② 안정성셋: 그룹의 기준문 dense top-5 청크를 고정하고 변형 4개 모두 같은 청크로 호출 (gate-diag --fixed-from dense가 읽음)
#   ③ 노이즈: 기준문을 같은 입력으로 한 번 더 (--no-noise 로 제외)
#   기준문 호출은 ①과 ②가 겹치므로 한 번만 센다. 서비스의 RAG 답변 프롬프트(SYS_RAG)를 그대로 사용.
# ---------------------------------------------------------------------------
def cmd_gate_llm(a):
    import generate
    import search

    pos_q, neg_q, stab, all_q, _ = _gate_sets(a)
    feats = _read_json(OUT_DIR / "gate_features.json")
    model = a.model or _default_model()
    texts, meta = search._load_chunks(os.path.join(a.data_dir, "chunks.jsonl.gz"))

    def own_chunks(q):
        # ds·c_id도 넘겨 서비스와 같은 근거 유형 표시(증례 라벨)로 프롬프트를 만든다 (평가 보완 2026-12-12)
        return [{"text": texts[i], "src": meta["src"][i], "ds": meta["ds"][i], "c_id": meta["c_id"][i]}
                for i in feats[sha1(q)]["ids"][:K_MAIN]]

    def mx(q):
        return max(feats[sha1(q)]["cos"][:K_MAIN])

    lo = float(np.percentile([mx(q) for q in pos_q], 5))
    hi = float(np.percentile([mx(t) for t, _ in neg_q], 95))
    if lo > hi:
        lo, hi = hi, lo
    calls = {}

    def add(q, chunks, rep, tag):
        k = (sha1(q), _chunk_set_hash([c["text"] for c in chunks]), rep)
        calls.setdefault(k, {"q": q, "chunks": chunks, "tags": set()})["tags"].add(tag)

    for q in all_q:
        if lo <= mx(q) < hi:
            add(q, own_chunks(q), 0, "2stage")
    for gid, ts in stab:
        base_chunks = own_chunks(ts[0])
        for q in ts:
            add(q, base_chunks, 0, "diag")
        if not a.no_noise:
            add(ts[0], base_chunks, 1, "noise")
    cache = _gate_llm_cache(model)
    n_by = lambda t: sum(t in c["tags"] for c in calls.values())
    both = sum({"2stage", "diag"} <= c["tags"] for c in calls.values())
    need = [k for k in calls if k not in cache]
    sep = n_by("2stage") + n_by("diag") + n_by("noise")
    _log(f"2단계 가운데 구간 [{lo:.3f}, {hi:.3f}) 질의 {n_by('2stage')}개 / 변형 판정 {n_by('diag')}개 / 노이즈 {n_by('noise')}개")
    _log(f"따로 돌리면 {sep}회 → 겹침 {both}회 제거 → 합치면 {len(calls)}회, 캐시에 이미 있음 {len(calls) - len(need)}회, "
         f"남은 호출 {len(need)}회")
    if a.plan or not need:
        return
    order = sorted(need, key=lambda k: (-len(calls[k]["tags"]), "noise" in calls[k]["tags"],
                                        "2stage" not in calls[k]["tags"]))
    gen = setup_gemini(a.model)
    done = fails = 0
    with open(_gate_llm_path(gen.MODEL), "a", encoding="utf-8") as fout:
        for k in order:
            if a.budget and done >= a.budget:
                _log(f"예산 {a.budget}회 소진 → 남은 {len(order) - done}회는 다음에")
                break
            c = calls[k]
            done += 1
            try:
                prompt = f"[자료]\n{gen._format_chunks(c['chunks'])}\n\n[질문]\n{c['q']}"
                system = gen.rag_system() if hasattr(gen, "rag_system") else gen.SYS_RAG  # 서비스와 같은 답변 프롬프트
                text = _with_rate_limit_retry(lambda: gen._call(prompt, system, retries=2))
            except DailyLimit:
                _log("Gemini 일일 한도 초과 → 중단 (재개 가능)")
                break
            except NetworkDown as e:
                _log(f"네트워크가 끊겨 중단 ({e}) → 연결 후 같은 명령으로 이어서 실행 (실패한 호출은 저장 안 됨)")
                break
            except Exception as e:
                fails += 1
                _log(f"  실패 {fails}: {str(e)[:70]}")
                if fails >= 3:
                    _log("연속 3회 실패 → 중단")
                    break
                continue
            fails = 0
            ins = generate.is_insufficient(text)   # 서비스와 같은 규칙 (문구가 있고 인용 번호가 없을 때만 보류)
            fout.write(json.dumps({"qh": k[0], "fh": k[1], "rep": k[2], "insufficient": ins,
                                   "tags": sorted(c["tags"]), "answer": text}, ensure_ascii=False) + "\n")
            fout.flush()
            time.sleep(a.sleep)
    _log(f"호출 {done}회 시도, 남은 판정 {len(need) - done}회 이하")


def _route_path(model):
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    return OUT_DIR / f"route_check_{safe}.json"


def cmd_route_check(a):
    """라우터(generate.SYS_ROUTE)가 무관·병원 행정 질문을 검색 경로 전에 거르는지 확인.
    질의 = 무관 질문 40개 + 확인용 30개 (대화 기록 없음, 질의당 Gemini 1회, 성공한 것만 캐시).
    서비스에서 NONE 규칙이 실제로 영향을 주는 것은 '라우터를 통과해 검색 경로로 온 질의'뿐이다."""
    import generate

    NL = chr(10)
    model = a.model or _default_model()
    qs = [(t, f"무관-{'비의학' if kd == 'nonmed' else '의학 유사'}") for _, t, kd in load_offtopic()]
    if HOLDOUT_PATH.exists():
        qs += [(t, f"확인용-{lb}") for _, t, lb in load_holdout()]
    path = _route_path(model)
    cache = _read_json(path, {})
    need = [q for q, _ in qs if sha1(q) not in cache]
    _log(f"라우터 확인: 질의 {len(qs)}개 중 캐시에 있음 {len(qs) - len(need)}개, 필요 {len(need)}개 → Gemini 호출 {len(need)}회")
    if need and not a.plan:
        gen = setup_gemini(a.model)
        fails = 0
        for q in need:
            prompt = "[이전 대화]" + NL + "(없음)" + NL + NL + "[현재 입력]" + NL + q   # generate.route 와 같은 입력 형식
            try:
                raw = _with_rate_limit_retry(lambda: gen._call(prompt, gen.SYS_ROUTE, retries=2, json_mode=True))
                d = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
                intent = str(d.get("intent") or "").strip().lower()
                if intent not in generate.INTENTS:
                    raise ValueError(f"알 수 없는 intent {intent!r}")
            except DailyLimit:
                _log("Gemini 일일 한도 초과 → 중단 (재개 가능)")
                break
            except NetworkDown as ex:
                _log(f"네트워크가 끊겨 중단 ({ex}) → 같은 명령으로 이어서 실행")
                break
            except Exception as ex:
                fails += 1
                _log(f"  실패 {fails}: {str(ex)[:70]}")
                if fails >= 3:
                    _log("연속 3회 실패 → 중단")
                    break
                continue
            fails = 0
            cache[sha1(q)] = {"intent": intent}
            _write_json(path, cache)
            time.sleep(a.sleep)
    # 보고서: 라우터가 거른 수 / 검색 경로로 온 수, 검색 경로로 온 것 중 NONE 규칙·점수 보류 결과
    v2c = load_expansions_none(model)
    gate_cur = {}
    for setn in ("offtopic", "holdout"):
        rp = _run_path(setn, "hybrid_morph")
        if rp.exists():
            gate_cur.update(_read_json(rp)["gate"])
    key_of = {t: k for k, t, _ in load_offtopic()}
    if HOLDOUT_PATH.exists():
        key_of.update({t: k for k, t, _ in load_holdout()})
    groups = {}
    for q, g in qs:
        groups.setdefault(g, []).append(q)
    L = ["## 라우터 확인: 검색 경로로 오는 질의 (대화 기록 없음)", "",
         "| 묶음 | 질의 수 | 라우터 판정 완료 | off_topic (라우터가 차단) | smalltalk | medical·followup (검색 경로로 감) |",
         "|---|---|---|---|---|---|"]
    for g, ql in groups.items():
        done = [q for q in ql if sha1(q) in cache]
        n_off = sum(cache[sha1(q)]["intent"] == "off_topic" for q in done)
        n_sm = sum(cache[sha1(q)]["intent"] == "smalltalk" for q in done)
        n_med = sum(cache[sha1(q)]["intent"] in ("medical", "followup") for q in done)
        L.append(f"| {g} | {len(ql)} | {len(done)} | {n_off} | {n_sm} | {n_med} |")
    L += ["", "검색 경로로 온 질의 (라우터가 medical·followup 으로 분류) — NONE 규칙(v2)과 현재 점수 보류가 어떻게 판정하는지:", "",
          "| 묶음 | 질문 | 라우터 | NONE 규칙(v2 확장) | 현재 순서 점수 판정 |", "|---|---|---|---|---|"]
    for g, ql in groups.items():
        for q in ql:
            it = cache.get(sha1(q))
            if not it or it["intent"] not in ("medical", "followup"):
                continue
            ent = v2c.get(sha1(q))
            v2s = "-" if ent is None else ("바로 보류(NONE)" if expansion_abstains(ent) else f"검색 ({ent['status']})")
            gc = gate_cur.get(key_of.get(q))
            gs = "-" if gc is None else ("점수 보류" if gc["insufficient"] else f"통과 ({gc['top']:.3f})")
            L.append(f"| {g} | {q} | {it['intent']} | {v2s} | {gs} |")
    text = NL.join(L)
    print(text)
    (OUT_DIR / "report_route_check.md").write_text(text + NL, encoding="utf-8")
    _log(f"저장: {OUT_DIR / 'report_route_check.md'}")


def cmd_resume_v2(a):
    """수정 프롬프트(v2, NONE 규칙) 평가를 처음부터 끝까지 이어서 실행하는 한 줄 명령:  python eval_search.py resume-v2
    ① v2 확장 검색어 생성(330회) → ② 라우터 확인(70회) → ③ 검색 실행(Gemini 없음) → ④ 새 청크 판정 → ⑤ 보고서.
    각 단계는 캐시에서 이어서 하므로 끊기거나 한도에 걸려도 같은 명령을 다시 실행하면 된다."""
    import types

    def ns(**kw):
        d = dict(qa_dir=a.qa_dir, model=a.model, data_dir=a.data_dir, sleep=4)
        d.update(kw)
        return types.SimpleNamespace(**d)

    _log("=== v2 확장 검색어 생성 ===")
    cmd_expand_gen(ns(prompt=NONE_SOURCE, plan=False, budget=0))
    _log("=== 라우터 확인 ===")
    cmd_route_check(ns(plan=False))
    miss = [(s_, c) for s_, c in (("quality", EXPAND_FIRST_NONE), ("stability", EXPAND_FIRST_NONE),
                                  ("offtopic", EXPAND_FIRST_NONE), ("holdout", EXPAND_FIRST_NONE),
                                  ("holdout", "hybrid_morph")) if not _run_path(s_, c).exists()]
    v2 = load_expansions_none(a.model or _default_model())
    need_q = [q for _, q, _ in load_offtopic() + load_holdout() + load_stability() if sha1(q) not in v2]
    if miss and need_q:
        _log(f"검색 실행은 건너뜀: v2 확장 검색어가 없는 질의 {len(need_q)}개 (Gemini 한도·네트워크) → 같은 명령을 다시 실행하세요")
        return
    if miss:
        _log(f"=== 검색 실행 {miss} ===")
        cmd_run(ns(set="quality,stability,offtopic,holdout", configs="hybrid_morph," + EXPAND_FIRST_NONE, force=False,
                   replay_queries=None, bm25_cache=a.bm25_cache, sleep=0))
    _log("=== 새 청크 판정 ===")
    cmd_judge(ns(split="dev", configs=None, plan=False, max_calls=0))
    _log("=== 보고서 ===")
    cmd_report_order(ns(current="gen_retrieve_morph", new=EXPAND_FIRST_NONE))
    cmd_route_check(ns(plan=False))   # 캐시로 보고서만 다시 (호출 0회)


def cmd_resume(a):
    """끊긴 뒤 이어서 실행하는 한 줄 명령:  python eval_search.py resume
    Gemini 가 필요한 단계를 캐시에서 이어서 실행(확장 검색어 → 보류 판정 통합 → 청크 판정)하고, 필요한 run 결과가 다 있으면
    보고서(순서 비교·보류 진단·품질·안정성)를 다시 만든다. 몇 번을 실행해도 안전하다 (끝난 호출은 건너뜀).
    네트워크가 끊기면 해당 단계가 스스로 멈추므로 연결 후 같은 명령을 다시 실행하면 된다."""
    import types

    def ns(**kw):
        d = dict(qa_dir=a.qa_dir, model=a.model, data_dir=a.data_dir, sleep=4)
        d.update(kw)
        return types.SimpleNamespace(**d)

    steps = [("확장 검색어 생성", cmd_expand_gen, ns(plan=False, budget=0)),
             ("보류 판정 통합 호출", cmd_gate_llm, ns(plan=False, budget=0, no_noise=False)),
             ("청크 판정", cmd_judge, ns(split="dev", configs=None, plan=False, max_calls=0))]
    for name, fn, args in steps:
        _log(f"=== {name} ===")
        fn(args)
    # 검색 실행 결과: 없거나(안정성셋 변경 전 것이라) 낡은 것만 다시 계산 (형태소 BM25 로드가 필요해 메모리 5GB 이상)
    wanted = [("stability", c) for c in ("dense", "hybrid_morph", "gen_retrieve_morph", "gen_retrieve_dense",
                                         "gen_rrf_morph", EXPAND_FIRST)] + \
             [("offtopic", "hybrid_morph"), ("offtopic", EXPAND_FIRST), ("quality", EXPAND_FIRST)]

    def state(s, c):
        p = _run_path(s, c)
        if not p.exists():
            return "missing"
        h = _set_hash(s)
        return "stale" if (h is not None and _read_json(p).get("set_hash") != h) else "ok"

    todo = [(s, c, state(s, c)) for s, c in wanted]
    todo = [t for t in todo if t[2] != "ok"]
    bm25 = str(ROOT.parent / "scps" / "bm25_index")
    stale_stab = [c for s, c, st in todo if s == "stability" and st == "stale"]
    if stale_stab:
        _log(f"=== 안정성셋 변경 전 결과 {stale_stab} 다시 계산 ===")
        cmd_run(ns(set="stability", configs=",".join(stale_stab), force=True, replay_queries="expansions",
                   bm25_cache=bm25, sleep=0))
    missing = [(s, c) for s, c, st in todo if st == "missing"]
    if missing:
        _log(f"=== 없는 결과 계산 {missing} ===")
        cmd_run(ns(set=",".join(sorted({s for s, _ in missing})), configs=",".join(sorted({c for _, c in missing})),
                   force=False, replay_queries="expansions", bm25_cache=bm25, sleep=0))
    if todo:
        cmd_judge(ns(split="dev", configs=None, plan=False, max_calls=0))   # 새로 나온 청크 판정 (소량)
    cfgs = "dense,hybrid_morph,gen_retrieve_dense,gen_retrieve_morph,gen_rrf_morph," + EXPAND_FIRST
    for name, fn, args in [
        ("보류 진단", cmd_gate_diag, ns(configs="dense,hybrid_morph,gen_retrieve_morph," + EXPAND_FIRST, fixed_from="dense",
                                    sweep=[0.50, 0.55, 0.58, 0.60, 0.62, 0.65], no_llm=False, exclude="")),
        ("보류 기준 비교(512)", cmd_gate_eval, ns(rr_max_len=512, exclude="", no_llm=True)),
        ("순서 비교", cmd_report_order, ns(current="gen_retrieve_morph", new=EXPAND_FIRST)),
        ("품질 보고서", cmd_report, ns(set="quality", split="dev", configs=cfgs, ref="gen_retrieve_morph")),
        ("안정성 보고서", cmd_report, ns(set="stability", split="dev", configs=cfgs, ref="gen_retrieve_morph")),
        ("판정 신뢰도", cmd_judge_agreement, ns()),
    ]:
        _log(f"=== {name} ===")
        fn(args)


def _default_model():
    import generate

    _load_env()
    return os.environ.get("GEMINI_MODEL") or generate.MODEL


def cmd_report(a):
    if a.set == "stability":
        text, data = report_stability(a)
        name = "report_stability"
    else:
        text, data = report_quality(a)
        name = f"report_quality_{a.split}"
    print(text)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    _write_json(OUT_DIR / f"{name}.json", data)
    _log(f"저장: {OUT_DIR / (name + '.md')}")


# ---------------------------------------------------------------------------
# export-csv: 사람 검수용 판정 표본 (등급별 층화)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 판정 신뢰도: Gemini 판정 vs Claude 교차 판정 (사람 검수 대체: 의학 전문 지식 필요)
#   CSV: human_check_dev.csv (llm_grade + claude_draft 열) / human_check_dev_v2.csv (+ _key.csv 에 llm_grade)
# ---------------------------------------------------------------------------
GOLD_SUSPECT_PATH = EVAL_DIR / "gold_suspect.json"
CHECK_V1 = OUT_DIR / "human_check_dev.csv"
CHECK_V2 = OUT_DIR / "human_check_dev_v2.csv"
CHECK_V2_KEY = OUT_DIR / "human_check_dev_v2_key.csv"


def load_gold_suspect():
    """→ {qkey: {"reason", ...}}  gold(정답)가 의심스러운 질문. 키만 저장 (QA 원문은 저장소에 두지 않음)"""
    d = _read_json(GOLD_SUSPECT_PATH, {"items": []})
    return {x["qkey"]: x for x in d["items"]}


def read_cross_csv(path, key_path=None):
    """→ [{"no", "qkey", "llm", "other", "group"}]  (claude_draft 가 0/1/2 로 채워진 행만)"""
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    key = {}
    if key_path and Path(key_path).exists():
        with open(key_path, encoding="utf-8-sig", newline="") as f:
            key = {r["no"]: r for r in csv.DictReader(f)}
    out = []
    for r in rows:
        k = key.get(r["no"], {})
        g = r.get("llm_grade") or k.get("llm_grade")
        c = (r.get("claude_draft") or "").strip()
        if g in (None, "") or c not in ("0", "1", "2"):
            continue
        out.append({"no": r["no"], "qkey": r["qkey"], "llm": int(g), "other": int(c),
                    "group": r.get("source_group") or k.get("source_group") or ""})
    return out


def _kappas(rows):
    from sklearn.metrics import cohen_kappa_score as ck
    a, b = [r["llm"] for r in rows], [r["other"] for r in rows]
    out = {"n": len(rows), "agree": sum(x == y for x, y in zip(a, b))}
    for name, w in (("kappa", None), ("linear", "linear"), ("quadratic", "quadratic")):
        out[name] = float(ck(a, b, labels=[0, 1, 2], weights=w))
    return out


def _cluster_ci(rows, metric, n=BOOTSTRAP, seed=SEED):
    """같은 질문의 행은 묶어서 복원추출 (한 질문에 청크가 둘 이상 있을 수 있음)"""
    clusters = {}
    for r in rows:
        clusters.setdefault(r["qkey"], []).append(r)
    cl = list(clusters.values())
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = [cl[i] for i in rng.integers(0, len(cl), len(cl))]
        v = metric([r for c in pick for r in c])
        if v == v:  # NaN 제외 (한쪽 판정이 전부 같은 값이면 κ가 정의되지 않음)
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def _sign_test_p(k_more, k_less):
    """양쪽 검정 정확 부호검정 p (어긋난 건 중 한쪽이 더 후한 쪽인지)"""
    from math import comb
    n = k_more + k_less
    if n == 0:
        return 1.0
    m = min(k_more, k_less)
    return min(1.0, 2 * sum(comb(n, i) for i in range(m + 1)) / 2 ** n)


def agreement_section(rows, title, suspect=(), notes=()):
    """Gemini(llm) vs Claude(other) 일치도 → markdown 줄 목록"""
    if not rows:
        return []
    L = [f"### {title}", ""]
    if notes:
        L += [f"> ⚠ {x}" for x in notes] + [""]

    def block(rs, tag):
        k = _kappas(rs)
        lin = _cluster_ci(rs, lambda x: _kappas(x)["linear"])
        quad = _cluster_ci(rs, lambda x: _kappas(x)["quadratic"])
        rel = sum((r["llm"] >= 1) == (r["other"] >= 1) for r in rs)
        core = sum((r["llm"] == 2) == (r["other"] == 2) for r in rs)
        more_g = sum(r["llm"] > r["other"] for r in rs)
        more_c = sum(r["llm"] < r["other"] for r in rs)
        nq = len({r["qkey"] for r in rs})
        out = [f"**{tag}** — {k['n']}건, 질문 {nq}개", "",
               "| 지표 | 값 | 95% CI (질문 단위 부트스트랩) |", "|---|---|---|",
               f"| 등급 일치율 | {k['agree']}/{k['n']} = {k['agree'] / k['n']:.1%} | |",
               f"| 단순 κ | {k['kappa']:.3f} | |",
               f"| **가중 κ (선형)** | **{k['linear']:.3f}** | [{lin[0]:.3f}, {lin[1]:.3f}] |",
               f"| 가중 κ (제곱) | {k['quadratic']:.3f} | [{quad[0]:.3f}, {quad[1]:.3f}] |",
               f"| 관련 여부(≥1) 일치 | {rel}/{k['n']} = {rel / k['n']:.1%} | |",
               f"| 핵심 여부(=2) 일치 | {core}/{k['n']} = {core / k['n']:.1%} | |", "",
               f"어긋난 {k['n'] - k['agree']}건 중 Gemini가 더 후함 {more_g}건, Claude가 더 후함 {more_c}건", "",
               "혼동행렬 (행 = Gemini, 열 = Claude)", "", "| | Claude 0 | Claude 1 | Claude 2 |", "|---|---|---|---|"]
        for g in (0, 1, 2):
            out.append(f"| Gemini {g} | " + " | ".join(str(sum(r["llm"] == g and r["other"] == c for r in rs))
                                                      for c in (0, 1, 2)) + " |")
        return out + [""]

    L += block(rows, "전체")
    sus = [r for r in rows if r["qkey"] in suspect]
    if sus:
        L += block([r for r in rows if r["qkey"] not in suspect],
                   f"gold 의심 질문 제외 ({', '.join(sorted({r['qkey'] for r in sus}))} · {len(sus)}건 뺌)")
    groups = sorted({r["group"] for r in rows if r["group"]})
    if len(groups) > 1:
        L += ["구성 출처별 일치 (Gemini 확장 구성에서만 나온 청크에서 Gemini 판정이 더 후한지 보려는 것):", "",
              "| 출처 | 건수 | 정확 일치 | 가중 κ (선형) | Gemini가 더 후함 | Claude가 더 후함 | 방향 부호검정 p | "
              "0↔1 경계 불일치 | 1↔2 경계 불일치 | 0↔2 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for gname in groups:
            rs = [r for r in rows if r["group"] == gname]
            k = _kappas(rs)
            mg, mc = sum(r["llm"] > r["other"] for r in rs), sum(r["llm"] < r["other"] for r in rs)
            pair = lambda x, y: sum({r["llm"], r["other"]} == {x, y} for r in rs)
            L.append(f"| {gname} | {k['n']} | {k['agree']}/{k['n']} ({k['agree'] / k['n']:.1%}) | {k['linear']:.3f} | "
                     f"{mg} | {mc} | {_sign_test_p(mg, mc):.2f} | {pair(0, 1)} | {pair(1, 2)} | {pair(0, 2)} |")
        L += ["", "부호검정 p가 크면 '어긋날 때 어느 쪽이 더 후한지'에 방향성이 있다고 볼 근거가 없다는 뜻이다 (표본이 작아 검정력도 낮다)."]
        L.append("")
    for x in notes:
        pass
    L.append("※ Claude 판정은 사람 정답이 아니라 다른 계열 모델의 교차 판정이다. 표본이 작아 CI가 넓다.")
    return L + [""]


def agreement_report_lines():
    suspect = set(load_gold_suspect())
    L = []
    L += agreement_section(
        read_cross_csv(CHECK_V1), "판정 신뢰도 ① human_check_dev.csv — Gemini vs Claude 교차 판정", suspect,
        notes=["이 CSV에는 llm_grade(Gemini 등급) 열이 같은 파일에 들어 있었다. 판정자(Claude)가 판정 전에 그 열을 볼 수 있었는지는 "
               "확인되지 않았으므로, 볼 수 있었다면 일치도가 과대평가되었을 수 있다."])
    L += agreement_section(
        read_cross_csv(CHECK_V2, CHECK_V2_KEY),
        "판정 신뢰도 ② human_check_dev_v2.csv (구성 출처 층화) — Gemini vs Claude 교차 판정", suspect,
        notes=["판정자(Claude)가 판정 전에 key 파일(human_check_dev_v2_key.csv, Gemini 등급)을 볼 수 있었다. "
               "이 CSV는 llm_grade 를 본 파일에서 일부러 뺐지만 판정이 완전히 독립적이었다고 볼 수 없으므로, "
               "Gemini 등급에 끌렸다면 일치도(κ)는 과대평가되고 '자기 구성 우대 편향'은 과소평가되었을 수 있다."])
    return L


def cmd_judge_agreement(a):
    L = ["## 판정 신뢰도 (Gemini 판정 vs Claude 교차 판정)", ""] + agreement_report_lines()
    text = "\n".join(L)
    print(text)
    (OUT_DIR / "report_judge_agreement.md").write_text(text + "\n", encoding="utf-8")
    _log(f"저장: {OUT_DIR / 'report_judge_agreement.md'}")


def cmd_mark_gold(a):
    """gold 의심 질문 등록: eval/gold_suspect.json (키·사유만). CSV 의 해당 행 memo 앞에 [gold 의심] 표시."""
    d = _read_json(GOLD_SUSPECT_PATH, {"note": "gold(정답)가 의심스러운 질문 키. QA 원문은 저장하지 않음", "items": []})
    if not any(x["qkey"] == a.qkey for x in d["items"]):
        d["items"].append({"qkey": a.qkey, "reason": a.reason, "marked": datetime.now().strftime("%Y-%m-%d")})
        _write_json(GOLD_SUSPECT_PATH, d)
    for path in (CHECK_V1, CHECK_V2):
        if not Path(path).exists():
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            fields, rows = rd.fieldnames, list(rd)
        n = 0
        for r in rows:
            if r["qkey"] == a.qkey and "[gold 의심]" not in (r.get("memo") or ""):
                r["memo"] = ("[gold 의심] " + (r.get("memo") or "")).strip()
                n += 1
        if n:
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
        _log(f"{Path(path).name}: {a.qkey} {n}행에 [gold 의심] 표시")
    _log(f"등록 완료 → {GOLD_SUSPECT_PATH}")


# ---------------------------------------------------------------------------
# export-cross: 다음 교차 판정용 표본 (구성 출처 열, Gemini 구성에서만 나온 청크 절반 이상, 질문 중복 없음)
#   · Gemini 구성 = 이름이 gen_ 로 시작하는 구성(확장 검색어를 쓰는 경로). 그 구성의 상위 5개에 들고
#     Gemini 를 쓰지 않는 구성(dense/bm25/hybrid 류)의 상위 10에는 없는 청크 = 'gemini_only'
#   · llm_grade 는 CSV 에 넣지 않고 _key.csv 에 따로 둔다 (Claude 가 Gemini 판정을 보고 따라가지 않게)
#   · 이전 표본(v1)에 쓴 (질문, 청크) 쌍과 gold 의심 질문은 제외, 가능하면 v1 에 없던 질문만 사용
# ---------------------------------------------------------------------------
def cmd_export_cross(a):
    model = a.model or _default_model()
    items = {k: rec for k, _, rec in load_split("dev", a.qa_dir)}
    cache = load_judgments(model)
    runs = load_runs("quality")
    suspect = set(load_gold_suspect())
    texts, src = {}, {}
    for cfg, r in runs.items():
        gem = cfg.startswith("gen_")
        for qkey, lst in r["results"].items():
            if qkey not in items:
                continue
            for c in lst[:K_EVAL]:
                if c["h"] in r["texts"]:
                    texts[c["h"]] = r["texts"][c["h"]]
                src.setdefault((qkey, c["h"]), {"gem": set(), "other": set()})["gem" if gem else "other"].add(cfg)
    used_pairs, used_q = set(), set()
    if CHECK_V1.exists():
        with open(CHECK_V1, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                used_pairs.add((r["qkey"], sha1(r["chunk_text"])))
                used_q.add(r["qkey"])
    cand = {"gemini_only": {}, "other": {}}  # 그룹 → 등급 → {qkey: [h...]}
    for (qkey, h), e in src.items():
        if qkey in suspect or (qkey, h) in used_pairs or h not in texts:
            continue
        g = cache.get((sha1(items[qkey]["question"]), h))
        if g is None:
            continue
        grp = "gemini_only" if (e["gem"] and not e["other"]) else "other"
        cand[grp].setdefault(g, {}).setdefault(qkey, []).append(h)
    rng = random.Random(SEED)
    chosen, taken = [], set()

    def take(grp, grade, prefer_new):
        pool = sorted(q for q in cand[grp].get(grade, {}) if q not in taken)
        new = [q for q in pool if q not in used_q]
        pool = new if (prefer_new and new) else pool
        if not pool:
            return False
        q = rng.choice(pool)
        h = rng.choice(sorted(cand[grp][grade][q]))
        taken.add(q)
        chosen.append((q, h, grp, grade))
        return True

    n_gem = a.gemini_only
    plan = [("gemini_only", n_gem), ("other", a.n - n_gem)]
    for grp, total in plan:
        share = [total // 3 + (1 if i < total % 3 else 0) for i in range(3)]   # 등급 2/1/0 에 고르게
        want = dict(zip((2, 1, 0), share))
        got = 0
        for grade in (2, 1, 0):
            for _ in range(want[grade]):
                got += take(grp, grade, prefer_new=True)
        while got < total:                                   # 모자라면 다른 등급으로 채움
            if not any(take(grp, g, prefer_new=True) for g in (2, 1, 0)):
                break
            got += 1
    if len(chosen) < a.n:
        raise ValueError(f"조건을 만족하는 표본이 {len(chosen)}건뿐 (필요 {a.n})")
    rng.shuffle(chosen)
    with open(CHECK_V2, "w", encoding="utf-8-sig", newline="") as f, \
            open(CHECK_V2_KEY, "w", encoding="utf-8-sig", newline="") as fk:
        w, wk = csv.writer(f), csv.writer(fk)
        w.writerow(["no", "qkey", "question", "gold_answer", "config_source", "source_group",
                    "chunk_text", "claude_draft", "human_grade(0/1/2)", "memo"])
        wk.writerow(["no", "qkey", "chunk_sha1", "llm_grade", "source_group"])
        for n, (q, h, grp, grade) in enumerate(chosen, 1):
            e = src[(q, h)]
            source = ", ".join(sorted(e["gem"] | e["other"]))
            w.writerow([n, q, items[q]["question"], items[q]["answer"], source, grp, texts[h], "", "", ""])
            wk.writerow([n, q, h, grade, grp])
    from collections import Counter
    c = Counter((g, gr) for _, _, g, gr in chosen)
    _log(f"{len(chosen)}건 (질문 {len({q for q, *_ in chosen})}개, v1에 없던 질문 {sum(q not in used_q for q, *_ in chosen)}개) → {CHECK_V2}")
    for g in ("gemini_only", "other"):
        _log(f"  {g}: " + ", ".join(f"등급{gr} {c[(g, gr)]}건" for gr in (2, 1, 0)))
    _log(f"  Gemini 판정은 {CHECK_V2_KEY} 에 따로 저장 (Claude 판정 때 보여주지 마세요)")


# ---------------------------------------------------------------------------
# report-order: 보류→확장(현재 서비스 순서) vs 확장→검색→보류(평가 구성) 한 표
#   구어체(안정성셋): 보류율·뒤집힘·상위 5개 겹침 / 무관 질문 통과율(특히 의학 유사) / dev(시험형) / 확장 결과 상태
#   현재 순서의 무관 질문 통과율 = hybrid_morph run 의 보류 판정 (원 질문 상위 5개 최고 코사인, 서비스와 같은 기준)
# ---------------------------------------------------------------------------
_REFUSAL = re.compile(r"의학적이지 않|건강 관련 질문이 아|건강과 관련|의학과 관련|생성할 수 없|검색어를 (?:생성|만들)|관련이 없|"
                      r"not (?:a )?(?:medical|health)|non-?medical|cannot generate|unable to|not related|no (?:medical|health)", re.I)


def is_refusal_expansion(qs):
    """확장 결과가 검색어가 아니라 '의학 질문이 아니라 만들 수 없음' 같은 거부 문구인지 (Gemini 가 빈 값 대신 문구로 답함)"""
    return any(_REFUSAL.search(x) for x in qs[1:])


def _stab_stats(r, st):
    jac, same, top1, flips, ins = [], [], [], [], []
    for g in st["groups"]:
        keys = [f"s{g['gid']}:{vi}" for vi in range(1 + len(g["variants"]))]
        ids = [[x["h"] for x in r["results"][k][:K_MAIN]] for k in keys]
        gates = [r["gate"][k]["insufficient"] for k in keys]
        ins += gates
        flips.append(float(len(set(gates)) > 1))
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                A, B = set(ids[i]), set(ids[j])
                jac.append(len(A & B) / len(A | B) if A | B else 1.0)
                same.append(float(A == B))
                top1.append(float(bool(ids[i]) and bool(ids[j]) and ids[i][0] == ids[j][0]))
    return {"insuff": float(np.mean(ins)), "flip": bootstrap_ci(flips), "jac": bootstrap_ci(jac),
            "same": bootstrap_ci(same), "top1": bootstrap_ci(top1)}


def cmd_report_order(a):
    cur, new = a.current, a.new
    model = a.model or _default_model()
    st = _read_json(STABILITY_PATH)
    sr = load_runs("stability", [cur, new])
    orr = load_runs("offtopic", ["hybrid_morph", new])
    s_cur, s_new = _stab_stats(sr[cur], st), _stab_stats(sr[new], st)
    f = lambda t: _fmt(*t)

    off_items = load_offtopic()
    kinds = {k: kd for k, _, kd in off_items}
    txt = {k: t for k, t, _ in off_items}

    def passrate(r, kind=None):
        ks = [k for k in r["gate"] if kind is None or kinds[k] == kind]
        n_pass = sum(not r["gate"][k]["insufficient"] for k in ks)
        return n_pass, len(ks)

    o_cur, o_new = orr["hybrid_morph"], orr[new]
    P = lambda r, kd: (lambda x: f"{x[0]}/{x[1]} ({x[0] / x[1]:.0%})")(passrate(r, kd))

    lines = [f"## 순서 비교: 보류 → 확장 (이전 v1 서비스) vs 확장 → 검색 → 보류 ({new}, v2 서비스 흐름)", "",
             f"이전(v1 서비스) = {cur} (원 질문 최고 코사인으로 보류 판정 후 통과한 질의만 Gemini 확장), "
             f"확장 먼저(v2 서비스 흐름) = {new} (모든 질의를 확장하고, 확장이 NONE 이면 검색 없이 보류, 원 질문+확장 검색어로 검색한 청크를 코사인순으로 합쳐 상위 5개 최고 코사인으로 판정). "
             + (f"보류 임계값은 둘 다 {sr[cur]['min_score']}." if sr[cur]["min_score"] == sr[new]["min_score"] else
              f"⚠ 보류 임계값이 다르다: 현재 {sr[cur]['min_score']} / 확장 먼저 {sr[new]['min_score']} (서비스 {sr[new].get('service_min_score', '?')}). 같은 값으로 다시 run 해야 순서 효과만 비교된다."), "",
             "| 지표 | 이전 순서(v1) | 확장 먼저(v2 흐름) |", "|---|---|---|",
             f"| **구어체 질문 (안정성셋 {len(st['groups'])}그룹, {len(st['groups']) * (1 + len(st['groups'][0]['variants']))}개)** | | |",
             f"| 보류율 | {s_cur['insuff']:.1%} | {s_new['insuff']:.1%} |",
             f"| 그룹 안에서 보류 판정이 갈린 비율 (뒤집힘) | {f(s_cur['flip'])} | {f(s_new['flip'])} |",
             f"| 상위 5개 겹침 (Jaccard@5, 변형 쌍 평균) | {f(s_cur['jac'])} | {f(s_new['jac'])} |",
             f"| 상위 5개 집합 동일 | {f(s_cur['same'])} | {f(s_new['same'])} |",
             f"| 1위 일치 | {f(s_cur['top1'])} | {f(s_new['top1'])} |",
             f"| **무관 질문 통과율 ({len(off_items)}개) — 낮을수록 좋음** | | |",
             f"| 전체 | {P(o_cur, None)} | {P(o_new, None)} |",
             f"| 비의학 | {P(o_cur, 'nonmed')} | {P(o_new, 'nonmed')} |",
             f"| **의학 유사** | **{P(o_cur, 'near')}** | **{P(o_new, 'near')}** |"]

    # dev (시험 문제형)
    dev_keys = set(_read_json(QUESTIONS_PATH)["dev"])
    qr = load_runs("quality", [cur, new])
    dpass = {c: np.mean([not x["insufficient"] for k, x in qr[c]["gate"].items() if k in dev_keys]) for c in (cur, new)}
    import types
    ns = types.SimpleNamespace(split="dev", configs=f"{cur},{new}", ref=cur, qa_dir=a.qa_dir, model=model)
    _, qd = report_quality(ns)
    pn, pc = qd["per_query"][new]["ndcg5"], qd["per_query"][cur]["ndcg5"]
    d = paired_ci(pn, pc)
    lines += [f"| **dev 시험 문제형 (100문항)** | | |",
              f"| 보류율 | {1 - dpass[cur]:.1%} | {1 - dpass[new]:.1%} |",
              f"| nDCG@5 | {f(bootstrap_ci(pc))}{' †잠정' if qd['unjudged'][cur] else ''} | "
              f"{f(bootstrap_ci(pn))}{' †잠정' if qd['unjudged'][new] else ''} |",
              f"| nDCG@5 차이 (확장 먼저 − 현재) | | {f(d)}{' †잠정' if any(qd['unjudged'].values()) else ''} |"]
    if any(qd["unjudged"].values()):
        lines.append(f"| † 판정 안 된 청크 수 | {qd['unjudged'][cur]} | {qd['unjudged'][new]} |")
        lines.append("| | 판정 안 된 청크는 0점으로 계산해 nDCG가 실제보다 낮게 나온다. `judge`(또는 `resume`) 후 다시 실행하면 확정 | |")

    # Gemini 호출 수 (확장+답변 기준, 라우터·진료과 추천 제외)
    def calls(r_gate, expand_all):
        n = len(r_gate)
        p = sum(not x["insufficient"] for x in r_gate.values()) / n
        return (1 + p) if expand_all else 2 * p
    lines += ["| **질문당 Gemini 호출 (확장+답변)** | | |",
              f"| 구어체 | {calls(sr[cur]['gate'], False):.2f}회 | {calls(sr[new]['gate'], True):.2f}회 |",
              f"| 무관 질문 | {calls(o_cur['gate'], False):.2f}회 | {calls(o_new['gate'], True):.2f}회 |",
              f"| dev | {2 * dpass[cur]:.2f}회 | {1 + dpass[new]:.2f}회 |"]

    # 확장 결과 상태 (빈 확장·원문과 같음 / 생성 실패)
    exp = load_expansions(model)
    dev_q = [q for k, q, _ in load_split("dev", a.qa_dir)]
    groups = {"dev": dev_q, "무관 질문": [t for _, t, _ in off_items],
              "안정성셋": [t for _, t, _ in load_stability()]}
    v2 = new == EXPAND_FIRST_NONE
    exp2 = load_expansions_none(model) if v2 else {}
    pname = "서비스 프롬프트(generate.SYS_QUERY)" if NONE_SOURCE == "svc" else "수정 프롬프트(v2)"
    if v2:
        from collections import Counter
        lines += ["", f"### {pname} 확장 결과 상태", "",
                  "| 질의 묶음 | 질의 수 | 정상 확장 | 일부 거부 문구 버림 | NONE | 거부 문구만 옴 (NONE처럼 보류) | 응답 이상 (원 질문만 검색) | 캐시에 없음 |",
                  "|---|---|---|---|---|---|---|---|"]
        for gname, qs in groups.items():
            c = Counter(exp2[sha1(q)]["status"] for q in qs if sha1(q) in exp2)
            lines.append(f"| {gname} | {len(qs)} | {c['ok']} | {c['partial']} | {c['none']} | {c['refused_text']} | "
                         f"{c['bad']} | {sum(sha1(q) not in exp2 for q in qs)} |")
        ab = lambda qs: sum(expansion_abstains(exp2[sha1(q)]) for q in qs if sha1(q) in exp2)
        nm = [t for _, t, kd in off_items if kd == "nonmed"]
        nr = [t for _, t, kd in off_items if kd == "near"]
        lines += ["", "**확장 단계에서 바로 보류(NONE·거부 문구)된 질의** — 무관 질문은 많을수록 좋고, 의학 질문(dev·안정성셋)은 0에 가까워야 한다:", "",
                  "| 묶음 | 바로 보류 |", "|---|---|",
                  f"| 무관 질문 비의학 | {ab(nm)}/{len(nm)} |", f"| 무관 질문 의학 유사 | {ab(nr)}/{len(nr)} |",
                  f"| **dev (의학 질문인데 잃는 비용)** | **{ab(groups['dev'])}/{len(groups['dev'])}** |",
                  f"| **안정성셋 (의학 질문인데 잃는 비용)** | **{ab(groups['안정성셋'])}/{len(groups['안정성셋'])}** |"]
    else:
        lines += ["", "### 확장 검색어 결과 상태", "",
                  "| 질의 묶음 | 질의 수 | 정상 확장 | 거부 문구가 확장으로 옴 | 확장 비어 있음·원문과 같음 | 생성 실패로 캐시에 없음 |",
                  "|---|---|---|---|---|---|"]
        for gname, qs in groups.items():
            have = [q for q in qs if sha1(q) in exp]
            empty = [q for q in have if len(exp[sha1(q)]) <= 1]
            refused = [q for q in have if q not in empty and is_refusal_expansion(exp[sha1(q)])]
            lines.append(f"| {gname} | {len(qs)} | {len(have) - len(empty) - len(refused)} | {len(refused)} | "
                         f"{len(empty)} | {len(qs) - len(have)} |")
    lines += ["", "확장 검색어는 두 순서 모두 같은 캐시(expand-gen)에서 가져와, 순서 차이만 비교한다 (Gemini 출력의 무작위성 제거)."
              if not v2 else f"현재 순서는 예전 프롬프트(v1), 이 구성은 {pname}로 만든 확장 검색어를 쓴다 → 프롬프트와 NONE 규칙의 효과가 함께 들어 있다."]

    # 확장으로 통과하게 된 무관 질문
    flipped = [k for k in o_new["gate"] if kinds[k] and o_cur["gate"][k]["insufficient"] and not o_new["gate"][k]["insufficient"]]
    both = [k for k in o_new["gate"] if not o_cur["gate"][k]["insufficient"]]
    lines += ["", f"### 확장 때문에 새로 통과하게 된 무관 질문: {len(flipped)}개 (원래 통과 {len(both)}개)", ""]
    if flipped or both:
        lines += ["| 질문 | 종류 | 원 질문 점수 → 확장 후 점수 | 상태 | 확장 검색어 (ko / en) |", "|---|---|---|---|---|"]
        for k in sorted(flipped + both, key=lambda x: (x not in flipped, x)):
            if v2:
                ent = exp2.get(sha1(txt[k]), {"status": "?", "queries": [txt[k]]})
                ex = ["NONE(바로 보류)"] if expansion_abstains(ent) else ent["queries"][1:]
                flag = f" [{ent['status']}]"
            else:
                ex = exp.get(sha1(txt[k]), [txt[k]])[1:]
                flag = " ⚠거부 문구" if is_refusal_expansion(exp.get(sha1(txt[k]), [txt[k]])) else ""
            lines.append(f"| {txt[k]} | {'의학 유사' if kinds[k] == 'near' else '비의학'} | "
                         f"{o_cur['gate'][k]['top']:.3f} → {o_new['gate'][k]['top']:.3f} | "
                         f"{'확장으로 새로 통과' if k in flipped else '원래 통과'} | {' / '.join(ex)}{flag} |")
    dtop = [o_new["gate"][k]["top"] - o_cur["gate"][k]["top"] for k in o_new["gate"]]
    dtop_s = [sr[new]["gate"][k]["top"] - sr[cur]["gate"][k]["top"] for k in sr[new]["gate"]]
    lines += ["", f"확장이 올려 주는 최고 점수(확장 먼저 − 현재) 평균: 무관 질문 {np.mean(dtop):+.3f} "
              f"(비의학 {np.mean([x for k, x in zip(o_new['gate'], dtop) if kinds[k] == 'nonmed']):+.3f}, "
              f"의학 유사 {np.mean([x for k, x in zip(o_new['gate'], dtop) if kinds[k] == 'near']):+.3f}), "
              f"구어체 {np.mean(dtop_s):+.3f}"]

    # 확인용 세트(holdout): 프롬프트를 이 세트를 보고 고치지 않았는지 잠금 해시로 확인하고, 기존 40개와 따로 집계
    if v2 and HOLDOUT_PATH.exists() and _run_path("holdout", new).exists() and _run_path("holdout", "hybrid_morph").exists():
        hd = _read_json(HOLDOUT_PATH)
        hit = {f"h:{x['id']}": x for x in hd["items"]}
        h_cur, h_new = _read_json(_run_path("holdout", "hybrid_morph")), _read_json(_run_path("holdout", new))
        lock, cur_hash = hd.get("prompt_sha1", ""), sha1(_none_prompt_text())
        used = {exp2[sha1(x["text"])].get("prompt") for x in hd["items"] if sha1(x["text"]) in exp2} - {None}
        locked_ok = lock[:12] == cur_hash[:12] and used <= {cur_hash[:12]}
        lines += ["", f"### 확인용 세트 (holdout {len(hit)}개) — 기존 {len(off_items)}개와 따로 집계", "",
                  f"- 프롬프트 잠금: 잠금 해시 {lock[:12]} / 현재 {cur_hash[:12]} / 확인용 질의 확장에 쓴 프롬프트 {sorted(used)} → "
                  + ("**일치 (이 세트를 보고 프롬프트를 고치지 않음)**" if locked_ok else "**⚠ 불일치: 프롬프트가 잠금 이후 바뀜 — 이 세트의 결과는 확인용으로 쓸 수 없음**"), "",
                  "| 묶음 | 질의 수 | 현재 순서: 통과 | NONE 구성: 바로 보류(NONE) | NONE 구성: 점수 보류 | NONE 구성: 통과 |", "|---|---|---|---|---|---|"]

        def hrow(name, keys):
            n_cur = sum(not h_cur["gate"][k]["insufficient"] for k in keys)
            n_none = sum(bool(h_new["gate"][k].get("none")) for k in keys)
            n_pass = sum(not h_new["gate"][k]["insufficient"] for k in keys)
            lines.append(f"| {name} | {len(keys)} | {n_cur} | {n_none} | {len(keys) - n_none - n_pass} | {n_pass} |")

        k_none = [k for k in hit if hit[k]["label"] == "none"]
        k_health = [k for k in hit if hit[k]["label"] == "health"]
        hrow("none (보류돼야 함 — 통과·점수 보류가 아니라 NONE으로 걸러질수록 좋음)", k_none)
        hrow("none, 기존 세트·프롬프트 범주와 겹치는 5개 제외", [k for k in k_none if "overlap" not in hit[k]])
        hrow("**health (답해야 함 — NONE은 0이어야 함, 통과가 많을수록 좋음)**", k_health)
        bad = ([("none인데 통과", k) for k in k_none if not h_new["gate"][k]["insufficient"]]
               + [("health인데 NONE으로 보류", k) for k in k_health if h_new["gate"][k].get("none")]
               + [("health인데 점수 보류", k) for k in k_health
                  if h_new["gate"][k]["insufficient"] and not h_new["gate"][k].get("none")])
        if bad:
            lines += ["", "잘못된 판정 목록:", "", "| 판정 | 질문 | 점수 | 확장 결과 |", "|---|---|---|---|"]
            for why, k in bad:
                ent = exp2.get(sha1(hit[k]["text"]), {"status": "?", "queries": [""], "raw": ""})
                ex = "NONE" if expansion_abstains(ent) else " / ".join(ent["queries"][1:])
                lines.append(f"| {why} | {hit[k]['text']} | {h_new['gate'][k]['top']:.3f} | {ex} [{ent['status']}] |")
        lines += ["", "overlap 표시가 있는 5개: " + "; ".join(f"{hit[k]['text'][:16]}… ({hit[k]['overlap']})"
                                                         for k in k_none if "overlap" in hit[k])]
    text = "\n".join(lines)
    print(text)
    out_name = "report_order.md" if new == EXPAND_FIRST else f"report_order_{new}.md"
    (OUT_DIR / out_name).write_text(text + "\n", encoding="utf-8")
    _log(f"저장: {OUT_DIR / out_name}")


def cmd_export_csv(a):
    items = {k: rec for k, _, rec in load_split(a.split, a.qa_dir)}
    model = a.model or _default_model()
    runs = load_runs("quality")
    texts = {}
    for r in runs.values():
        texts.update(r["texts"])
    by_qh = {sha1(rec["question"]): (k, rec) for k, rec in items.items()}
    rows = {0: [], 1: [], 2: []}
    with open(_judge_cache_path(model), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["qh"] in by_qh and d["h"] in texts:
                rows[int(d["g"])].append(d)
    rng = random.Random(SEED)
    picked = []
    for g in (2, 1, 0):
        rng.shuffle(rows[g])
        picked += rows[g][: -(-a.n // 3)]
    picked = picked[: a.n]
    rng.shuffle(picked)  # 등급 순서가 드러나지 않게
    path = OUT_DIR / f"human_check_{a.split}.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["no", "qkey", "question", "gold_answer", "chunk_text", "llm_grade", "human_grade(0/1/2)", "memo"])
        for n, d in enumerate(picked, 1):
            k, rec = by_qh[d["qh"]]
            w.writerow([n, k, rec["question"], rec["answer"], texts[d["h"]], d["g"], "", ""])
    _log(f"{len(picked)}건 → {path}  (human_grade 를 채운 뒤 일치율 확인)")


# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description="AH-PoC 검색 평가 하네스")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, qa=True, model=True):
        if qa:
            sp.add_argument("--qa-dir", default=str(ROOT.parent / "scps" / "validation_qa"))
        if model:
            sp.add_argument("--model", default=None, help="Gemini 모델 (기본: GEMINI_MODEL / generate.MODEL)")

    s = sub.add_parser("sample"); common(s, model=False)
    s.add_argument("--n", type=int, default=300); s.add_argument("--n-dev", type=int, default=100)
    s.add_argument("--seed", type=int, default=SEED)

    s = sub.add_parser("stability-gen"); common(s, qa=False)
    s.add_argument("--n", type=int, default=40); s.add_argument("--sleep", type=float, default=4)
    s.add_argument("--force", action="store_true")

    s = sub.add_parser("run"); common(s)
    s.add_argument("--data-dir", required=True); s.add_argument("--bm25-cache", default=None)
    s.add_argument("--set", default="quality", help="quality | stability | quality,stability")
    s.add_argument("--configs", default="dense,bm25,hybrid")
    s.add_argument("--sleep", type=float, default=4); s.add_argument("--force", action="store_true")
    s.add_argument("--replay-queries", default=None,
                   help="gen_* 구성: 이 구성의 run에 저장된 Gemini 확장 검색어를 재사용 (Gemini 호출 없음)")
    s.add_argument("--min-score", type=float, default=None,
                   help="보류 임계값 (기본: 서비스 generate.MIN_SCORE. 2026-11-30 이전 run 과 맞추려면 0.60 을 명시)")

    s = sub.add_parser("judge"); common(s)
    s.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    s.add_argument("--configs", default=None, help="풀에 넣을 구성 (기본: 저장된 전부)")
    s.add_argument("--sleep", type=float, default=4)
    s.add_argument("--plan", action="store_true", help="필요한 Gemini 호출 수만 세고 종료")
    s.add_argument("--max-calls", type=int, default=0, help="Gemini 호출 예산 (0 = 제한 없음)")

    s = sub.add_parser("report"); common(s)
    s.add_argument("--set", choices=["quality", "stability"], default="quality")
    s.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    s.add_argument("--configs", default=None); s.add_argument("--ref", default="hybrid")

    s = sub.add_parser("export-csv"); common(s)
    s.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    s.add_argument("--n", type=int, default=40)

    s = sub.add_parser("gate-diag"); common(s, qa=False)
    s.add_argument("--data-dir", required=True)
    s.add_argument("--configs", default="dense,gen_retrieve_morph", help="실제 검색 보류 비교용 구성")
    s.add_argument("--fixed-from", default="gen_retrieve_morph", help="고정 청크를 가져올 구성 (기준문 top-5)")
    s.add_argument("--sweep", type=float, nargs="+", default=[0.50, 0.55, 0.58, 0.60, 0.62, 0.65])
    s.add_argument("--no-llm", action="store_true", help="점수 보류만 (Gemini 호출 없음)")
    s.add_argument("--min-score", type=float, default=None, help="보류 임계값 (기본: 서비스 generate.MIN_SCORE)")
    s.add_argument("--exclude", default="", help="제외할 그룹 id 목록 (안정성셋은 2026-11-30 사람 검토로 정보 추가 변형을 고쳐서 기본은 제외 없음)")
    s.add_argument("--sleep", type=float, default=2)

    s = sub.add_parser("gate-eval"); common(s)
    s.add_argument("--data-dir", required=True)
    s.add_argument("--rr-max-len", type=int, default=512)
    s.add_argument("--exclude", default="")
    s.add_argument("--no-llm", action="store_true", help="확장 검색어 생성(Gemini)을 건너뜀. 2단계 판정은 항상 공용 캐시만 읽음")
    s.add_argument("--sleep", type=float, default=2)

    s = sub.add_parser("route-check"); common(s)
    s.add_argument("--plan", action="store_true", help="필요한 Gemini 호출 수만 세고 종료")
    s.add_argument("--sleep", type=float, default=4)

    s = sub.add_parser("resume-v2"); common(s)
    s.add_argument("--data-dir", default=str(ROOT.parent / "scps"))
    s.add_argument("--bm25-cache", default=str(ROOT.parent / "scps" / "bm25_index"), help="형태소 BM25 캐시 (_k1v 는 자동으로 붙는다)")

    s = sub.add_parser("resume"); common(s)
    s.add_argument("--data-dir", default=str(ROOT.parent / "scps"))

    s = sub.add_parser("report-order"); common(s)
    s.add_argument("--current", default="gen_retrieve_morph")
    s.add_argument("--new", default=EXPAND_FIRST)

    s = sub.add_parser("judge-agreement"); common(s, qa=False, model=False)

    s = sub.add_parser("mark-gold"); common(s, qa=False, model=False)
    s.add_argument("qkey"); s.add_argument("--reason", required=True)

    s = sub.add_parser("export-cross"); common(s)
    s.add_argument("--n", type=int, default=40)
    s.add_argument("--gemini-only", type=int, default=24, help="Gemini 구성에서만 나온 청크 수 (n의 절반 이상)")

    s = sub.add_parser("expand-gen"); common(s)
    s.add_argument("--prompt", choices=["svc", "v2"], default="svc",
                   help="svc(기본): 지금 서비스 generate.SYS_QUERY(NONE 규칙 포함) + 서비스 파서, "
                        "v2: 평가 전용 수정안 SYS_QUERY_V2. 각각 프롬프트 해시가 붙은 별도 캐시")
    s.add_argument("--plan", action="store_true", help="필요한 Gemini 호출 수만 세고 종료")
    s.add_argument("--budget", type=int, default=0, help="Gemini 호출 예산 (0 = 제한 없음)")
    s.add_argument("--sleep", type=float, default=4)

    s = sub.add_parser("gate-llm"); common(s)
    s.add_argument("--data-dir", required=True)
    s.add_argument("--plan", action="store_true", help="필요한 Gemini 호출 수만 세고 종료")
    s.add_argument("--budget", type=int, default=0, help="Gemini 호출 예산 (0 = 제한 없음)")
    s.add_argument("--no-noise", action="store_true", help="같은 입력 2회 호출(노이즈) 제외")
    s.add_argument("--sleep", type=float, default=4)

    a = p.parse_args(argv)
    {"sample": cmd_sample, "stability-gen": cmd_stability_gen, "run": cmd_run, "judge": cmd_judge,
     "report": cmd_report, "export-csv": cmd_export_csv, "gate-diag": cmd_gate_diag,
     "gate-eval": cmd_gate_eval, "expand-gen": cmd_expand_gen, "gate-llm": cmd_gate_llm,
     "judge-agreement": cmd_judge_agreement, "mark-gold": cmd_mark_gold, "export-cross": cmd_export_cross,
     "report-order": cmd_report_order, "resume": cmd_resume, "route-check": cmd_route_check,
     "resume-v2": cmd_resume_v2}[a.cmd](a)


if __name__ == "__main__":
    main()
