"""평가 결과 파일에 남길 실행 조건 (2026-12-12 최종 평가).

    from scripts import run_conditions
    cond = run_conditions.collect(generate, search=search)   # dict
    md = run_conditions.markdown(cond)                        # 결과 .md 머리에 붙일 표

기록 항목: 실행 시각, 주요 파일 해시(generate.py, search.py, factcheck.py, backend/emergency.py, backend/emergency_i18n.py),
프롬프트 해시(generate의 SYS_* 문자열 전체), 생성 모델명, BM25 인덱스 경로, 증례 라벨 사용 여부(문서 수·증례 수),
질의 확장 캐시(EXPAND_CACHE_TTL), CASE_AWARE. API 키 등 비밀 값은 넣지 않는다.
데이터 경로는 AHPOC_DATA_DIR 기준 상대 표기로 남긴다 (저장소 문서에 절대경로를 적지 않게).
"""

import hashlib
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HASH_FILES = ("generate.py", "search.py", "factcheck.py", "allergy.py", "backend/emergency.py", "backend/emergency_i18n.py")
PROMPT_NAMES = ("SYS_RAG", "SYS_CASE_RULE", "SYS_LAB_RULE", "SYS_EMERGENCY_RULE", "SYS_LANG_RULE", "SYS_LLM", "SYS_QUERY",
                "SYS_ROUTE", "SYS_ROUTE_LANG", "SYS_MCQ")


def sha12(data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()[:12]


def file_hashes():
    """줄바꿈(CRLF/LF) 차이로 해시가 달라지지 않게 LF로 맞춘 뒤 계산한다."""
    out = {}
    for rel in HASH_FILES:
        p = ROOT / rel
        out[rel] = sha12(p.read_bytes().replace(b"\r\n", b"\n")) if p.exists() else "없음"
    return out


def prompt_hash(generate):
    parts = [f"{n}={getattr(generate, n, '')}" for n in PROMPT_NAMES]
    return sha12("\n".join(parts))


def bm25_path(search=None):
    """search.load()가 실제로 쓴 BM25 경로 (AHPOC_DATA_DIR 기준 상대 표기)."""
    p = None
    if search is not None and getattr(search, "_bm25", "unknown") is None:
        return "사용 안 함 (search._bm25 없음)"
    d = os.environ.get("AHPOC_DATA_DIR", "")
    if not p and d:
        k1v = Path(d) / "bm25_index_k1v"
        p = str(k1v) if k1v.exists() else None
    if not p:
        return "없음"
    try:
        return "$AHPOC_DATA_DIR/" + Path(p).resolve().relative_to(Path(d).resolve()).as_posix()
    except (ValueError, OSError):
        return Path(p).name


def collect(generate, search=None, extra=None):
    from backend import evidence as ev

    n_docs, n_case = ev.case_label_count()
    cond = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "files": file_hashes(),
        "prompt_hash": prompt_hash(generate),
        "model": getattr(generate, "MODEL", None),
        "bm25": bm25_path(search),
        "case_labels": {"used": n_docs > 0, "docs": n_docs, "case": n_case},
        "expand_cache_ttl": getattr(generate, "EXPAND_CACHE_TTL", None),
        "case_aware": getattr(generate, "CASE_AWARE", None),
        "min_score": getattr(generate, "MIN_SCORE", None),
    }
    if extra:
        cond.update(extra)
    return cond


def markdown(cond):
    rows = [
        ("실행 시각", cond["time"]),
        ("파일 해시 (sha256 앞 12자, LF 기준)", ", ".join(f"`{k}` {v}" for k, v in cond["files"].items())),
        ("프롬프트 해시 (SYS_* 전체)", cond["prompt_hash"]),
        ("생성 모델", cond["model"]),
        ("BM25 인덱스", cond["bm25"]),
        ("증례 라벨", (f"사용 (문서 {cond['case_labels']['docs']:,}건, 증례 {cond['case_labels']['case']:,}건)"
                    if cond["case_labels"]["used"] else "미사용 (학술지 근거는 모두 학술지 원저로 표시)")),
        ("질의 확장 캐시 (EXPAND_CACHE_TTL)", f"{cond['expand_cache_ttl']} (0 = 끔)"),
        ("CASE_AWARE (근거 유형 표시·증례 규칙)", cond["case_aware"]),
        ("MIN_SCORE", cond["min_score"]),
    ]
    for k, v in cond.items():
        if k not in ("time", "files", "prompt_hash", "model", "bm25", "case_labels", "expand_cache_ttl",
                     "case_aware", "min_score"):
            rows.append((k, v))
    return "\n".join(["| 실행 조건 | 값 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows])


def ensure_cache_off(generate, log=print):
    """질의 확장 캐시를 끄고 꺼졌는지 확인해 로그를 남긴다."""
    generate.EXPAND_CACHE_TTL = 0
    getattr(generate, "_expand_cache", {}).clear()
    assert generate.EXPAND_CACHE_TTL == 0
    log(f"[확인] generate.EXPAND_CACHE_TTL = {generate.EXPAND_CACHE_TTL} (질의 확장 캐시 꺼짐), "
        f"캐시 항목 {len(getattr(generate, '_expand_cache', {}))}개")


def load_case_labels(log=print):
    """AHPOC_DATA_DIR/case_labels.json을 읽는다 (app.init와 같은 규칙). 없으면 경고만."""
    from backend import evidence as ev

    path = ev.default_case_labels_path()
    ev.load_case_labels(path)
    n_docs, n_case = ev.case_label_count()
    log(f"[확인] 증례 라벨 {n_docs:,}건 로드 (증례 {n_case:,}건)" if n_docs else "[경고] 증례 라벨 없음 → 학술지 근거는 모두 비증례")
    return n_docs
