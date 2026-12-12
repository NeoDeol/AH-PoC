"""로컬(내 PC) 실행 공용 설정: 데이터 경로는 환경변수 AHPOC_DATA_DIR 로만 받는다.

- 저장소 안의 코드·설정 파일에는 데이터 절대경로를 쓰지 않는다 (.env 도 저장소 안이므로 쓰지 않는다).
- 데이터에서 만든 파생 파일(점검 원자료, 캐시, 샘플 인덱스 등)은 저장소 밖 {AHPOC_DATA_DIR}/derived/ 에 둔다.

PowerShell (저장소 루트에서):
    $env:AHPOC_DATA_DIR = (Resolve-Path ..\\data).Path
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENV_NAME = "AHPOC_DATA_DIR"
REQUIRED = ("emb.npy", "chunks.jsonl.gz")


def data_dir():
    """AHPOC_DATA_DIR → Path. 설정이 없거나 필수 파일이 없으면 바로 멈춘다 (Drive 등 다른 곳을 찾지 않는다)."""
    v = os.environ.get(ENV_NAME, "").strip()
    if not v:
        raise SystemExit(
            f"{ENV_NAME} 환경변수가 없습니다. 예) PowerShell: $env:{ENV_NAME} = (Resolve-Path ..\\data).Path"
        )
    p = Path(v).resolve()
    missing = [n for n in REQUIRED if not (p / n).exists()]
    if missing:
        raise SystemExit(f"{ENV_NAME}={p} 에 필수 파일이 없습니다: {', '.join(missing)}")
    if _inside_repo(p):
        raise SystemExit(f"{ENV_NAME}가 저장소 폴더 안을 가리킵니다 ({p}). 데이터는 저장소 밖에 두세요.")
    return p


def derived_dir(sub=None):
    """{AHPOC_DATA_DIR}/derived[/sub] (없으면 만든다). 저장소 안이면 멈춘다.
    AHPOC_DERIVED_DIR 가 있으면 그 폴더를 쓴다 (다른 데이터 사본을 읽기 전용으로 비교할 때)."""
    override = os.environ.get("AHPOC_DERIVED_DIR", "").strip()
    p = Path(override).resolve() if override else data_dir() / "derived"
    if _inside_repo(p):
        raise SystemExit(f"파생 파일 폴더가 저장소 안입니다 ({p}).")
    if sub:
        p = p / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def _inside_repo(p):
    try:
        Path(p).resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


def bm25_cache_base(d=None):
    """search.load(bm25_cache=...) 에 넘길 경로. search.py 가 형태소 토크나이저 버전(_k1v)을 붙이므로
    여기서는 접미사 없는 bm25_index 를 넘긴다 (Colab 노트북과 같은 규칙). bm25_index_k1v 를 직접 넘기면
    bm25_index_k1v_k1v 를 찾다가 수십 분 걸려 인덱스를 새로 만든다."""
    d = Path(d) if d else data_dir()
    return str(d / "bm25_index")


def load_search(use_bm25=True, device=None):
    """search.load() 를 로컬 설정으로 실행. GPU 가 없으면 CPU (BGE-M3 fp32)."""
    import search

    d = data_dir()
    k1v = d / "bm25_index_k1v"
    if use_bm25 and not (k1v / "params.index.json").exists():
        raise SystemExit(
            f"{k1v} 가 없습니다. data 폴더의 bm25_index_k1v-*.zip 을 data 폴더 안에 풀어 주세요 "
            "(없으면 BM25 인덱스를 새로 만들게 되어 수십 분 걸립니다)."
        )
    search.load(str(d), bm25_cache=bm25_cache_base(d) if use_bm25 else None, device=device, use_bm25=use_bm25)
    return search


def rss_mb():
    """현재 프로세스 메모리 (MB). psutil 이 없으면 None."""
    try:
        import psutil

        return round(psutil.Process().memory_info().rss / 2**20)
    except Exception:
        return None
