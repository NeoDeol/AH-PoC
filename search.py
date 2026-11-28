"""
AH-PoC  A. 검색 모듈

하이브리드 검색: BGE-M3 Dense (FAISS fp16) + BM25 (bm25s) → RRF 결합

사용법 (Colab):
    import search
    search.load("/content/data")            # emb.npy, chunks.jsonl.gz 가 있는 폴더
    search.search("당뇨병 초기 증상은?", k=5)

반환 형식 (계획서 §6):
    [{"text", "src", "lang", "score", "c_id", ...}]
    - score : 질문과 청크의 코사인 유사도 (0~1). B 역할이 '근거 부족' 판단에 쓰는 값
    - rrf   : 하이브리드 순위 점수 (정렬 기준)
"""

import gc
import gzip
import json
import os
import time

import numpy as np

# ---------------------------------------------------------------------------
# 설정
# ---------------------------------------------------------------------------
MODEL_NAME = "BAAI/bge-m3"
DIM = 1024
MIN_CHARS = 50          # 이보다 짧은 청크("화", "1." 같은 조각)는 결과에서 제외
RRF_K = 60              # RRF 상수 (일반적인 기본값)
CANDIDATES = 50         # Dense / BM25 각각에서 가져올 후보 수
ADD_BATCH = 50_000      # 인덱스에 나눠 넣는 단위 (메모리 절약)

# ---------------------------------------------------------------------------
# 전역 상태 (load() 후 채워짐)
# ---------------------------------------------------------------------------
_index = None       # faiss 인덱스 (fp16)
_bm25 = None        # bm25s 인덱스
_model = None       # BGE-M3
_texts = None       # list[str]
_meta = None        # dict of np.array: c_id, src, lang, ds
_short = None       # np.bool_ 배열: 짧은 청크 여부


def _log(msg):
    print(f"[search] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 로드
# ---------------------------------------------------------------------------
def _load_chunks(path):
    texts, c_id, src, lang, ds = [], [], [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            if d["id"] != i:
                raise ValueError(f"chunks 순서가 어긋남: line {i}, id {d['id']}")
            texts.append(d["text"])
            c_id.append(d["c_id"])
            src.append(d["src"])
            lang.append(d["lang"])
            ds.append(d["ds"])
    meta = {
        # 반복되는 문자열은 category처럼 작은 배열로 보관해 메모리 절약
        "c_id": np.array(c_id, dtype=object),
        "src": np.array(src, dtype=object),
        "lang": np.array(lang, dtype=object),
        "ds": np.array(ds, dtype=object),
    }
    return texts, meta


def _build_faiss(emb_path):
    import faiss

    emb = np.load(emb_path, mmap_mode="r")   # 디스크에서 필요한 만큼만 읽음
    n, d = emb.shape
    if d != DIM:
        raise ValueError(f"임베딩 차원이 {d}임 (기대값 {DIM})")
    index = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_fp16,
                                       faiss.METRIC_INNER_PRODUCT)
    for s in range(0, n, ADD_BATCH):
        index.add(np.ascontiguousarray(emb[s:s + ADD_BATCH], dtype=np.float32))
    del emb
    gc.collect()
    return index


def _tokenize(texts, show_progress=False):
    import bm25s
    # 영어 불용어만 제거. 한국어는 어절 단위 (형태소 분석은 다음 단계 과제)
    return bm25s.tokenize(texts, stopwords="en", lower=True,
                          return_ids=False, show_progress=show_progress)


def _build_bm25(texts, cache_dir=None):
    import bm25s

    if cache_dir and os.path.exists(os.path.join(cache_dir, "params.index.json")):
        _log(f"BM25 캐시 불러오기: {cache_dir}")
        return bm25s.BM25.load(cache_dir)

    _log("BM25 인덱스 생성 (처음 1회, 수 분 소요)")
    # 문자열 대신 정수 id로 토큰화해야 메모리를 덜 씀 (56만 청크 기준 최대 3~4GB)
    tokens = bm25s.tokenize(texts, stopwords="en", lower=True,
                            return_ids=True, show_progress=True)
    retriever = bm25s.BM25()
    retriever.index(tokens, show_progress=True)
    del tokens
    gc.collect()
    if cache_dir:
        retriever.save(cache_dir)
        _log(f"BM25 캐시 저장: {cache_dir}")
    return retriever


def _load_model(device=None):
    import torch
    from sentence_transformers import SentenceTransformer

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    if device == "cuda":
        model.half()
    _log(f"BGE-M3 로드 ({device})")
    return model


def load(data_dir, bm25_cache=None, device=None, use_bm25=True):
    """
    data_dir   : emb.npy, chunks.jsonl.gz 가 있는 폴더
    bm25_cache : BM25 인덱스를 저장/불러올 폴더 (Drive 경로 권장, 두 번째부터 빠름)
    use_bm25   : False면 Dense 검색만 사용 (메모리 부족 시)
    """
    global _index, _bm25, _model, _texts, _meta, _short
    t0 = time.time()

    _texts, _meta = _load_chunks(os.path.join(data_dir, "chunks.jsonl.gz"))
    _short = np.array([len(t) < MIN_CHARS for t in _texts])
    _log(f"청크 {len(_texts):,}개 로드 ({time.time() - t0:.0f}초)")

    _index = _build_faiss(os.path.join(data_dir, "emb.npy"))
    if _index.ntotal != len(_texts):
        raise ValueError(f"임베딩 {_index.ntotal:,}개 ≠ 청크 {len(_texts):,}개")
    _log(f"FAISS 인덱스 {_index.ntotal:,}개 ({time.time() - t0:.0f}초)")

    _bm25 = _build_bm25(_texts, bm25_cache) if use_bm25 else None
    _model = _load_model(device)
    _log(f"준비 완료 ({time.time() - t0:.0f}초)")


# ---------------------------------------------------------------------------
# 검색
# ---------------------------------------------------------------------------
def _encode(question):
    v = _model.encode([question], normalize_embeddings=True,
                      convert_to_numpy=True)
    return v.astype(np.float32)


def _dense(qv, n):
    scores, ids = _index.search(qv, n)
    return [int(i) for i in ids[0] if i >= 0]


def _sparse(question, n):
    if _bm25 is None:
        return []
    q_tokens = _tokenize([question])
    # 질문의 단어가 모두 사전에 없으면 bm25s가 에러를 내므로 빈 결과로 처리
    vocab = _bm25.vocab_dict
    q_tokens = [[t for t in q_tokens[0] if t in vocab]]
    if not q_tokens[0]:
        return []
    ids, scores = _bm25.retrieve(q_tokens, k=n, show_progress=False)
    return [int(i) for i, s in zip(ids[0], scores[0]) if s > 0]


def _rrf(rank_lists):
    fused = {}
    for ranks in rank_lists:
        for r, i in enumerate(ranks):
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
    return sorted(fused.items(), key=lambda x: -x[1])


def search(question, k=5, mode="hybrid"):
    """
    mode: "hybrid" (기본) | "dense" | "bm25"
    """
    if _index is None:
        raise RuntimeError("먼저 search.load(data_dir)를 실행하세요")

    qv = _encode(question)
    lists = []
    if mode in ("hybrid", "dense"):
        lists.append(_dense(qv, CANDIDATES))
    if mode in ("hybrid", "bm25"):
        lists.append(_sparse(question, CANDIDATES))

    results = []
    for i, rrf in _rrf(lists):
        if _short[i]:
            continue
        cos = float(np.dot(_index.reconstruct(i), qv[0]))
        results.append({
            "text": _texts[i],
            "src": _meta["src"][i],
            "lang": _meta["lang"][i],
            "score": round(cos, 4),
            "c_id": _meta["c_id"][i],
            "ds": _meta["ds"][i],
            "id": i,
            "rrf": round(rrf, 5),
        })
        if len(results) == k:
            break
    return results


def show(question, k=5, mode="hybrid", width=150):
    """결과를 사람이 보기 좋게 출력 (테스트용)"""
    t = time.time()
    res = search(question, k=k, mode=mode)
    print(f"Q: {question}   [{mode}, {time.time() - t:.2f}초]")
    for n, r in enumerate(res, 1):
        body = r["text"].replace("\n", " ")[:width]
        print(f" {n}. ({r['score']:.3f}) [{r['src']}/{r['lang']}] {body}")
    print()
    return res
