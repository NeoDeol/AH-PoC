"""(C) 근거 유형 분류: 청크의 src → T1~T7

사용:
    from backend.evidence import evidence_type, TYPE_LABEL
    t = evidence_type(chunk)          # "T4"
    TYPE_LABEL[t]                     # "가이드라인"

T2/T3(학술지 원저 vs 증례 보고)는 문서 단위 Gemini 판정 결과 파일(case_labels.json)이
있으면 그걸 쓰고, 없으면 T2로 둔다. → load_case_labels(path)
"""
import json
import os

TYPE_LABEL = {
    "T1": "체계적 문헌고찰",
    "T2": "학술지 원저",
    "T3": "증례 보고",
    "T4": "가이드라인",
    "T5": "교과서",
    "T6": "일반 의료정보",
    "T7": "위키",
}

# 국문 학술지: T2 기본, Gemini가 증례로 판정한 문서만 T3
# CPHO = Clinical Pediatric Hematology-Oncology (소아혈액종양 학술지, 샘플에 원저·증례 확인)
JOURNALS = {"KJM", "KJG", "KSEM", "PEMJ", "CPHO"}

# src 50종 전체 (2026-11-28 chunks.jsonl.gz 기준). 학술지 4종은 JOURNALS에서 처리
SRC_TYPE = {
    # T1 체계적 문헌고찰
    "Cochrane Library": "T1",

    # T4 가이드라인 (WHO, Medscape, 국내 학회·기관)
    "who": "T4",
    "Medscape": "T4",
    "대한의학회": "T4",
    "guide_kr": "T4",                 # 확인: 권고 등급·권고안 본문 (11-28)
    "보건복지부_국립암센터": "T4",      # 확인: 진료 가이드라인 (참고문헌 부분 다수) (11-28)
    "안과학회": "T4",
    "비뇨의학회": "T4",
    "대한결핵및호흡기학회": "T4",
    "통증학회": "T4",
    "대한내과학회": "T4",
    "신경외과학회": "T4",
    "대한간학회": "T4",
    "대한천식알레르기학회": "T4",
    "대한신장학회": "T4",
    "대한응급의학회": "T4",
    "대한감염학회": "T4",
    "대한간암학회": "T4",
    "대한심장학회": "T4",
    "대한지질동맥경화학회": "T4",
    "중환자의학회": "T4",
    "대한췌장담도학회": "T4",
    "대한갑상선학회": "T4",
    "대한상부위장관헬리코박터": "T4",
    "대한종양내과학회": "T4",
    "대한장연구학회": "T4",
    "대한골대사학회": "T4",
    "대한위암학회": "T4",
    "대한당뇨병학회": "T4",
    "대한소화기학회": "T4",
    "소아마취학회": "T4",
    "대한류마티스학회": "T4",

    # T5 교과서
    "Harrison-21": "T5",
    "Campbell": "T5",
    "성균관대학교 의과대학 학생강의록": "T5",   # 강의록 → 교과서에 가장 가까움
    "ICL": "T5",                      # 확인: 정형외과 교육 강의 (11-28)
    "영상의학회": "T5",               # 확인: 영상 소견 교육 자료, 가이드라인 아님 (11-28)
    "docx(미상)": "T5",               # 잠정: 영문 샘플이 생화학 교과서. 국문(99%) 샘플 미확인

    # T6 일반 의료정보
    "medlineplus": "T6",
    "cdc": "T6",
    "ADA": "T6",
    "nedrug": "T6",
    "세브란스병원": "T6",
    "서울대학교병원": "T6",

    # T7 위키
    "wikidoc": "T7",
}

DEFAULT_TYPE = "T6"   # 목록에 없는 새 src

_case_labels = {}     # {"ds/c_id": True(증례) | False}


def _norm_key(key):
    """'esstl/33941_2' → 'esstl/33941'
    학술지 c_id 끝번호(_1, _2, _3)는 같은 문서의 조각이라 보고 판정을 공유한다.
    (11-28 기준 _1: 6,633 / _2: 71 / _3: 1)"""
    base, sep, n = key.rpartition("_")
    return base if sep and n.isdigit() else key


def _doc_key(chunk):
    return _norm_key(f"{chunk.get('ds')}/{chunk.get('c_id')}")


def load_case_labels(path):
    """Gemini 증례 판정 결과 로드 ({"ds/c_id": bool}). 파일이 없으면 학술지는 모두 T2.
    한 문서의 조각 중 하나라도 증례면 증례로 본다."""
    global _case_labels
    _case_labels = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for k, v in json.load(f).items():
                nk = _norm_key(k)
                _case_labels[nk] = _case_labels.get(nk, False) or bool(v)
    return len(_case_labels)


def evidence_type(chunk):
    """chunk: {"src", "ds", "c_id", ...} → "T1"~"T7" """
    src = chunk.get("src", "")
    if src in JOURNALS:
        return "T3" if _case_labels.get(_doc_key(chunk)) else "T2"
    return SRC_TYPE.get(src, DEFAULT_TYPE)


def evidence_label(chunk):
    t = evidence_type(chunk)
    return t, TYPE_LABEL[t]


def attach_evidence(sources):
    """generate.answer()의 sources 각 항목에 유형을 붙인다 (제자리 수정 + 반환).
    추가 필드: evidence_type ("T4"), evidence_label ("가이드라인")"""
    for s in sources or []:
        s["evidence_type"], s["evidence_label"] = evidence_label(s)
    return sources
