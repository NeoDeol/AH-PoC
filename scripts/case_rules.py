"""증례(T3) 규칙 판정 — 학술지 문서의 앞부분(첫 청크)만 본다.

  rule_label(head) → ("case" | "not_case" | "ambiguous", 근거 문자열)

청크 본문은 원문 그대로가 아니라 요약·재서술된 한국어 글이다 (제목 필드 없음).
  - 증례 보고는 보통 "48세 여성이 … 내원했습니다", "…사례를 보고합니다", "1예를 보고"로 시작한다.
  - 연구 설계 표현(증례 대조, case-control, case series, 후향적, N명의 환자, 대상으로 …)은 증례가 아니다.
  지침·권고 언급만 있고 환자 1명 서술(나이+성별)이 있으면 애매로 넘긴다.
확실한 것만 규칙으로 정하고, 나머지(ambiguous)는 Gemini가 판정한다 (scripts/make_case_labels.py).
"""

import re

HEAD_CHARS = 600  # 규칙이 보는 앞부분 길이
LATE_CHARS = 1200  # 앞부분에 단서가 없을 때 한 번 더 보는 길이 (배경 설명이 긴 증례 보고)

# 증례 단서 (강): 첫머리의 환자 서술, 보고 표현
OPEN_PATIENT = re.compile(
    r"^\s*(?:\d\.\s*)?(?:[가-힣]{1,4}\s+)?"  # "1. " / "전남대병원 " 같은 짧은 머리말
    r"\d{1,3}\s*(?:세|개월|일)\s*(?:\d{1,2}\s*개월\s*)?(?:된\s*)?(?:의\s*)?"  # "3세 9개월 된 남자아이" (1-3 품질 점검에서 놓침)
    r"(?:남성|여성|남자|여자|남아|여아|환아|신생아|소년|소녀|남|여|임산부|산모)"
)
REPORT = re.compile(
    r"(?:증례|사례|예)를\s*(?:\S+\s*){0,2}보고|\d+\s*예(?:를|가|에)?\s*(?:보고|경험)|"
    r"증례\s*보고|사례\s*보고|case\s+report|a\s+case\s+of|we\s+(?:report|present|describe)\s+(?:a|an|two|three)\b|"
    r"(?:치험|경험)\s*(?:\d+\s*)?예"
)
# 증례 단서 (약): 문서 어딘가에 환자 1명 서술이 있음 (종설 속 증례 언급일 수도 있다)
WEAK = re.compile(
    r"증례|사례|\d+\s*예\b|\d{1,3}\s*세\s*(?:남|여)|환자는|환자가|내원하였|내원했|case|"
    r"\d{1,3}\s*(?:세|개월)\s*(?:\d{1,2}\s*개월\s*)?(?:된\s*)?(?:남자\s*아이|여자\s*아이|남아|여아|환아|아이)",
    re.I,
)
# 연구 설계·종설 단서 (증례 아님)
DESIGN = re.compile(
    r"증례\s*-?\s*대조|환자\s*-?\s*대조|case[\s-]*control|case\s*series|증례\s*(?:시리즈|군)|"
    r"후향적|전향적|코호트|무작위|메타\s*분석|체계적\s*(?:문헌)?\s*고찰|"
    r"\d[\d,]*\s*명(?:의|을|이|에서)?\s*(?:환자|대상|소아|성인|참여자)|"
    r"\d[\d,]*\s*명을\s*대상|대상으로\s*(?:한|하여|분석|조사|시행)|연구\s*대상|"
    r"\d[\d,]*\s*(?:예|건)(?:의|을)\s*(?:분석|대상)",
    re.I,
)
# 지침·권고 언급: 종설에도, 증례 보고의 배경 설명에도 나온다 ("치료 가이드라인은 아직 확립되지 않았다").
# 환자 1명 서술(나이+성별/아이)이 같이 있으면 애매로 넘긴다 (1-3 품질 점검에서 증례를 '아님'으로 놓친 유형).
GUIDE = re.compile(r"가이드라인|지침|권고")
AGE_PATIENT = re.compile(
    r"\d{1,3}\s*(?:세|개월)\s*(?:\d{1,2}\s*개월\s*)?(?:된\s*)?(?:의\s*)?"
    r"(?:남성|여성|남자|여자|남아|여아|환아|아이|소년|소녀|남|여|임산부|산모)"
)


# 남의 보고를 인용하는 문장 ("1972년 Hill 등이 … 사례를 보고한 이후") — 이 문서의 증례 보고가 아니다 (1-3 재점검에서 찾은 오판)
CITED = re.compile(r"\d{4}\s*년|[A-Za-z가-힣]+\s*등(?:이|은|에\s*의해)|이전에|과거에|국내외에서|문헌에서")


def _own_report(h):
    """REPORT 표현 가운데 인용이 아닌 첫 번째 것 (앞 40자 안에 연도·'○○ 등이'가 있으면 인용으로 본다)."""
    for m in REPORT.finditer(h):
        if not CITED.search(h[max(0, m.start() - 40):m.start()]):
            return m
    return None


LATE_CUE = re.compile(r"(?:본|이번|이)\s*증례|증례\s*\d")


def rule_label(head):
    full = (head or "")[:LATE_CHARS]
    h = full[:HEAD_CHARS]
    first = h[:200]
    strong = OPEN_PATIENT.search(first) or _own_report(h)
    design = DESIGN.search(h) or GUIDE.search(h)
    if strong and not design:
        return "case", ("open_patient" if OPEN_PATIENT.search(first) else "report:" + _own_report(h).group(0))
    if strong and design:
        return "ambiguous", f"strong+design:{design.group(0)}"
    if not WEAK.search(h):
        # 1-3 품질 점검: 배경 설명이 600자를 넘는 증례 보고가 '단서 없음'으로 빠졌다 → 1,200자 안에 단서가 있으면 애매로
        late = REPORT.search(full) or AGE_PATIENT.search(full) or LATE_CUE.search(full)
        if late:
            return "ambiguous", "late_cue:" + late.group(0)
        return "not_case", "no_cue"
    study = DESIGN.search(h)
    if study:
        return "not_case", f"design:{study.group(0)}"
    if design and not AGE_PATIENT.search(h):
        return "not_case", f"guide:{design.group(0)}"
    if design:
        return "ambiguous", f"guide+patient:{design.group(0)}"
    return "ambiguous", "weak:" + WEAK.search(h).group(0)
