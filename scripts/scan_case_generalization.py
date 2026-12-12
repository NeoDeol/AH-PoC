"""기존 답변 결과에서 '증례(T3) 근거만으로 일반화한 문장'이 있는지 찾는다 (보고용, 생성 프롬프트는 바꾸지 않음).

  python scripts/scan_case_generalization.py [answers.jsonl ...]   # 기본: eval/out/faith_n30/answers.jsonl

증례 판정:
  1) case_labels.json(AHPOC_CASE_LABELS 또는 $AHPOC_DATA_DIR/case_labels.json)이 있으면 backend.evidence 판정을 쓴다.
  2) 없으면 학술지(KJM·KJG·KSEM·PEMJ·CPHO) 청크 가운데 본문에 증례 단서가 있는 것을 '증례 의심'으로 본다 (추정).
     저장된 결과에는 ds가 없어 case_labels의 키(ds/c_id)를 정확히 맞출 수 없으므로 esstl로 가정한다.
출력: 화면에는 qid·근거 번호·c_id·청크 앞 40자·해당 답변 문장만. 전체 결과는 $AHPOC_DATA_DIR/derived/feature/ 아래 JSON.
"""
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import evidence as ev  # noqa: E402

CASE_CUE = re.compile(
    r"증례|사례를\s*보고|환자\s*\d|\d+\s*세\s*(남|여)|(남|여)자?\s*환자가|case\s*report|we\s*(report|present|describe)\s+(a|an|two|three)|"
    r"\d+-year-old|year-old\s*(man|woman|boy|girl|male|female)",
    re.I,
)
SENT_SPLIT = re.compile(r"(?<=[.!?。])\s+|\n+")
CITE = re.compile(r"\[(\d+)\]")


def main():
    files = sys.argv[1:] or [str(ROOT / "eval/out/faith_n30/answers.jsonl")]
    data_dir = os.environ.get("AHPOC_DATA_DIR")
    labels = os.environ.get("AHPOC_CASE_LABELS") or (data_dir and os.path.join(data_dir, "case_labels.json"))
    n_labels = ev.load_case_labels(labels) if labels and os.path.exists(labels) else 0
    mode = "case_labels" if n_labels else "heuristic"
    print(f"증례 판정 방식: {mode} (case_labels {n_labels}건)")
    out = []
    n_ans = n_journal = 0
    for f in files:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("insufficient"):
                continue
            n_ans += 1
            case_nums = set()
            info = {}
            for s in r.get("sources") or []:
                if not s.get("cited"):
                    continue
                if mode == "case_labels":
                    is_case = ev.evidence_type({"src": s["src"], "ds": s.get("ds", "esstl"), "c_id": s.get("c_id")}) == "T3"
                else:
                    is_case = s["src"] in ev.JOURNALS and bool(CASE_CUE.search(s.get("text") or ""))
                if s["src"] in ev.JOURNALS:
                    n_journal += 1
                if is_case:
                    case_nums.add(s["num"])
                    info[s["num"]] = {"c_id": s.get("c_id"), "src": s["src"], "head": (s.get("text") or "")[:40]}
            if not case_nums:
                continue
            for sent in SENT_SPLIT.split(r.get("answer") or ""):
                nums = {int(n) for n in CITE.findall(sent)}
                if nums and nums <= case_nums:
                    out.append({"file": Path(f).name, "qid": r.get("qid"), "question": r.get("question"),
                                "case_nums": sorted(nums), "sources": {n: info[n] for n in sorted(nums)},
                                "sentence": sent.strip()})
    print(f"답변 {n_ans}건, 인용된 학술지 근거 {n_journal}개, 증례 근거만 인용한 문장 {len(out)}개")
    for o in out:
        srcs = "; ".join(f"[{n}] {v['src']} {v['c_id']} '{v['head'][:30]}…'" for n, v in o["sources"].items())
        print(f"- {o['qid']} | {o['question']}\n    근거: {srcs}\n    문장: {o['sentence'][:160]}")
    if data_dir:
        d = Path(data_dir) / "derived" / "feature"
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"case_generalization_{datetime.now():%Y%m%d_%H%M%S}.json"
        p.write_text(json.dumps({"mode": mode, "rows": out}, ensure_ascii=False, indent=1), encoding="utf-8")
        print("저장:", p)


if __name__ == "__main__":
    main()
