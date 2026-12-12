"""지역 선택 목록(frontend/src/regions.json)의 시·도/시·군·구가 국립중앙의료원 병·의원 API에서 검색되는지 확인한다.

  python scripts/check_regions.py      # NMC_API_KEY 필요. 시·군·구마다 1회 호출 (약 230회). Gemini 호출 없음

결과가 0건인 지역은 이름이 API 표기와 다를 가능성이 높다 (행정구역 개편 등).
"""
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend import hospital as h  # noqa: E402


def total(q0, q1=None):
    params = {"serviceKey": h.SERVICE_KEY, "numOfRows": 1, "pageNo": 1, "_type": "xml", "Q0": q0}
    if q1:
        params["Q1"] = q1
    r = requests.get(h.BASE_URL, params=params, timeout=15)
    root = ET.fromstring(r.content)
    return int(root.findtext(".//totalCount") or 0)


def main():
    data = json.loads((ROOT / "frontend/src/regions.json").read_text(encoding="utf-8"))
    zero = []
    n = 0
    for s in data["regions"]:
        targets = [(s["ko"], g["ko"]) for g in s["sigungu"]] or [(s["ko"], None)]
        for q0, q1 in targets:
            n += 1
            c = total(q0, q1)
            if c == 0:
                zero.append((q0, q1))
    print(f"확인 {n}곳, 0건 {len(zero)}곳")
    for z in zero:
        print("  0건:", z)
    return 1 if zero else 0


if __name__ == "__main__":
    sys.exit(main())
