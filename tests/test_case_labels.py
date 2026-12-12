"""증례 라벨(case_labels.json) 형식·경로·없을 때 동작, 규칙 판정 (마무리 작업 2026-12-12).
data 폴더 없이 돌아간다 (임시 파일과 짧은 가짜 문장만 쓴다)."""

import json
import logging
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from backend import evidence as ev  # noqa: E402
import case_rules as cr  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_labels():
    ev.load_case_labels(None)
    yield
    ev.load_case_labels(None)


def _chunk(c_id, src="KJM"):
    return {"src": src, "ds": "esstl", "c_id": c_id}


def test_new_format_dict_values(tmp_path):
    p = tmp_path / "case_labels.json"
    p.write_text(json.dumps({
        "esstl/100_1": {"case": True, "by": "rule"},
        "esstl/200_1": {"case": False, "by": "llm"},
        "esstl/300_1": {"case": False, "by": "llm_failed"},
    }), encoding="utf-8")
    assert ev.load_case_labels(str(p)) == 3
    assert ev.case_label_count() == (3, 1)
    assert ev.evidence_type(_chunk("100_1")) == "T3"
    assert ev.evidence_type(_chunk("100_2")) == "T3"  # 같은 문서의 다른 조각
    assert ev.evidence_type(_chunk("200_1")) == "T2"
    assert ev.evidence_type(_chunk("300_1")) == "T2"  # 판정 실패는 T2
    assert ev.evidence_type(_chunk("999_1")) == "T2"  # 라벨 없는 문서


def test_old_format_bool_values(tmp_path):
    p = tmp_path / "case_labels.json"
    p.write_text(json.dumps({"esstl/100_1": True, "esstl/200_1": False}), encoding="utf-8")
    ev.load_case_labels(str(p))
    assert ev.evidence_type(_chunk("100_1")) == "T3"
    assert ev.evidence_type(_chunk("200_1")) == "T2"


def test_missing_file_warns_and_all_t2(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="backend.evidence"):
        n = ev.load_case_labels(str(tmp_path / "없음.json"))
    assert n == 0
    assert any("T2" in r.getMessage() for r in caplog.records)
    assert ev.evidence_type(_chunk("100_1")) == "T2"


def test_default_path_from_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AHPOC_DATA_DIR", str(tmp_path))
    assert ev.default_case_labels_path() == str(tmp_path / "case_labels.json")
    monkeypatch.delenv("AHPOC_DATA_DIR")
    assert ev.default_case_labels_path() is None


def test_attach_evidence_groups_case(tmp_path):
    p = tmp_path / "case_labels.json"
    p.write_text(json.dumps({"esstl/100_1": {"case": True, "by": "rule"}}), encoding="utf-8")
    ev.load_case_labels(str(p))
    out = ev.attach_evidence([dict(_chunk("100_1"), num=1), dict(_chunk("200_1"), num=2)])
    assert [s["evidence_group"] for s in out] == ["case", "confirmed"]


@pytest.mark.parametrize("text,label", [
    ("48세 여성이 복통을 주소로 내원하였습니다. 검사 결과 …", "case"),
    ("3세 9개월 된 남자아이가 이물을 삼킨 후 응급실에 방문했습니다.", "case"),
    ("드문 질환인 OO의 1예를 보고합니다.", "case"),
    ("2010년부터 2015년까지 내원한 120명의 환자를 대상으로 후향적으로 분석하였다.", "not_case"),
    ("증례-대조 연구로 위험 인자를 분석하였다.", "not_case"),
    ("고혈압의 치료 원칙과 약제 선택을 정리한다.", "not_case"),
])
def test_rule_label_basic(text, label):
    assert cr.rule_label(text)[0] == label


def test_rule_cited_report_is_not_strong():
    # 남의 보고를 인용한 문장은 이 문서의 증례 보고가 아니다 (1-3 재점검)
    t = "체외순환 기술은 발전해 왔다. 1972년 Hill 등이 ECMO를 성공적으로 적용한 사례를 보고한 이후 널리 쓰였다."
    assert cr.rule_label(t)[0] != "case"


def test_rule_guideline_with_patient_goes_to_llm():
    # 배경에 '가이드라인'이 있어도 환자 1명 서술이 있으면 규칙으로 '아님'을 정하지 않는다 (1-3 점검의 놓침)
    t = "치료 가이드라인은 아직 확립되지 않았다. 50세 여성 환자가 간세포암으로 진단되었다."
    assert cr.rule_label(t)[0] == "ambiguous"


def test_rule_late_cue_goes_to_llm():
    t = "배경 설명 " * 130 + "본 증례는 26세 남성으로 폐색전증이 발생한 사례이다."
    assert len(t) > cr.HEAD_CHARS
    assert cr.rule_label(t)[0] == "ambiguous"
