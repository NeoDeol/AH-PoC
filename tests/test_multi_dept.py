"""복수 진료과 추천·temperature 0. Gemini 호출 없음."""

import json
from types import SimpleNamespace
from unittest import mock

import pytest

from tests.test_dept_reason_lang import rd  # noqa: F401  (fixture)


def run(rd, names, emergency=False):  # noqa: F811
    fake = SimpleNamespace(text=json.dumps({
        "departments": [{"department": n, "reason": f"{n} 이유"} for n in names], "needs_emergency": emergency}))
    with mock.patch.object(rd.client.models, "generate_content", return_value=fake) as gc:
        return rd.recommend_dept("어지러워요"), gc


@pytest.mark.parametrize("names,want", [
    (["신경과"], ["신경과"]),
    (["이비인후과", "신경과"], ["이비인후과", "신경과"]),
    (["신경과", "신경과", "내과"], ["신경과", "내과"]),
    (["신경과", "내과", "이비인후과", "안과"], ["신경과", "내과", "이비인후과"]),
    (["판단 보류", "내과"], ["판단 보류"]),
    (["내과", "판단 보류"], ["내과"]),
    (["없는과", "내과"], ["내과"]),
])
def test_departments(rd, names, want):  # noqa: F811
    out, _ = run(rd, names)
    assert [d["department"] for d in out["departments"]] == want
    # 대표 진료과 필드는 첫 번째와 같다 (예전 응답 모양 유지)
    assert {k: out[k] for k in ("department", "dept_code", "reason")} == out["departments"][0]
    assert out["dept_code"] == rd.DEPT_CODES.get(want[0])


def test_emergency_is_single(rd):  # noqa: F811
    out, _ = run(rd, ["내과", "응급의학과"], emergency=True)
    assert [d["department"] for d in out["departments"]] == ["응급의학과"]
    assert out["reason"] == "응급의학과 이유" and out["needs_emergency"]


def test_empty_is_error(rd):  # noqa: F811
    with pytest.raises(ValueError):
        run(rd, [])


def test_temperature_zero(rd):  # noqa: F811
    _, gc = run(rd, ["내과"])
    assert gc.call_args.kwargs["config"]["temperature"] == 0


def test_app_scrubs_every_reason():
    from backend import app

    h = {"department": "내과", "reason": "응급이 아닙니다. 내과입니다.", "departments": [
        {"department": "내과", "reason": "내과입니다."}, {"department": "신경과", "reason": "응급이 아닙니다. 신경과입니다."}]}
    out = app._scrub_hospital(h)
    assert out["reason"] == "내과입니다."
    assert [d["reason"] for d in out["departments"]] == ["내과입니다.", "신경과입니다."]
