"""check_citations on hand-written drafts (tests/mcp/fixtures/citation_cases.json):
5 clean drafts must pass, 5 drafts with a planted problem must all be caught.
No model, no key."""

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.anyio

CASES = json.loads((Path(__file__).parent / "fixtures" / "citation_cases.json").read_text())[
    "cases"
]
CLEAN = [c for c in CASES if c["expect_ok"]]
PLANTED = [c for c in CASES if not c["expect_ok"]]


def test_fixture_has_5_clean_and_5_planted():
    assert len(CLEAN) == 5
    assert len(PLANTED) == 5


async def _check(client, answer: str, source_count: int) -> dict:
    result = await client.call_tool(
        "check_citations", {"answer": answer, "source_count": source_count}
    )
    assert not result.is_error, result.content
    return result.structured_content


@pytest.mark.parametrize("case", CLEAN, ids=[c["id"] for c in CLEAN])
async def test_clean_answer_passes(client, case):
    out = await _check(client, case["answer"], case["source_count"])
    assert out["ok"] is True
    assert out["refused"] is False
    assert out["uncited"] == []
    assert out["unknown_source_numbers"] == []
    assert out["claims_total"] >= 1
    assert out["cited"] == out["claims_total"]


@pytest.mark.parametrize("case", PLANTED, ids=[c["id"] for c in PLANTED])
async def test_planted_problem_is_caught(client, case):
    out = await _check(client, case["answer"], case["source_count"])
    assert out["ok"] is False
    assert out["refused"] is False
    assert [u["sentence"] for u in out["uncited"]] == case["expect_uncited"]
    assert out["unknown_source_numbers"] == case["expect_unknown"]
    for u in out["uncited"]:
        assert u["reason"]


async def test_refusal_is_ok_and_not_counted_as_claims(client):
    out = await _check(client, "I don't have enough information in the corpus to answer that.", 3)
    assert out == {
        "refused": True,
        "claims_total": 0,
        "cited": 0,
        "uncited": [],
        "unknown_source_numbers": [],
        "ok": True,
    }


async def test_negative_source_count_is_a_tool_error(client):
    result = await client.call_tool(
        "check_citations", {"answer": "x [Source 1].", "source_count": -1}
    )
    assert result.is_error
