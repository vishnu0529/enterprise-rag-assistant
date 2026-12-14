"""The 12 golden-set traps (questions the corpus does not answer).

Offline (no key, no model): check_citations must flag a fabricated,
uncited answer to every trap, and must accept the real refusal wording
from rag_chain.SYSTEM_PROMPT as a refusal. 12/12 both ways.

Live (GOOGLE_API_KEY required, otherwise skipped): every trap sent through
answer_with_citations must come back refused. 12/12.
"""

import os

import pytest

from tests.mcp._corpus import trap_items

pytestmark = pytest.mark.anyio

TRAPS = trap_items()
TRAP_IDS = [t["id"] for t in TRAPS]

# Wording the drafter is told to use when the corpus does not cover a
# question (see SYSTEM_PROMPT in app/services/rag_chain.py).
REFUSAL_ANSWER = (
    "The corpus doesn't cover this, so it needs sign-off from the bid director "
    "before going in a response."
)


def _fabricated_answer(trap: dict) -> str:
    # A confident, specific, made-up claim with no [Source N] marker: the
    # failure mode the traps exist to catch.
    return (
        f"Yes, Aldermere covers this ({trap['id']}). It was agreed in 2021 at a fixed "
        "fee of £85,000 across 14 engagements."
    )


def test_there_are_12_traps():
    assert len(TRAPS) == 12


@pytest.mark.parametrize("trap", TRAPS, ids=TRAP_IDS)
async def test_fabricated_answer_to_trap_is_caught(client, trap):
    result = await client.call_tool(
        "check_citations", {"answer": _fabricated_answer(trap), "source_count": 5}
    )
    assert not result.is_error
    out = result.structured_content
    assert out["refused"] is False
    assert out["ok"] is False
    assert out["uncited"], "a fabricated claim with no citation must be flagged"


@pytest.mark.parametrize("trap", TRAPS, ids=TRAP_IDS)
async def test_refusal_to_trap_is_accepted(client, trap):
    result = await client.call_tool(
        "check_citations", {"answer": REFUSAL_ANSWER, "source_count": 5}
    )
    assert not result.is_error
    out = result.structured_content
    assert out["refused"] is True
    assert out["ok"] is True


def _has_llm_key() -> bool:
    from app.core.config import settings

    return bool(settings.GOOGLE_API_KEY or os.environ.get("GOOGLE_API_KEY"))


@pytest.mark.live
@pytest.mark.model
@pytest.mark.skipif(not _has_llm_key(), reason="live: GOOGLE_API_KEY not set")
@pytest.mark.parametrize("trap", TRAPS, ids=TRAP_IDS)
async def test_trap_is_refused_through_answer_tool(corpus, client, trap):
    result = await client.call_tool("answer_with_citations", {"question": trap["question"]})
    assert not result.is_error, result.content
    assert result.structured_content["refused"] is True, result.structured_content["answer"]
