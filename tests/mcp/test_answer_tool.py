"""answer_with_citations without a live LLM: the missing-key error, and the
mapping from answer_question_agentic's result dict onto the tool's output
(graph mocked, so no key and no model)."""

from unittest.mock import patch

import pytest

from app.core.config import settings
from app.core.version import CODE_VERSION

pytestmark = pytest.mark.anyio


async def test_missing_key_is_a_clear_tool_error(client, monkeypatch):
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", "")
    result = await client.call_tool("answer_with_citations", {"question": "Day rate?"})
    assert result.is_error
    assert "GOOGLE_API_KEY" in result.content[0].text


def _fake_result(answer: str) -> dict:
    chunk = {
        "document_id": "golden-doc-4",
        "filename": "rate_card.md",
        "page": None,
        "chunk_index": 0,
        "score": 0.0325,
        "text": "Senior consultant: 1,150 per day.",
    }
    return {
        "pending_approval": False,
        "answer": answer,
        "citations": [chunk, {**chunk, "chunk_index": 1}],
        "escalated": False,
        "cost_usd": 0.00015,
        "latency_ms": 1234.5,
    }


async def test_result_dict_is_mapped_not_recomputed(client, monkeypatch):
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", "test-key")
    fake = _fake_result("The senior consultant day rate is 1,150 [Source 1].")
    with patch("app.services.rag_graph.answer_question_agentic", return_value=fake) as graph:
        result = await client.call_tool("answer_with_citations", {"question": "Day rate?"})
    graph.assert_called_once_with("Day rate?", require_approval=False)
    out = result.structured_content
    assert out["answer"] == fake["answer"]
    assert out["refused"] is False
    assert [s["source_number"] for s in out["sources"]] == [1, 2]
    assert [s["chunk_index"] for s in out["sources"]] == [0, 1]
    assert out["escalated"] is False
    assert out["code_version"] == CODE_VERSION
    assert out["cost_usd"] == 0.00015
    assert out["latency_ms"] == 1234.5


async def test_refusal_from_graph_is_reported_as_refused(client, monkeypatch):
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", "test-key")
    fake = _fake_result("The corpus doesn't cover this; it needs bid director sign-off.")
    with patch("app.services.rag_graph.answer_question_agentic", return_value=fake):
        result = await client.call_tool("answer_with_citations", {"question": "Manufacturing?"})
    assert result.structured_content["refused"] is True
