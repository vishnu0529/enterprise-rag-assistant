"""search_approved_sources against the real corpus and the real embedding
model (marked "model"), plus input validation (no model needed).

Retrieval check: for each of the 38 answerable golden-set questions, at
least one returned passage must come from one of the item's expected
source files. The hit count is reported at the end of the run. The floor
is 34/38; it is a floor, not a target, and is not tuned to the result.

Latency: wall-clock time of each tool call over all 50 golden questions,
through the in-memory MCP client, after one warm-up call that loads the
model. p95 is reported, not asserted.
"""

import time

import pytest

from tests.mcp import _report
from tests.mcp._corpus import answerable_items, golden_items

pytestmark = pytest.mark.anyio

MIN_HITS = 34
TOP_K = 5


def _percentile(values: list[float], pct: float) -> float:
    # Same interpolation as scripts/run_golden_set.py's _percentile.
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


@pytest.mark.model
async def test_passages_are_numbered_from_1(corpus, client):
    result = await client.call_tool(
        "search_approved_sources", {"query": "day rate for a senior consultant", "top_k": 3}
    )
    assert not result.is_error, result.content
    out = result.structured_content
    assert out["query"] == "day rate for a senior consultant"
    assert [p["source_number"] for p in out["passages"]] == [1, 2, 3]
    for p in out["passages"]:
        assert p["filename"].endswith(".md")
        assert p["text"]


@pytest.mark.model
async def test_answerable_questions_hit_an_expected_source(corpus, client):
    items = answerable_items()
    assert len(items) == 38
    misses = []
    for item in items:
        result = await client.call_tool(
            "search_approved_sources", {"query": item["question"], "top_k": TOP_K}
        )
        assert not result.is_error, result.content
        filenames = {p["filename"] for p in result.structured_content["passages"]}
        if not filenames & set(item["source_docs"]):
            misses.append(item["id"])
    hits = len(items) - len(misses)
    _report.lines.append(
        f"search_approved_sources hit count (top_k={TOP_K}): {hits}/{len(items)}"
        + (f", misses: {', '.join(misses)}" if misses else "")
    )
    assert hits >= MIN_HITS, f"only {hits}/{len(items)} hit an expected source; misses: {misses}"


@pytest.mark.model
async def test_search_latency_over_golden_questions(corpus, client):
    items = golden_items()
    assert len(items) == 50
    await client.call_tool("search_approved_sources", {"query": "warm-up", "top_k": TOP_K})
    timings_ms = []
    for item in items:
        start = time.perf_counter()
        result = await client.call_tool(
            "search_approved_sources", {"query": item["question"], "top_k": TOP_K}
        )
        timings_ms.append((time.perf_counter() - start) * 1000)
        assert not result.is_error, result.content
    _report.lines.append(
        f"search_approved_sources latency over {len(items)} golden questions (top_k={TOP_K}): "
        f"p50 {_percentile(timings_ms, 50):.1f} ms, p95 {_percentile(timings_ms, 95):.1f} ms"
    )


@pytest.mark.parametrize("top_k", [0, 11])
async def test_top_k_out_of_range_is_a_tool_error(client, top_k):
    result = await client.call_tool("search_approved_sources", {"query": "rates", "top_k": top_k})
    assert result.is_error
