"""The server's public contract: exactly three tools, their descriptions,
input schemas and output schemas. Checked field by field below, then the
whole thing is compared against a committed snapshot so any schema change
shows up as a reviewable diff.

To refresh the snapshot after an intended change:
    UPDATE_MCP_SNAPSHOTS=1 pytest tests/mcp/test_tool_schema.py
"""

import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.anyio

SNAPSHOT = Path(__file__).parent / "snapshots" / "tool_schemas.json"
EXPECTED_TOOLS = {"search_approved_sources", "check_citations", "answer_with_citations"}


async def _tools(client) -> dict:
    result = await client.list_tools()
    return {t.name: t for t in result.tools}


def _resolve(schema: dict, node: dict) -> dict:
    """Follows a local $ref ("#/$defs/Name") inside an output schema."""
    ref = node.get("$ref")
    if ref:
        return schema["$defs"][ref.rsplit("/", 1)[-1]]
    return node


def _item_fields(schema: dict, prop: str) -> set[str]:
    items = _resolve(schema, schema["properties"][prop]["items"])
    return set(items["properties"])


async def test_exactly_three_tools_each_with_a_description(client):
    tools = await _tools(client)
    assert set(tools) == EXPECTED_TOOLS
    for name, tool in tools.items():
        assert tool.description and tool.description.strip(), f"{name} has no description"


async def test_search_approved_sources_input_schema(client):
    schema = (await _tools(client))["search_approved_sources"].input_schema
    props = schema["properties"]
    assert schema["required"] == ["query"]
    assert props["query"]["type"] == "string"
    assert props["top_k"]["type"] == "integer"
    assert props["top_k"]["default"] == 5
    assert props["top_k"]["minimum"] == 1
    assert props["top_k"]["maximum"] == 10


async def test_check_citations_input_schema(client):
    schema = (await _tools(client))["check_citations"].input_schema
    props = schema["properties"]
    assert set(schema["required"]) == {"answer", "source_count"}
    assert props["answer"]["type"] == "string"
    assert props["source_count"]["type"] == "integer"


async def test_answer_with_citations_input_schema(client):
    schema = (await _tools(client))["answer_with_citations"].input_schema
    assert schema["required"] == ["question"]
    assert schema["properties"]["question"]["type"] == "string"


PASSAGE_FIELDS = {
    "source_number",
    "document_id",
    "filename",
    "page",
    "chunk_index",
    "text",
    "score",
}


async def test_search_approved_sources_output_schema(client):
    schema = (await _tools(client))["search_approved_sources"].output_schema
    assert schema is not None
    assert {"query", "passages"} <= set(schema["properties"])
    assert _item_fields(schema, "passages") == PASSAGE_FIELDS


async def test_check_citations_output_schema(client):
    schema = (await _tools(client))["check_citations"].output_schema
    assert schema is not None
    assert set(schema["properties"]) == {
        "refused",
        "claims_total",
        "cited",
        "uncited",
        "unknown_source_numbers",
        "ok",
    }
    assert _item_fields(schema, "uncited") == {"sentence", "reason"}


async def test_answer_with_citations_output_schema(client):
    schema = (await _tools(client))["answer_with_citations"].output_schema
    assert schema is not None
    assert set(schema["properties"]) == {
        "answer",
        "refused",
        "sources",
        "escalated",
        "code_version",
        "cost_usd",
        "latency_ms",
    }
    assert _item_fields(schema, "sources") == PASSAGE_FIELDS


async def test_schemas_match_snapshot(client):
    tools = await _tools(client)
    current = {
        name: {
            "description": tools[name].description,
            "input_schema": tools[name].input_schema,
            "output_schema": tools[name].output_schema,
        }
        for name in sorted(tools)
    }
    if os.environ.get("UPDATE_MCP_SNAPSHOTS") == "1":
        SNAPSHOT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    assert SNAPSHOT.exists(), "no snapshot yet; run with UPDATE_MCP_SNAPSHOTS=1 and review it"
    assert current == json.loads(SNAPSHOT.read_text())
