"""The MCP server object and its three tools. Each tool is a few lines that
call app.mcp_server.adapters; the adapters call the existing code."""

from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

from app.mcp_server import adapters
from app.mcp_server.schemas import AnswerResult, CitationCheck, SearchResult

mcp = MCPServer(
    "proposal-rag",
    instructions=(
        "Answers bid-team questions from an approved proposal corpus. Search first, "
        "draft with [Source N] citations, then run check_citations on the draft."
    ),
)


# Tool descriptions are what the model reads when deciding which tool to call.
_SEARCH_APPROVED_SOURCES = (
    "Hybrid search (dense embeddings + BM25, fused with reciprocal rank fusion) over the "
    "approved proposal corpus. Returns numbered passages with their source files. "
    "source_number is the rank within this call only, for citing as [Source N]. score is an "
    "RRF rank score, not a similarity: compare order, not values. No API key needed."
)
_CHECK_CITATIONS = (
    "Deterministic check of a drafted answer, no LLM. If the answer is a refusal, returns "
    "ok with refused true. Otherwise flags every factual sentence that has no [Source N] "
    "citation, and every cited N outside 1..source_count."
)
_ANSWER_WITH_CITATIONS = (
    "Runs the existing two-agent LangGraph graph (strategist plans retrieval, drafter "
    "answers with [Source N] citations, critique and retry) and returns the cited answer, "
    "or a refusal when the corpus does not cover the question. The refusal is the model's "
    "decision; there is no retrieval score threshold. Needs the API key for the configured "
    "LLM provider (LLM_PROVIDER google: GOOGLE_API_KEY, anthropic: ANTHROPIC_API_KEY)."
)


@mcp.tool(
    description=_SEARCH_APPROVED_SOURCES,
    annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
)
def search_approved_sources(
    query: str,
    top_k: Annotated[int, Field(ge=1, le=10, description="Passages to return, 1 to 10.")] = 5,
) -> SearchResult:
    return adapters.search(query, top_k)


@mcp.tool(
    description=_CHECK_CITATIONS,
    annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
)
def check_citations(
    answer: str,
    source_count: Annotated[
        int, Field(ge=0, description="How many sources the answer could cite (N in 1..this).")
    ],
) -> CitationCheck:
    return adapters.check_citations(answer, source_count)


@mcp.tool(
    description=_ANSWER_WITH_CITATIONS,
    annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
)
def answer_with_citations(question: str) -> AnswerResult:
    try:
        return adapters.answer(question)
    except adapters.AnswerToolError as e:
        raise ToolError(str(e)) from e
