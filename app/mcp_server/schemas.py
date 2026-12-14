"""Pydantic return types for the MCP tools. Returning these (rather than
plain dicts) is what gives each tool an output schema and a
structured_content result in the MCP SDK."""

from pydantic import BaseModel, Field


class Passage(BaseModel):
    source_number: int = Field(description="1-based position in this result, the N in [Source N].")
    document_id: str
    filename: str
    page: int | None = None
    chunk_index: int
    text: str
    score: float = Field(
        description=(
            "Reciprocal rank fusion (RRF) score from combining the dense and BM25 "
            "rankings. A rank score, not a similarity: only the order means anything."
        )
    )


class SearchResult(BaseModel):
    query: str
    passages: list[Passage]


class UncitedSentence(BaseModel):
    sentence: str
    reason: str


class CitationCheck(BaseModel):
    refused: bool = Field(description="True if the answer is a refusal (rag_chain.is_refusal).")
    claims_total: int = Field(description="Factual sentences found in the answer.")
    cited: int = Field(description="Claims with at least one [Source N] inside 1..source_count.")
    uncited: list[UncitedSentence] = Field(
        description="Claims with no citation, or citing only sources that do not exist."
    )
    unknown_source_numbers: list[int] = Field(
        description="Every cited N outside 1..source_count, sorted, no duplicates."
    )
    ok: bool = Field(description="True if refused, or if every claim is cited and no N is unknown.")


class AnswerResult(BaseModel):
    answer: str
    refused: bool
    sources: list[Passage] = Field(
        description="The passages the drafter saw, numbered as in the answer's [Source N] markers."
    )
    escalated: bool
    code_version: str
    cost_usd: float
    latency_ms: float
