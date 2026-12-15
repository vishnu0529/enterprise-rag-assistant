"""Thin wrappers over existing code. Nothing here changes retrieval, the
graph, or the refusal rule; it only maps their outputs onto the MCP
schemas. The one piece of new logic is the citation check, which is
deterministic and reuses the graph's own citation pattern and the chain's
own refusal check."""

import re

from app.core.config import settings
from app.core.version import CODE_VERSION
from app.mcp_server.schemas import (
    AnswerResult,
    CitationCheck,
    Passage,
    SearchResult,
    UncitedSentence,
)
from app.services import vector_store
from app.services.rag_chain import is_refusal
from app.services.rag_graph import _CITATION_MARKER


class AnswerToolError(RuntimeError):
    """answer_with_citations could not produce a real answer; the message
    says why and is shown to the caller as a tool error."""


class MissingApiKeyError(AnswerToolError):
    pass


class LlmCallFailedError(AnswerToolError):
    pass


# Key each LLM_PROVIDER needs, matching what llm_client reads per provider.
_PROVIDER_KEYS = {"google": "GOOGLE_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

# The exact answer draft_node in app/services/rag_graph.py returns when its
# LLM call raises: f"Sorry, couldn't generate an answer right now
# ({type(e).__name__}). Try again soon." The graph's own llm_error flag is
# not part of answer_question_agentic's result dict, so the text is the
# only signal available here. tests/mcp/test_answer_tool.py produces the
# answer by running the real draft_node, so a change to that text fails a
# test rather than slipping through.
_LLM_FAILURE_ANSWER = re.compile(
    r"^Sorry, couldn't generate an answer right now \((\w+)\)\. Try again soon\.$"
)


def _passages(chunks: list[dict]) -> list[Passage]:
    return [
        Passage(
            source_number=n,
            document_id=c["document_id"],
            filename=c["filename"],
            page=c.get("page"),
            chunk_index=c["chunk_index"],
            text=c["text"],
            score=c["score"],
        )
        for n, c in enumerate(chunks, start=1)
    ]


def search(query: str, top_k: int) -> SearchResult:
    """vector_store.search as is: dense + BM25 fused with RRF. The embedding
    model loads on the first call, not at import."""
    return SearchResult(query=query, passages=_passages(vector_store.search(query, top_k=top_k)))


# Sentence ends at . ! or ? followed by whitespace. Good enough for the
# drafter's short, plain answers; not a general-purpose sentence splitter.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_LIST_PREFIX = re.compile(r"^(?:[-*•]|\d+[.)])\s+")
_DIGITS = re.compile(r"\d+")


def split_sentences(answer: str) -> list[str]:
    """Splits on line breaks (so list items count separately) and sentence
    ends. A segment that is only citation markers, as in "...fees. [Source 2]",
    is joined back onto the sentence before it."""
    sentences: list[str] = []
    for line in answer.splitlines():
        line = _LIST_PREFIX.sub("", line.strip())
        for part in _SENTENCE_END.split(line):
            part = part.strip()
            if not part:
                continue
            if sentences and not _CITATION_MARKER.sub("", part).strip():
                sentences[-1] = f"{sentences[-1]} {part}"
            else:
                sentences.append(part)
    return sentences


def _is_claim(sentence: str) -> bool:
    """A factual sentence: has words or numbers once citations are removed,
    and is not a lead-in line such as "The key terms are:"."""
    text = _CITATION_MARKER.sub("", sentence).strip()
    return any(ch.isalnum() for ch in text) and not text.endswith(":")


def check_citations(answer: str, source_count: int) -> CitationCheck:
    if is_refusal(answer):
        return CitationCheck(
            refused=True, claims_total=0, cited=0, uncited=[], unknown_source_numbers=[], ok=True
        )

    claims = [s for s in split_sentences(answer) if _is_claim(s)]
    cited = 0
    uncited: list[UncitedSentence] = []
    unknown: set[int] = set()
    for sentence in claims:
        markers = _CITATION_MARKER.findall(sentence)
        numbers = [int(n) for m in markers for n in _DIGITS.findall(m)]
        bad = [n for n in numbers if not 1 <= n <= source_count]
        unknown.update(bad)
        if any(1 <= n <= source_count for n in numbers):
            cited += 1
        elif not markers:
            uncited.append(UncitedSentence(sentence=sentence, reason="no [Source N] citation"))
        else:
            uncited.append(
                UncitedSentence(
                    sentence=sentence,
                    reason=(
                        f"cites only sources that do not exist ({', '.join(map(str, bad))}); "
                        f"valid range is 1..{source_count}"
                    ),
                )
            )

    return CitationCheck(
        refused=False,
        claims_total=len(claims),
        cited=cited,
        uncited=uncited,
        unknown_source_numbers=sorted(unknown),
        ok=not uncited and not unknown,
    )


def answer(question: str) -> AnswerResult:
    """answer_question_agentic(question) with require_approval=False, its
    default and what every existing non-chat caller uses. Result keys are
    mapped, not recomputed: sources come from "citations" (the chunks the
    drafter saw, in [Source N] order), refused from is_refusal, and
    code_version from the same CODE_VERSION the chat API reports."""
    provider = settings.LLM_PROVIDER.lower()
    key_name = _PROVIDER_KEYS.get(provider)
    if key_name is None:
        raise MissingApiKeyError(
            f"answer_with_citations does not know which key LLM_PROVIDER={provider!r} needs; "
            f"expected one of {', '.join(sorted(_PROVIDER_KEYS))}."
        )
    if not getattr(settings, key_name):
        # Checked up front because the graph itself does not raise without a
        # key: draft_node catches the LLM error and returns an apology as the
        # answer, which would look like a normal (unrefused) answer here.
        raise MissingApiKeyError(
            f"answer_with_citations needs {key_name} (LLM_PROVIDER={provider}), which is "
            "not set. search_approved_sources and check_citations work without it."
        )
    from app.services.rag_graph import answer_question_agentic

    result = answer_question_agentic(question, require_approval=False)
    failure = _LLM_FAILURE_ANSWER.match(result["answer"] or "")
    if failure:
        raise LlmCallFailedError(
            f"The LLM call failed ({failure.group(1)}, LLM_PROVIDER={provider}), so there is "
            "no answer. Common causes: the key is out of credit, invalid, or rate limited. "
            "The full traceback is in the server log (stderr)."
        )
    return AnswerResult(
        answer=result["answer"],
        refused=is_refusal(result["answer"]),
        sources=_passages(result["citations"]),
        escalated=result["escalated"],
        code_version=CODE_VERSION,
        cost_usd=result["cost_usd"],
        latency_ms=result["latency_ms"],
    )
