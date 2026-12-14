"""Shared helpers for the MCP tests: the golden set, and corpus ingestion
done the same way scripts/run_golden_set.py's _ingest_corpus() does it
(reset, then load_text -> chunk_document -> upsert_chunks per .md file).

Run as a module (python -m tests.mcp._corpus) to ingest into whatever
QDRANT_LOCAL_PATH is set in the environment; the stdio smoke test does that
in a subprocess so the server it starts has a corpus to search.
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "sample_docs" / "proposal_corpus"
GOLDEN_SET_PATH = REPO_ROOT / "eval" / "golden_set.json"


def golden_items() -> list[dict]:
    return json.loads(GOLDEN_SET_PATH.read_text())["items"]


def answerable_items() -> list[dict]:
    return [i for i in golden_items() if i["category"] != "trap"]


def trap_items() -> list[dict]:
    return [i for i in golden_items() if i["category"] == "trap"]


def ingest_corpus() -> None:
    from app.services.ingestion import chunk_document, load_text
    from app.services.vector_store import reset_collection, upsert_chunks

    reset_collection()
    for i, doc_path in enumerate(sorted(CORPUS_DIR.glob("*.md"))):
        pages = load_text(doc_path)
        chunks = chunk_document(f"golden-doc-{i}", doc_path.name, pages)
        upsert_chunks(chunks)


if __name__ == "__main__":
    ingest_corpus()
