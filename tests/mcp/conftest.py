"""Fixtures for the MCP server tests.

- anyio_backend: the MCP SDK is anyio-based; tests use @pytest.mark.anyio.
  pytest-asyncio (also installed) runs in strict mode here, so it only
  touches tests marked @pytest.mark.asyncio and leaves these alone.
- corpus: ingests sample_docs/proposal_corpus into a temporary embedded
  Qdrant path. Loads the real embedding model, so any test that uses it
  must be marked "model".
- client: an in-memory MCP client connected to the server object, no
  subprocess and no stdio.
"""

import pytest
from mcp import Client

from tests.mcp import _report
from tests.mcp._corpus import ingest_corpus


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    from app.core.config import settings
    from app.services import vector_store

    saved = (settings.QDRANT_URL, settings.QDRANT_LOCAL_PATH, vector_store._client)
    settings.QDRANT_URL = ""
    settings.QDRANT_LOCAL_PATH = str(tmp_path_factory.mktemp("qdrant"))
    vector_store._client = None
    vector_store._invalidate_bm25_cache()
    ingest_corpus()
    yield settings.QDRANT_LOCAL_PATH
    if vector_store._client is not None:
        vector_store._client.close()
    settings.QDRANT_URL, settings.QDRANT_LOCAL_PATH, vector_store._client = saved
    vector_store._invalidate_bm25_cache()


@pytest.fixture
async def client(anyio_backend):
    from app.mcp_server.server import mcp

    async with Client(mcp, raise_exceptions=True) as c:
        yield c


def pytest_terminal_summary(terminalreporter):
    """Prints the numbers the brief asks to report (search hit count, p95
    search latency) at the end of the run, so they show up in the CI log."""
    if not _report.lines:
        return
    terminalreporter.section("MCP server report")
    for line in _report.lines:
        terminalreporter.write_line(line)
