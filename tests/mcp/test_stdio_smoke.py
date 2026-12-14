"""End-to-end over real stdio: start `python -m app.mcp_server` as a
subprocess, list tools, call search_approved_sources and check_citations
once each. In stdio transport stdout IS the protocol channel, so any stray
print (from our code, fastembed, OpenTelemetry's console exporter, ...)
would corrupt it. The guard: the SDK's stdio client logs "Failed to parse
JSONRPC message from server" for every stdout line that is not JSON-RPC,
and the tests fail on any such log record. test_guard_catches_stray_stdout
proves the guard is not vacuous by injecting a stray print on purpose.
"""

import logging
import os
import subprocess
import sys

import pytest
from mcp import Client, StdioServerParameters

from tests.mcp._corpus import REPO_ROOT

pytestmark = [pytest.mark.anyio, pytest.mark.slow]

PARSE_FAILURE = "Failed to parse JSONRPC message"


def _stray_stdout(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if PARSE_FAILURE in r.getMessage()]


def _server(qdrant_path: str, args: list[str] | None = None) -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=args or ["-m", "app.mcp_server"],
        cwd=str(REPO_ROOT),
        env={"QDRANT_LOCAL_PATH": qdrant_path, "QDRANT_URL": "", "GOOGLE_API_KEY": ""},
    )


@pytest.mark.model
def test_model_loading_writes_nothing_to_stdout(tmp_path):
    code = (
        "import sys\n"
        "from app.services.embeddings import embed_query\n"
        "sys.stderr.write(f'dim={len(embed_query(\"probe\"))}\\n')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    assert "dim=" in proc.stderr


@pytest.mark.model
async def test_stdio_server_lists_tools_and_answers_calls(tmp_path, caplog):
    qdrant_path = str(tmp_path / "qdrant")
    ingest = subprocess.run(
        [sys.executable, "-m", "tests.mcp._corpus"],
        cwd=REPO_ROOT,
        env={**os.environ, "QDRANT_LOCAL_PATH": qdrant_path, "QDRANT_URL": ""},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert ingest.returncode == 0, ingest.stderr

    caplog.set_level(logging.ERROR)
    async with Client(_server(qdrant_path), raise_exceptions=True) as c:
        tools = await c.list_tools()
        assert {t.name for t in tools.tools} == {
            "search_approved_sources",
            "check_citations",
            "answer_with_citations",
        }
        search = await c.call_tool(
            "search_approved_sources", {"query": "When was Aldermere founded?", "top_k": 3}
        )
        assert not search.is_error, search.content
        assert len(search.structured_content["passages"]) == 3

        check = await c.call_tool(
            "check_citations", {"answer": "Founded in 2014 [Source 1].", "source_count": 3}
        )
        assert not check.is_error, check.content
        assert check.structured_content["ok"] is True

    assert _stray_stdout(caplog) == []


async def test_guard_catches_stray_stdout(tmp_path, caplog):
    stray = (
        "print('not protocol'); import runpy; "
        "runpy.run_module('app.mcp_server', run_name='__main__')"
    )
    caplog.set_level(logging.ERROR)
    try:
        async with Client(
            _server(str(tmp_path / "qdrant"), ["-c", stray]), raise_exceptions=True
        ) as c:
            await c.list_tools()
    except Exception:
        pass  # the client may give up on the session; the log record is what matters
    assert _stray_stdout(caplog), "a stray print on stdout was not detected"
