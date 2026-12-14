"""answer_with_citations runs the graph, which emits OpenTelemetry spans.
app/core/tracing.py's default console exporter writes them to stdout, which
over stdio would corrupt the protocol. The server's entry point reroutes
them to stderr. Both halves are checked in a subprocess (the tracer
provider is process-global, so doing this in-process would leak into
tests/test_tracing.py). No model, no key."""

import subprocess
import sys

from tests.mcp._corpus import REPO_ROOT

EMIT_SPAN = (
    "from app.core.tracing import get_tracer\n"
    "with get_tracer().start_as_current_span('probe-span'):\n"
    "    pass\n"
)


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        env={"PATH": "", "OTEL_EXPORTER_OTLP_ENDPOINT": ""},
    )


def test_default_tracing_writes_spans_to_stdout():
    proc = _run(EMIT_SPAN)
    assert proc.returncode == 0, proc.stderr
    assert "probe-span" in proc.stdout


def test_server_entry_point_moves_spans_to_stderr():
    proc = _run(
        "from app.mcp_server.__main__ import route_console_spans_to_stderr\n"
        "route_console_spans_to_stderr()\n" + EMIT_SPAN
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == ""
    assert "probe-span" in proc.stderr
