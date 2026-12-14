"""Entry point: python -m app.mcp_server serves the tools over stdio.

In stdio transport stdout is the protocol channel, so nothing else may
write to it. Logging goes to stderr, and so do OpenTelemetry console spans:
app/core/tracing.py's default ConsoleSpanExporter writes to stdout, which
is fine for the API server but would corrupt this channel the first time
answer_with_citations runs the graph.
"""

import logging
import sys


def route_console_spans_to_stderr() -> None:
    """Installs the global tracer provider before app.core.tracing does, with
    the console exporter pointed at stderr. Skipped when an OTLP endpoint is
    configured, since spans then go to the collector, not the console."""
    from opentelemetry import trace
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

    from app.core import tracing
    from app.core.config import settings
    from app.core.version import CODE_VERSION

    if settings.OTEL_EXPORTER_OTLP_ENDPOINT:
        return
    provider = TracerProvider(
        resource=Resource.create(
            {"service.name": "enterprise-rag-assistant", "service.version": CODE_VERSION}
        )
    )
    provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stderr)))
    trace.set_tracer_provider(provider)
    tracing._initialized = True  # get_tracer() would otherwise try to install its own


def main() -> None:
    logging.basicConfig(
        stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(message)s"
    )
    route_console_spans_to_stderr()

    from app.mcp_server.server import mcp

    mcp.run()  # stdio by default


if __name__ == "__main__":
    main()
