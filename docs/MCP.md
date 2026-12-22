# MCP server

Status: built, tested, staging.

`app/mcp_server/` exposes the assistant's retrieval, a citation checker, and the full two-agent answer graph as an MCP server, using the official Python MCP SDK (`mcp==2.3.0`, `MCPServer`) over stdio. The tools are thin wrappers: nothing in retrieval, the graph, or the refusal rule changed to build them.

| File | What it holds |
|---|---|
| `app/mcp_server/server.py` | The `MCPServer("proposal-rag")` object and the three tool functions |
| `app/mcp_server/schemas.py` | Pydantic return types (these give each tool an output schema and `structured_content`) |
| `app/mcp_server/adapters.py` | Wrappers over `vector_store.search`, `answer_question_agentic`, `is_refusal`, `_CITATION_MARKER` |
| `app/mcp_server/__main__.py` | `python -m app.mcp_server`: logging and trace spans to stderr, then `mcp.run()` on stdio |
| `tests/mcp/` | Schema snapshot, trap, search, citation, answer-mapping, stdout and stdio smoke tests |

## How to run

```bash
pip install -r requirements.txt

# Load the sample corpus into the local embedded Qdrant (QDRANT_LOCAL_PATH,
# ./qdrant_data by default). Same steps as scripts/run_golden_set.py; it
# resets the collection first, so anything else in it is dropped.
./venv/bin/python -m tests.mcp._corpus

# Start the server by hand (it waits silently on stdin; Ctrl+C to stop).
./venv/bin/python -m app.mcp_server
```

Connect it to Claude Code, from the repo root:

```bash
claude mcp add --scope project --transport stdio proposal-rag -- "$(pwd)/venv/bin/python" -m app.mcp_server
claude            # once: approve the new project server when asked, then exit
claude mcp list   # expect: proposal-rag ... Connected
```

`--scope project` writes `.mcp.json` in the repo root with the absolute path to your venv, so it only works on your machine. `answer_with_citations` needs the API key for the configured LLM provider (`LLM_PROVIDER=google`: `GOOGLE_API_KEY`, `LLM_PROVIDER=anthropic`: `ANTHROPIC_API_KEY`), read from `.env` or the environment like the rest of the app.

Tests:

```bash
pytest -q              # everything that needs no model and no network (includes the offline MCP tests)
pytest -q -m model     # MCP tests that load the local fastembed model; live LLM tests skip without a key
```

## Tool contracts

### `search_approved_sources(query: str, top_k: int = 5)`

- `top_k` must be 1 to 10; anything else is a tool error (`is_error: true`). Read-only. No API key.
- Calls `vector_store.search(query, top_k)` unchanged: dense (local fastembed, `BAAI/bge-small-en-v1.5`) plus BM25, fused with reciprocal rank fusion.
- Returns `{query, passages: [{source_number, document_id, filename, page, chunk_index, text, score}]}`.
- `source_number` is 1-based and is the rank within this call only, for citing as `[Source N]`. It does not match the numbers inside some other answer, because the graph runs its own sub-queries.
- `score` is an RRF rank score (around 0.03), not a similarity. Only the order means anything.
- The embedding model loads on the first search, not at import, so the server starts fast and the other two tools never load it.

### `check_citations(answer: str, source_count: int)`

- Deterministic, no LLM. Reuses `_CITATION_MARKER` from `rag_graph.py` and `is_refusal` from `rag_chain.py`.
- If `is_refusal(answer)`: returns `refused: true, ok: true` and no claims.
- Otherwise splits the answer into sentences (line breaks and `. ! ?`), drops lead-in lines that end in `:`, and treats the rest as claims. A claim is cited if it has at least one `[Source N]` with N in `1..source_count`.
- Returns `{refused, claims_total, cited, uncited: [{sentence, reason}], unknown_source_numbers, ok}`. `ok` is true only when nothing is uncited and no N is out of range. A sentence citing `[Sources 1, 7]` with `source_count` 2 is cited (by 1) but still makes `ok` false, because 7 is listed in `unknown_source_numbers`.

### `answer_with_citations(question: str)`

- Calls `answer_question_agentic(question, require_approval=False)`, so it never pauses for approval.
- Returns `{answer, refused, sources, escalated, code_version, cost_usd, latency_ms}`, mapped from the existing result dict: `sources` from `citations` (the chunks the drafter saw, in `[Source N]` order, text cut to 300 characters by the graph), `refused` from `is_refusal(answer)`, `code_version` from `app.core.version.CODE_VERSION`. Nothing is recomputed.
- Needs the API key for the configured LLM provider (`LLM_PROVIDER=google`: `GOOGLE_API_KEY`, `LLM_PROVIDER=anthropic`: `ANTHROPIC_API_KEY`). Without it, returns a tool error naming the missing key. The check happens before the graph runs, because the graph does not raise without a key: its drafter catches the LLM error and returns an apology as the answer.

## Keeping stdout clean

Over stdio, stdout is the protocol channel. Two things could write to it and are handled:

- Logging is configured to stderr in `__main__.py`.
- `app/core/tracing.py` sends OpenTelemetry spans to a console exporter that writes to stdout. `__main__.py` installs the tracer provider first with the console exporter on stderr (skipped when `OTEL_EXPORTER_OTLP_ENDPOINT` is set). `tests/mcp/test_stdout_hygiene.py` shows both the original behaviour and the fix.

`tests/mcp/test_stdio_smoke.py` starts the real server as a subprocess, calls two tools, and fails if any stdout line is not JSON-RPC. It also checks that loading the fastembed model prints nothing to stdout, and includes a test that injects a stray print to prove the check catches it.

## Measured

| Metric | Result | Date | Commit |
|---|---|---|---|
| `search_approved_sources` hit count, 38 answerable golden questions, top_k 5 | 38/38 | 2026-12-14 | d08605d |
| `search_approved_sources` p95 latency, 50 golden questions, in-memory client, warm | p95 7.5 ms (p50 6.4 ms) | 2026-12-14 | d08605d |

Both numbers come from the `pytest -q -m model` step in CI (GitHub Actions, ubuntu-latest), printed under "MCP server report" at the end of that step's log.

## Recorded session (15 Dec 2026)

Run on main at 9445e22.

`search_approved_sources` with query "What is the day rate?", top_k 3. Top 3 passages, by filename:

1. `rate_card.md`
2. `rate_card.md`
3. `rate_card.md`

`check_citations` with source_count 4 on the draft "A Senior Consultant costs £1,050 per day [Source 1]. Rates are fixed for five years.":

```json
{
  "refused": false,
  "claims_total": 2,
  "cited": 1,
  "uncited": [
    {"sentence": "Rates are fixed for five years.", "reason": "no [Source N] citation"}
  ],
  "unknown_source_numbers": [],
  "ok": false
}
```

The second sentence has no citation, so the draft fails until it is cited or cut.

## Design decisions

- **Wrap the existing graph instead of rebuilding it.** The graph is already evaluated (golden set, traps, faithfulness), so the MCP layer only maps inputs and outputs. Rebuilding it behind MCP would mean re-earning every one of those numbers.
- **`check_citations` needs no LLM.** Whether a sentence carries a `[Source N]` marker, and whether N exists, is a pattern check. Doing it deterministically makes it fast, free, repeatable and unit-testable, and it reuses the same citation pattern the graph's critique node already uses.
- **Refusal stays the model's call, with no fake score threshold.** The drafter is told to refuse when the context does not cover the question, and `is_refusal` reads that decision. RRF scores are rank-based and not calibrated, so a cutoff on them would be an invented number; the tools report the score and say plainly what it is.
- **stdio transport.** It is the simplest transport for a local tool: Claude Code starts the process, there is no port, and no auth is needed because only the local user can reach it. The cost is that stdout must stay clean, which the smoke test enforces.
- **What I would add next.** Auth and the streamable HTTP transport, so one shared server can serve a team with per-user identity passed through to `owner_id` for per-tenant retrieval, which `vector_store.search` already supports.

## Demo script (3 minutes)

1. **Connect (30s).** Show `claude mcp list` with `proposal-rag ... Connected`. In Claude Code, ask "what tools does proposal-rag give you?" and point out the three tools and their schemas.
2. **Search (40s).** "Use search_approved_sources to find Aldermere's senior consultant day rate." Show the numbered passages, the source files, and say what `score` is (RRF rank, not similarity).
3. **Check a draft (50s).** Paste a draft with one uncited sentence, for example: "Aldermere Advisory was founded in 2014 [Source 1]. It has delivered over 40 manufacturing engagements." Ask Claude to run `check_citations` with `source_count` 1. Show `ok: false` and the flagged sentence with its reason. Fix the draft and re-run to show `ok: true`.
4. **If the key works (60s).** Ask one answerable question through `answer_with_citations` ("In what year was Aldermere Advisory founded?") and show the cited answer, sources, cost and latency. Then one trap ("What manufacturing-sector engagements has Aldermere delivered?") and show `refused: true`. If the key is not working, show the clear tool error instead and say the 12 traps are covered offline by the citation checker.
