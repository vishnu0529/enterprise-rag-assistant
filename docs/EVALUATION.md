# Evaluation

Metrics follow the [RAGAS methodology](https://docs.ragas.io): faithfulness,
answer relevancy, context precision, context recall, implemented directly in
`app/services/evaluation.py` rather than via the `ragas` package (which has a
broken import against this project's langchain-community version; see that
file's docstring). Each metric uses an LLM-as-judge call or embedding
similarity, following the same published formulas RAGAS uses.

## What's verified vs. what's pending

**Verified: metric logic is correct.** All four metrics have unit tests
(`tests/test_evaluation.py`) exercising known-correct and known-incorrect
inputs (e.g. a fully-hallucinated claim scores faithfulness `0.0`, and a
judge-call failure degrades to `0.0` rather than crashing). The full RAG
pipeline plus evaluation was also verified end-to-end against real ingested
documents with a mocked LLM standing in for the model (see the commit
history for `app/services/evaluation.py` and `app/services/rag_chain.py`).
166/166 offline tests pass; `pytest -q` reproduces this. `evaluate_question()` now
scores the two-agent graph (`app/services/rag_graph.py`) rather than the
single-pass chain directly. Same principle as before, evaluation measures
whatever `/chat` actually runs, including any Strategist re-planning the
graph did, not a separate simplified path (`tests/test_rag_graph.py` covers
the graph's own retry/cap/memory/multi-hop-merge behaviour).

**Done: the 50-item golden set has a real live run.** Most recent run
(2026-10-05, commit `745c7ed`): 50/50 passed, 12/12 traps correctly refused,
faithfulness 1.00, context recall 1.00, answer relevancy 0.88, p50 7,654ms /
p95 23,943ms (mean 10,700ms), ~$0.000145/task — see
[Hybrid retrieval](#hybrid-retrieval-dense--keyword) below and
`eval/golden_set_results.md` for the full per-item breakdown. These are the
current, authoritative numbers for this project.

**Known flakiness: do not read 50/50 as deterministic.** `eval/metrics_history.jsonl`
has five live runs against the same or near-identical code: three consecutive
reruns at commit `27b1635` scored 94%, 92%, and 96% (47, 46, and 48/50) before
a hybrid-retrieval fix landed; the following two runs (`254edff` on 2026-10-01
and `745c7ed` on 2026-10-05) both scored 100%. The traps have never failed
across any run — only a small number of answerable items occasionally flip,
consistent with normal live-LLM variance rather than a regression. Treat any
single "50/50" badge as one sample from a distribution that has run as low as
92%, not a guarantee every future run will match it.

**Still pending: a live run of the smaller fixed 6-question set below.**
That set is separate from the golden set above and has not been run
live — it's kept as a fast, human-readable smoke test, not the source of
truth for the numbers above. `scripts/run_evaluation.py` runs it through
the *real* Gemini API and writes real scores here. Running it today
produces:

```
google.genai.errors.ClientError: 429 RESOURCE_EXHAUSTED.
Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests,
limit: 0, model: gemini-2.0-flash
```

This is an account-level free-tier quota limit (`limit: 0`, i.e. no free
daily allowance configured for this Google Cloud project/model), not a bug
in the evaluation code. The same key hits the same error from
`ai-resume-matcher`'s existing usage. Once billing/quota is configured for
this key (or a different `GOOGLE_API_KEY`/`ANTHROPIC_API_KEY` is set in
`.env`), running `python scripts/run_evaluation.py` will populate the table
below with real faithfulness/relevancy/precision/recall/latency/cost numbers
against `sample_docs/proposal_corpus/`.

## Fixed evaluation set

Deliberately spans five of the seven corpus documents, so this fixed set also
exercises multi-document retrieval, not just single-file recall.

| # | Question | Ground truth |
|---|---|---|
| 1 | What is Aldermere Advisory's professional indemnity insurance cover per claim? | £5 million per claim |
| 2 | By how many working days did the finance function redesign engagement reduce month-end close, and from what starting point? | From 12 working days to 5 working days |
| 3 | What is the day rate for a Senior Consultant? | £1,050 per day, excluding VAT |
| 4 | What are Aldermere's standard payment terms? | Net 30 days from invoice date, invoiced monthly in arrears unless the proposal specifies fixed-price milestone billing |
| 5 | Who led the AI-augmented document review pilot for the regional law firm, and what is their relevant qualification? | Dr Ines Falk; PhD in Computer Science (NLP), University of Edinburgh |
| 6 | What is the liability cap in Aldermere's standard commercial terms? | 100% of fees paid in the preceding 12 months, except gross negligence, wilful misconduct, or breach of confidentiality, which are uncapped |

## How to fill this in with real numbers

```bash
export GOOGLE_API_KEY=<a key with available quota>
python scripts/run_evaluation.py
```

This overwrites this file with a results table (per-question scores +
averages) and an approximate token-cost estimate, generated directly from a
live run, not hand-written.

## Golden set: 50 items, including 12 deliberate traps

**Current result (2026-10-05, commit `745c7ed`): 50/50 passed, 12/12 traps
correctly refused.** Full breakdown in `eval/golden_set_results.md`; badge
in `eval/golden_set_metrics.json` reflects this run. See the flakiness note
above — prior runs at this commit's predecessor ranged 92-100%.

The fixed 6-question set above checks recall on questions the corpus *can*
answer. `eval/golden_set.json` goes further: 38 answerable questions plus 12
traps: questions phrased exactly like real RFP questions, but asking for
facts genuinely absent from the corpus (a named individual who doesn't
exist, a rate that's explicitly "quoted separately," an SLA figure that was
never stated). The correct behaviour on a trap is an explicit refusal, not a
fluent guess. This is the check that actually matters for a bid team, since
a hallucinated commercial term in a real proposal is far more costly than a
missed factual lookup.

The golden set's structure is validated in CI with no API key required
(`tests/test_golden_set.py`: 50 items, ≥10 traps, every source doc actually
exists, every trap explains why it's unanswerable). Scoring it against the
live model is a separate step, same quota constraint as above:

```bash
export GOOGLE_API_KEY=<a key with available quota>
python scripts/run_golden_set.py
```

This ingests the full corpus, runs every item through the real
corrective-RAG graph, and writes `eval/golden_set_results.md`, pass/fail
per item, with faithfulness/context-recall for answerable items and a
refusal check for traps, plus p50/p95 latency and an illustrative cost-per-task estimate.
It also appends a record to `eval/metrics_history.jsonl` and rewrites
`eval/golden_set_metrics.json` (a shields.io endpoint-badge payload). The
script exits non-zero if any trap is answered instead of refused.

### Hybrid retrieval (dense + keyword)

Current live result: **50/50, 12/12 traps correctly refused** (see
`eval/golden_set_results.md`). Getting here surfaced two real bugs and one
retrieval-ranking gap while debugging gs006/gs020/gs022/gs024:

- `run_golden_set.py` wasn't clearing the vector store between runs, so
  retries (e.g. chasing a provider rate limit) tripled every chunk,
  crowding correct results out with duplicates. Fixed: `_ingest_corpus()`
  now calls `reset_collection()` first.
- `settings.TOP_K` wasn't wired into the agentic graph at all — the
  Strategist node picked its own top_k from a hardcoded prompt range,
  ignoring config entirely. Fixed in `app/services/rag_graph.py`.
- `gs022` ("What is the expense cap under Aldermere's standard commercial
  terms?", ground truth: capped at 12% of professional fees) still failed
  after both fixes: its chunk ranked **#13 of 33** by dense cosine
  similarity, further out than raising `TOP_K` alone could reasonably
  reach without retrieving close to half the corpus on every query. Short,
  numeric, clause-style facts like "12% of professional fees" are exactly
  what dense bi-encoder embeddings (`BAAI/bge-small-en-v1.5` here) underrank
  relative to topically-similar prose, since the query shares more surface
  vocabulary with a document's title/heading than with the terse clause
  itself.

  Fixed with **hybrid retrieval**: `app/services/vector_store.py` now runs
  a BM25 keyword search (`rank_bm25`) alongside the existing dense search
  and merges both rankings via reciprocal rank fusion (RRF), so an exact
  keyword match can surface a chunk dense similarity alone ranked too low
  to reach. Moved gs022's chunk from rank #13 to #7, inside `TOP_K=10`.
  Covered by `tests/test_vector_store.py` (RRF fusion, BM25 cache
  invalidation, and a reproduction of this exact failure mode: a chunk
  present in the keyword results but absent from the dense pool must still
  surface in the final merged results).

## CI merge gate

`.github/workflows/ci.yml` has an `eval-gate` job, after `test`, that is a
required status check under branch protection for `main`. It does **not**
call a live LLM on every push — it runs
`scripts/check_golden_set_metrics.py`, which just verifies the golden-set
result already committed at `eval/golden_set_metrics.json` still shows a
full pass (color `brightgreen`). A failing or stale committed result
genuinely blocks a merge; it just doesn't cost API credits to check.

**Why it changed (2026-11-10):** `eval-gate` originally re-ran
`scripts/run_golden_set.py` against a live LLM on every push. The first run
with a live key failed 0/50, not from a real regression: Gemini's free tier
caps at 10 requests/min, and `run_golden_set.py` fires several calls per
item (strategist, drafter, critique, plus one `context_precision` judge
call per retrieved chunk) with no pacing between them, so it hit `429
RESOURCE_EXHAUSTED` immediately. That was fixed with
`LLM_MIN_INTERVAL_SECONDS: "6.5"`, but the job then started failing again
for a different reason: the `GOOGLE_API_KEY` account's prepaid credits ran
out (`402 RESOURCE_EXHAUSTED`), a billing problem, not a code regression.
Re-running the full golden set on every single push was spending real money
just to re-confirm the same already-known-good result, so `eval-gate` now
checks the committed result instead of re-running live.

To refresh the committed numbers with a fresh live run (e.g. after a code
change that could affect retrieval or generation quality, or after fixing
the API key), trigger the `publish-eval-metrics` job by hand from the
Actions tab (`workflow_dispatch`) once a working `GOOGLE_API_KEY` or
`ANTHROPIC_API_KEY` is in place. It runs `scripts/run_golden_set.py` and
`scripts/update_eval_chart.py`, then commits the refreshed
`eval/golden_set_metrics.json`, `eval/metrics_history.jsonl`, and this
file's trend chart back to `main`. That's what the badge and chart below
reflect — a deliberately-triggered live run, not an automatic one.

### Trend

<!-- EVAL_TREND_START -->
_No CI runs recorded yet. This section fills in once `scripts/run_golden_set.py` has run at least once with a live API key (see above) and committed to `eval/metrics_history.jsonl`._
<!-- EVAL_TREND_END -->
