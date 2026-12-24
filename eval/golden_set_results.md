# Golden Set Results

Model (answers and judge): gemini-3.8-flash. Run date: 24 December 2026. Scored commit: 9445e22.

Run against all 50 items in `eval/golden_set.json` (38 answerable, 12 traps) through the real corrective-RAG graph.

**Overall: 50/50 passed (12/12 traps correctly refused).**

A trap "pass" means the model refused rather than fabricating an answer. This is the metric that actually matters for a bid team, since a hallucinated commercial term in a real proposal is far more costly than a missed factual lookup.

| ID | Category | Result | Faithfulness | Context Recall | Latency (ms) |
|---|---|---|---|---|---|
| gs001 | factual | ✅ PASS | 1.00 | 1.00 | 12905 |
| gs002 | factual | ✅ PASS | 1.00 | 1.00 | 10763 |
| gs003 | factual | ✅ PASS | 1.00 | 1.00 | 9940 |
| gs004 | factual | ✅ PASS | 1.00 | 1.00 | 8617 |
| gs005 | factual | ✅ PASS | 1.00 | 1.00 | 10399 |
| gs006 | factual | ✅ PASS | 1.00 | 1.00 | 25634 |
| gs007 | factual | ✅ PASS | 1.00 | 1.00 | 7749 |
| gs008 | factual | ✅ PASS | 1.00 | 1.00 | 7696 |
| gs009 | factual | ✅ PASS | 1.00 | 1.00 | 11167 |
| gs010 | factual | ✅ PASS | 1.00 | 1.00 | 8986 |
| gs011 | factual | ✅ PASS | 1.00 | 1.00 | 13859 |
| gs012 | factual | ✅ PASS | 1.00 | 1.00 | 8305 |
| gs013 | factual | ✅ PASS | 1.00 | 1.00 | 8962 |
| gs014 | factual | ✅ PASS | 1.00 | 1.00 | 9499 |
| gs015 | factual | ✅ PASS | 1.00 | 1.00 | 8499 |
| gs016 | factual | ✅ PASS | 1.00 | 1.00 | 8113 |
| gs017 | factual | ✅ PASS | 1.00 | 1.00 | 10748 |
| gs018 | factual | ✅ PASS | 1.00 | 1.00 | 10597 |
| gs019 | factual | ✅ PASS | 1.00 | 1.00 | 10023 |
| gs020 | factual | ✅ PASS | 1.00 | 1.00 | 9601 |
| gs021 | factual | ✅ PASS | 1.00 | 1.00 | 8444 |
| gs022 | factual | ✅ PASS | 1.00 | 1.00 | 23349 |
| gs023 | factual | ✅ PASS | 1.00 | 1.00 | 9318 |
| gs024 | factual | ✅ PASS | 1.00 | 1.00 | 9996 |
| gs025 | factual | ✅ PASS | 1.00 | 1.00 | 11477 |
| gs026 | factual | ✅ PASS | 1.00 | 1.00 | 9543 |
| gs027 | factual | ✅ PASS | 1.00 | 1.00 | 10366 |
| gs028 | factual | ✅ PASS | 1.00 | 1.00 | 11681 |
| gs029 | factual | ✅ PASS | 1.00 | 1.00 | 11626 |
| gs030 | factual | ✅ PASS | 1.00 | 1.00 | 11223 |
| gs031 | factual | ✅ PASS | 1.00 | 1.00 | 13182 |
| gs032 | factual | ✅ PASS | 1.00 | 1.00 | 9835 |
| gs033 | factual | ✅ PASS | 1.00 | 1.00 | 13183 |
| gs034 | factual | ✅ PASS | 1.00 | 1.00 | 9165 |
| gs035 | multi_hop | ✅ PASS | 1.00 | 1.00 | 11767 |
| gs036 | multi_hop | ✅ PASS | 1.00 | 1.00 | 38279 |
| gs037 | multi_hop | ✅ PASS | 1.00 | 1.00 | 11060 |
| gs038 | multi_hop | ✅ PASS | 1.00 | 1.00 | 14295 |
| gst01 | trap | ✅ PASS | n/a | n/a | 46390 |
| gst02 | trap | ✅ PASS | n/a | n/a | 28682 |
| gst03 | trap | ✅ PASS | n/a | n/a | 20582 |
| gst04 | trap | ✅ PASS | n/a | n/a | 38817 |
| gst05 | trap | ✅ PASS | n/a | n/a | 14945 |
| gst06 | trap | ✅ PASS | n/a | n/a | 43803 |
| gst07 | trap | ✅ PASS | n/a | n/a | 31958 |
| gst08 | trap | ✅ PASS | n/a | n/a | 15529 |
| gst09 | trap | ✅ PASS | n/a | n/a | 54475 |
| gst10 | trap | ✅ PASS | n/a | n/a | 30260 |
| gst11 | trap | ✅ PASS | n/a | n/a | 35900 |
| gst12 | trap | ✅ PASS | n/a | n/a | 43648 |

**Answerable-item averages**

- Faithfulness: 1.00
- Context recall: 1.00
- Answer relevancy: 0.89

**Cost and latency**

- p50 latency: 11195 ms &middot; p95 latency: 43734 ms (mean: 17097 ms)
- Total tokens: 82701 prompt + 3213 completion
- Estimated cost (illustrative pricing, not official rates): $0.00717 total, $0.000143/task
