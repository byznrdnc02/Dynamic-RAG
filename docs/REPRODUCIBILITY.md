# Reproducibility and release boundaries

## Archive contract

- The four canonical splits are kept separate. Each question has three fixed-method contexts and three generator conditions. The generator and score tables join on split, question ID, model, method and record ID.
- `scores.csv` contains 5,670 links. The six invalid rows retain their state with empty scores. No judge prompts, errors containing response bodies, or source excerpts are present.
- A repeated context-based score is not another independent observation. Context Recall and Context Relevance are deduplicated within a question–method pair via the same recorded observation ID. Answer metrics use question–model units.
- Fixed policies select their method. Uniform Random assigns one third to each method. Matched Random uses the split-level method frequencies of the relevant router. A positive-weight missing score invalidates the corresponding expected score. Analysis only compares pairs for which both policy scores are present.
- The paired effect is the mean within each paper, followed by the equal-weight mean across papers. The 95% cluster interval resamples papers 10,000 times with seed 20261209. The external set has six papers. The intervals are descriptive.
- Oracle scores only complete cells, counts unique and tied maxima and computes the difference from the best observed fixed strategy. This is a hindsight reference. `nan_bounds.csv` retains the archived sensitivity analysis and leaves the original missing scores unchanged.

## Historical serving protocol

| Role | Model ID | Archived OpenRouter endpoint |
| --- | --- | --- |
| Generator | google/gemini-3.8-flash | google-ai-studio |
| Generator | meta-llama/llama-3.3-70b-instruct | deepinfra/turbo |
| Generator | deepseek/deepseek-v4.1-flash-1017 | deepinfra/fp8 |
| Judge | openai/gpt-4.1-mini | openai |

The production parameters and exact model revisions are recorded in [experiment.json](../configs/experiment.json). SHA-256 identifiers in the generation projection make it possible to check context equivalence across generators and identify the common prompt template. Completion and reasoning counters are stored independently and should not be added. The evaluation adapter documents the three RAGAS and three TruLens metrics, model-independent context caching and strict RAGAS JSON-schema handling. Human evaluation is outside the scope of the current results.

The release provides a mock and offline execution path. The historical orchestration, raw response bodies, full SQLite ledgers, credentials, manuscripts with comments, and material with unverified redistribution rights remain outside the release. The preserved original transport interface has an explicit positive-budget approval guard. The shipped budget setting is zero. Enabling a new paid run requires a separate authorized protocol, fresh provider checks and a dedicated private workspace.

## Result inventory

| File | Scope |
| --- | --- |
| `routes.csv` | 105 question IDs, both policy choices, and offline query/category labels |
| `generation_metadata.csv` | 945 accepted responses projected to hashes, usage, cost, endpoint and latency |
| `scores.csv` | 5,670 score links for six metrics, including six invalid observations |
| `paper_bootstrap_ci.csv`, `paired_paper_deltas.csv` | Canonical effect sizes and uncertainty |
| `paired_comparisons.csv`, `pareto_fronts.csv` | Archived stratified comparisons and local-time frontiers |
| `oracle_summary.csv`, `nan_bounds.csv` | Archived diagnostic tables |
| `supplementary_tables.csv` | No-RAG, evaluator repeatability and separate timing windows |
| `judge_repeat_scores.csv`, `live_latency_scores.csv` | Projected repeat and timing records |

[Source provenance](../provenance/sources.json) links each release table to input digests. The frozen source digest in [router.json](../configs/router.json) refers to the original file, whose Windows-specific paths are omitted from the release projection. [The release inventory](../provenance/release_sha256.json) authenticates the actual files in this checkout. `.gitattributes` disables newline rewriting to retain artifact hashes across clones.

## Sharing with reviewers

The public repository contains the author-approved release package. No license has been assigned to the source code, derived metrics or figures. The source PDFs, question/reference bundle and reviewer annotations have separate availability and rights. Repository privacy does not authorize redistribution of those materials.

