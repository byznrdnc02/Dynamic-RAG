# Dynamic RAG

**Rule-based retrieval strategy selection for academic PDF question answering**

Dynamic RAG routes each English question to Dense, Hybrid, or Hybrid + Reranking within a known source paper. The frozen router, `rerank_keywords_6`, uses eight query features. It runs before retrieval and requires no generator call. The study compares the policy with fixed and random baselines on the same pool of generated answers.

This is a research companion for an unpublished manuscript by Beyza Nur Dinç, Emine Baş, and Muhammed Abdulhamid Karabıyık. This public repository contains the reviewed, content-free research companion. The authors have yet to assign a license.

## Architecture

![Dynamic RAG architecture](assets/architecture.svg)

One candidate paper is supplied for each question. The CPU pipeline extracts page text with PyMuPDF and splits it into 1,000-character chunks with 200-character overlap. Dense retrieval ranks normalized 384-dimensional MiniLM embeddings by inner product in FAISS IndexFlatIP. Hybrid uses equal weights for per-paper min–max normalized Dense and BM25 scores. The reranking route scores the first 20 Hybrid candidates with a MiniLM cross-encoder. Each route returns up to 8 chunks.

![Frozen router decision flow](assets/decision-flow.svg)

The [frozen settings](configs/router.json) record the original artifact digests and the checksums of the three unchanged feature and rule modules. The small [release entry point](router/frozen.py) extracts the frozen execution function from the training script. Features, inclusive thresholds, priority and relation-ablated reclassification are preserved. The 6-content-word gate applies only when a reranking rule has fired.

## Results

| Split | Papers | Questions | Responses | Valid metric links |
| --- | ---: | ---: | ---: | ---: |
| Training | 9 | 45 | 405 | 2,426 / 2,430 |
| Validation | 3 | 15 | 135 | 810 / 810 |
| Historical internal test | 3 | 15 | 135 | 810 / 810 |
| Held-out external evaluation | 6 | 30 | 270 | 1,618 / 1,620 |
| Total | 21 | 105 | 945 | 5,664 / 5,670 |

On the held-out external evaluation, Dynamic RAG scored **0.9665** on Faithfulness versus **0.9831** for Always Rerank. The paired paper-macro difference was **−0.0166** across 88 valid question–model pairs. The descriptive 95% paper-cluster bootstrap interval **[−0.0263, −0.0099]** crossed the predefined −0.02 loss tolerance, so statistical non-inferiority was not established.

| External comparison with Always Rerank | Always Rerank | Dynamic RAG | Change |
| --- | ---: | ---: | ---: |
| Mean local computation, 88 valid pairs | 4.2856 s | 0.7538 s | 82.41% lower |
| Mean end-to-end latency, 89 valid live pairs | 7.995 s | 6.779 s | 15.20% lower |
| End-to-end p95, same live window | 14.591 s | 17.352 s | Higher |

Against Always Dense, Always Hybrid, Uniform Random and Matched Random, external Faithfulness point differences were +0.0227, +0.0163, +0.0075 and +0.0138. All four intervals included zero. The final router and rules-v2 chose the same routes on all 30 external questions, so this evaluation did not isolate a benefit from the six-word gate. Gains in local computation do not establish API cost savings. Dense and Hybrid live timings were collected in a different window from Dynamic RAG and Always Rerank.

The scope is English questions on a known, single academic PDF. The historical internal test was inspected in prior work. Historical access to the external set was not independently verified. Independent expert, gold-context and unanswerable-question assessments remain pending. Faithfulness measures grounding in the supplied context. The supplementary automated correctness rubric addresses a separate question and is not expert validation.

The [archived comparisons](results/paired_comparisons.csv), [bootstrap intervals](results/paper_bootstrap_ci.csv), [missing-score bounds](results/nan_bounds.csv) and [supplementary tables](results/supplementary_tables.csv) provide the underlying results. See the [reproducibility guide](docs/REPRODUCIBILITY.md) for statistical and data conventions and the [release verification log](docs/VERIFICATION.md) for the checks run on this package.

## Installation

Use **Python 3.12**. The commands are run from the repository root. For Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pip check
```

On POSIX, use `python3.12 -m venv .venv` and `source .venv/bin/activate`. [requirements.txt](requirements.txt) lists direct dependencies and [requirements.lock](requirements.lock) records the study environment. The package and local checks were validated on Windows. The CPU retrieval commands need access to the pinned model weights, either from a local Hugging Face cache or by explicitly allowing a download. Routing, integrity checks and score replay use no model weights.

## Quick start

```text
python main.py route "How do attention and recurrence compare in this architecture?"
python -m validation.release
python -m unittest discover -s tests -v
```

For local retrieval, use a PDF you have permission to process. This runs the retrieved context through a mock generator and reports chunk IDs, timings, and context and prompt hashes. Omit `--allow-model-download` on a machine that already has the pinned weights cached.

```text
python main.py retrieve --pdf .local/paper.pdf --paper DEMO --question "What is the main contribution?" --method dynamic --mock-answer --allow-model-download
```

## Prepare the study data locally

The [corpus manifest](data/corpus_manifest.json) lists all 21 paper IDs, fixed split assignments, publication links, recorded PDF filenames and exact byte hashes. Obtain authorized PDFs separately. Publisher and preprint URLs may serve different editions. Use `check-pdfs` to check exact files and report discrepancies. Keep PDFs and licensed or restricted question data in `.local/` or outside the repository.

```text
python main.py check-pdfs .local/pdfs
python -m experiments.plan examples/questions.ndjson --pdf-dir .local/pdfs --output .local/demo_plan.jsonl
```

The planning command enumerates three methods × three models per question and applies the frozen router. The example question is newly authored for software testing. To replay retrieval with your own authorized records, use the same [NDJSON schema](examples/questions.ndjson), the original paper IDs, and the correct fixed split when supplied. Add `--retrieve` after the exact PDFs and both model revisions are cached. This option performs real CPU retrieval and mock generation, preserves one paper index in memory, and reuses a question–method context across the three model conditions.

## Reproduce the archived analysis without API access

```text
python -m analysis.reproduce --output .local/reproduced --verify-archive
python -m analysis.figures --output .local/figures
```

The statistical command recomputes the paper-level effects, all 168 bootstrap intervals and Oracle diagnostics. The verification mode checks the intervals and 882 per-paper comparison rows against the sealed exports. The figure command renders editable SVG text for the Faithfulness forest plot, quality–local-time comparison and separate live timing windows. Supplemental result exports, stratified comparisons and missing-score analyses are included as recorded outputs.

Raw PDFs, study question and reference text, model responses, API payloads and judge prompts with embedded inputs are omitted. Consequently, these commands reproduce the **archived score analysis** and exercise the software on authorized local inputs. End-to-end regeneration of the original score pool requires the authors' authorized data and run inputs, plus current provider access and an approved budget.

## Implementation

| Module | Responsibility |
| --- | --- |
| [router/](router/) | Frozen rule-based routing and rules-v2 control |
| [retrieval/](retrieval/) | PDF chunking, CPU embeddings, FAISS/BM25 fusion and reranking |
| [generation/](generation/) | Prompting support, mock transport and budgeted OpenRouter integration |
| [evaluation/](evaluation/) | RAGAS and TruLens adapters, metric contracts and context cache |
| [experiments/](experiments/) | Offline plan and local retrieval replay |
| [analysis/](analysis/) | Policy replay, clustered inference and figure regeneration |
| [results/](results/) | Content-free research records and archived result tables |
| [provenance/](provenance/) | Input provenance and release SHA-256 inventory |

All runnable examples use a zero live budget or a mock transport. Historical endpoint tags and rates in [endpoints.json](configs/endpoints.json) document the study, and should not be treated as current prices or availability. The main protocol sent `max_tokens=4096` for generation and `2048` for judging, with `temperature=0`, `top_p=1` and fallback disabled. Identical server-side temperature behavior, including DeepSeek's, could not be verified.

## Attribution and sharing

Refer to the work as *Akademik PDF Soru-Cevaplama Sistemleri için Kural Tabanlı Dinamik Bilgi Getirme Stratejisi Seçimi*, unpublished manuscript, by Beyza Nur Dinç, Emine Baş, and Muhammed Abdulhamid Karabıyık. A DOI and publication venue have not been assigned in this repository. The authors retain the licensing decision. The layout takes organizational inspiration from the benchmark below. No code or prose was imported from it. [RAGRouter-Bench](https://github.com/ziqiwang0908/RAGRouter-Bench)


