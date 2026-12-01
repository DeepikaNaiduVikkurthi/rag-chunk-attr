<p align="center">
  <img src="docs/banner.svg" alt="rag-chunk-attr: Counterfactual Stage-Level Failure Attribution for RAG Pipelines" width="100%">
</p>

<p align="center">
  <a href="https://github.com/deepikanaiduv/rag-chunk-attr/actions/workflows/ci.yml"><img src="https://github.com/deepikanaiduv/rag-chunk-attr/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
  <a href="https://deepikanaiduv.github.io/rag-chunk-attr/"><img src="https://img.shields.io/badge/Interactive_Explorer-GitHub_Pages-38bdf8" alt="Interactive Explorer"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20|%203.12%20|%203.13-3776ab" alt="Python Versions">
  <img src="https://img.shields.io/badge/Tests-73_passed-22c55e" alt="Tests">
  <img src="https://img.shields.io/badge/Line_Coverage-98.85%25-16a34a" alt="Line Coverage">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748b" alt="MIT License"></a>
</p>

<p align="center">
  <strong>Counterfactual three-stage failure attribution for production RAG pipelines: separates chunk boundary splits, IVF ANN recall loss, retrieval ranking errors, and generator hallucinations without heuristic blame.</strong>
</p>

## The structural impossibility

An end-to-end RAG evaluation score (such as RAGAS faithfulness or DeepEval answer relevancy) collapses chunking, vector indexing, retrieval ranking, and LLM generation into a single aggregate number. No matter how carefully you read that score, it structurally **cannot** answer four operational questions:

1. When end-to-end accuracy drops, did the chunker split the evidence span, did approximate nearest-neighbor (ANN) quantization miss the right Voronoi cell, did a deprecated document outrank the active policy, or did the generator ignore valid context?
2. How many answers marked "faithful" by a lexical RAGAS-style gate are actually **false passes** quoting deprecated versions or hallucinating over topical traps?
3. When you fix chunking with overlap or sentence splitting, how much of that gain immediately leaks into **ANN recall loss** because index inflation spreads vectors across more clusters?
4. Given the size of your golden evaluation set, what error rate can you actually certify before hitting the **statistical resolution floor** (`1/N`)?

## The uncomfortable numbers

On the seeded **1,200 enterprise documents** (**2,544 baseline chunks**, **200 labeled queries**) benchmark under fixed 260-character chunking (`overlap=0`) and aggressive IVF search (`nprobe=1/32`):

- **46.5% exact pass** vs. **57.5% naive RAGAS**: the lexical faithfulness gate silently ships **38 false passes** (**19.0% false-pass rate**), including a **93.75% false-pass rate on version distractors** and a **33.33% false-pass rate on unanswerable traps**.
- **53 chunk-boundary losses** (**26.5% of all queries**) are the single largest failure bucket, meaning prompt tuning or upgrading the LLM cannot recover more than a quarter of all queries.
- Fixing chunking alone backfires under low `nprobe`: switching to `overlap=64` eliminates chunk splits (`53 -> 0`), yet **spikes to 42 ANN losses** at `nprobe=2`, leaving end-to-end accuracy almost flat.
- At 200 queries, the benchmark has a **0.5% resolution floor** (`1/200`). Certifying a 0.5% error SLA at 95% confidence requires **600 zero-error queries**, so this golden set **cannot** justify a sub-1% release gate.

Credibility receipt: **73 tests** passing at **98.85% line coverage**, zero mandatory runtime dependencies, and every figure above is re-verified directly against this document by `tools/check_numbers.py` in CI.

## Quickstart

Prerequisites: Python 3.11+ and `make` (no API keys, no cloud credentials, no network required).

```bash
git clone https://github.com/deepikanaiduv/rag-chunk-attr.git
cd rag-chunk-attr
python3 -m pip install --no-deps -e .

# Produce the headline baseline vs. remediated attribution table in one command
PYTHONPATH=src python3 -m rag_chunk_attr.cli audit --compare

# Run full offline verification: hygiene, AST lint, 73 tests + coverage, and README receipts
make verify
```

## 1. Counterfactual three-stage attribution (Exp 1)

Every query executes three deterministic passes: (1) end-to-end IVF ANN retrieval + generation, (2) exact flat cosine oracle over the identical chunks, and (3) unfragmented gold-passage injection directly into the generator. Combining stage flips with exact character-offset span checks (`evidence_span_intact`) partitions all 200 queries into five mutually exclusive buckets:

| Failure Stage | Count | Share of 200 Queries | Causal Proof |
| --- | ---: | ---: | --- |
| `PASS` | 93 | 46.50% | Passed end-to-end IVF ANN pipeline |
| `CHUNK_BOUNDARY_LOSS` | 53 | 26.50% | Failed flat oracle, passed gold injection, span split by chunker |
| `RETRIEVAL_RANK_LOSS` | 31 | 15.50% | Failed flat oracle, passed gold injection, span intact in chunk |
| `GENERATOR_FAITHFULNESS_LOSS` | 17 | 8.50% | Failed even when unfragmented gold passage was injected |
| `ANN_RECALL_LOSS` | 6 | 3.00% | Failed IVF ANN (`nprobe=1`), passed exact flat cosine oracle |

Baseline attribution counts: **53 chunk-boundary losses**, **31 retrieval-rank losses** (**15.5% retrieval-rank**), **17 generator losses** (**8.5% generator**), and **6 ANN recall losses** at **39.04x scan reduction** (`65.16` vs. `2,544.0` candidates scored per query).

## 2. IVF nprobe vs. candidate-scan reduction frontier (Exp 2)

To avoid runner-dependent wall-clock milliseconds (see [ADR-004](docs/adr/ADR-004-candidate-scan-ratios-over-wall-clock-ms.md)), both indexes report the exact integer count of candidate vectors scored per query. Sweeping `nprobe` across sentence-chunked documents (`2,841` chunks, `0` chunk-boundary losses) isolates the exact trade-off between ANN recall recovery and scan cost:

| IVF `nprobe` (of 32) | E2E Exact Pass | ANN Recall Loss | Avg Candidates Scored | Scan Reduction vs. Flat |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 53.0% | 38 | 75.80 | 37.48x |
| 2 | 56.0% | 30 | 123.89 | 22.93x |
| 4 | 59.0% | 24 | 267.42 | 10.62x |
| 8 | 66.5% | 9 | 576.41 | 4.93x |
| 16 | 67.5% | 7 | 1,315.92 | 2.16x |
| 32 | 71.0% | 0 | 2,873.00 | 0.99x |

Moving from `nprobe=1` (**38 ANN misses**) to `nprobe=8` lifts exact pass rate to **66.5% at nprobe=8** while retaining **4.93x scan savings**, compared to the **71.0% flat-oracle ceiling** at `nprobe=32`.

## 3. Chunking and overlap interaction with ANN quantization (Exp 3)

Fixing chunk splits inflates the number of indexed chunks, which changes IVF Voronoi cell density and forces joint retuning of `nprobe`:

| Configuration | Indexed Chunks | Inflation Ratio | E2E Exact Pass | Chunk Loss | ANN Loss | Scan Reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_0` (`nprobe=2`) | 2,544 | 1.00x | 49.5% | 53 | 0 | 24.58x |
| `overlap_64` (`nprobe=2`) | 3,382 | 1.33x | 51.5% | 0 | 42 | 24.39x |
| `overlap_128` (`nprobe=2`) | 3,622 | 1.42x | 68.5% | 0 | 11 | 26.70x |
| `sentence` (`nprobe=2`) | 2,841 | 1.12x | 56.0% | 0 | 30 | 22.93x |
| `overlap_128` (`nprobe=8`) | 3,622 | 1.42x | 73.0% | 0 | 2 | 6.27x |
| `sentence` (`nprobe=8`) | 2,841 | 1.12x | 66.5% | 0 | 9 | 4.93x |

The trade-off is explicit: `overlap_128` at `nprobe=8` achieves **73.0% exact pass at nprobe=8** (only 2 ANN misses), paying **1.42x chunk inflation** over the fixed baseline.

## 4. Adversarial false passes and statistical resolution floor (Exp 4)

A faithfulness-only metric checks whether the answer's tokens appear in retrieved context, not whether the retrieved context is the active revision or whether the question was answerable:

| Cohort | Queries | Exact Pass | Naive RAGAS Pass | False Passes | Cohort Floor (`1/N`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `standard` | 88 | 87.50% | 87.50% | 0 (0.00%) | 1.14% |
| `boundary_straddle` | 56 | 0.00% | 0.00% | 0 (0.00%) | 1.79% |
| `version_distractor` | 32 | 0.00% | 93.75% | 30 (93.75%) | 3.12% |
| `unanswerable_trap` | 24 | 66.67% | 33.33% | 8 (33.33%) | 4.17% |

Using the exact binomial Rule-of-Three bound (`ceil(-ln(1 - conf) / target_error)` at 95% confidence), 200 queries support only a 2.0% error target (150 queries needed). Certifying 1.0% requires 300 queries, 0.5% requires **600 zero-error queries**, and 0.1% requires 2,996 queries.

## Bugs the measurement found during this build

1. **Corpus-order bias in strided IVF centroid initialization:** The first implementation initialized IVF centroids using strided indexing (`(i * step) % n`). Because labeled query documents sat at the front of the corpus and background documents at the end, 22 of 24 centroids landed in background filler and baseline `ANN_RECALL_LOSS` read `0` even at `nprobe=2`. Replacing strided sampling with seeded random centroid sampling (`random.Random(seed).sample`) restored realistic Voronoi partitioning across all 32 clusters.
2. **Conflating retrieval ranking loss with chunk-boundary loss:** Naive two-stage attribution (flat fail + gold pass = chunking error) mislabeled 31 deprecated-version distractor failures as chunking bugs even though the active policy sentence was completely intact in a single chunk. Adding `evidence_span_intact` split `CHUNK_BOUNDARY_LOSS` (53) from `RETRIEVAL_RANK_LOSS` (31) (see [ADR-001](docs/adr/ADR-001-counterfactual-three-stage-attribution.md)).
3. **Non-monotonic `nprobe` reversal on version distractors:** On `fixed` chunking, raising `nprobe` from `4` (`50.0%` E2E) to `16` (`49.5%` E2E) caused 1 query to regress. Lower `nprobe` had accidentally missed the cluster containing a higher-scoring deprecated distractor; probing more clusters pulled the distractor back into rank 1.

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Counterfactual Three-Stage RAG Attribution Architecture" width="100%">
</p>

```mermaid-source
flowchart LR
  C[Seeded Corpus<br/>1200 Docs / 200 Queries] --> S1[Stage 1: E2E IVF ANN]
  S1 -->|Fail| S2[Stage 2: Exact Flat Oracle]
  S2 -->|Flip to Pass| ANN[ANN_RECALL_LOSS]
  S2 -->|Still Fail| S3[Stage 3: Gold Injection]
  S3 -->|Still Fail| GEN[GENERATOR_FAITHFULNESS_LOSS]
  S3 -->|Flip to Pass| CHK{Evidence Span Intact?}
  CHK -->|No| BND[CHUNK_BOUNDARY_LOSS]
  CHK -->|Yes| RNK[RETRIEVAL_RANK_LOSS]
```

## Evidence and interactive explorer

- **Interactive GitHub Pages Explorer:** Open [`docs/index.html`](https://deepikanaiduv.github.io/rag-chunk-attr/) for a zero-CDN browser explorer backed by the committed JSON receipts.
- **Optional Local Streamlit App:** Run `streamlit run app/streamlit_app.py` (when `[ui]` extra is installed) to slice the committed experiment outputs locally.

<p align="center">
  <img src="docs/charts/attribution_breakdown.png" alt="Baseline Counterfactual Attribution Breakdown" width="49%">
  <img src="docs/charts/recall_scan_frontier.png" alt="IVF nprobe vs Candidate Scan Reduction Frontier" width="49%">
</p>

<p align="center">
  <img src="docs/video/demo.gif" alt="Terminal replay of rag-chunk-attr CLI and receipt verifier" width="90%">
</p>

*The GIF above is a deterministic replay of real captured stdout paced by measured wall time ([MP4 version](docs/video/demo.mp4), [command manifest with exit codes](docs/video/manifest.json)).*

## The benchmark corpus

The seeded generator (`src/rag_chunk_attr/corpus.py`) builds 1,200 enterprise runbooks and 200 queries across four cohorts designed to expose real production traps:

- `standard` (88 queries): clean evidence spans inside the opening window.
- `boundary_straddle` (56 queries): evidence clauses placed deliberately across character offset 260 so fixed-window chunking separates the policy code from its numeric cap.
- `version_distractor` (32 queries): active v2 policies paired with deprecated v1 archives carrying higher lexical overlap with the query.
- `unanswerable_trap` (24 queries): topically matching memos explicitly lacking the requested penalty figure, testing generator abstention and lexical faithfulness leakage.

## What this cannot measure

Recorded in full in [ADR-005](docs/adr/ADR-005-offline-measurement-boundary.md):

- **Verified offline:** Counterfactual stage-separation logic, mutually exclusive root-cause accounting, span-integrity detection, IVF Voronoi interaction under chunk inflation, lexical RAGAS false-pass mechanics on deprecated documents, and binomial resolution-floor arithmetic.
- **Requires live Vertex AI Embeddings / Sentence Transformers + FAISS / Vertex AI Search:** Semantic recall on zero-overlap paraphrases, real HNSW/IVF-PQ recall curves on 50K+ production embeddings, and hardware-specific p99 millisecond latency.
- **Requires live Gemini / GPT-4 inference:** Prompt-sensitivity variance, long-context attention decay, and non-deterministic hallucination rates at non-zero temperatures.

## Layout, exit codes, and reproduction

```text
rag-chunk-attr/
├── config/default_policy.json   # Corpus, chunking, IVF, and SLA thresholds
├── sql/                         # SQLite/BigQuery-compatible schema and analytical views
├── src/rag_chunk_attr/          # Core zero-dependency engine, CLI, SQLite store, wire adapters
├── experiments/                 # 4 deterministic experiments writing docs/experiments/*.json
├── tests/                       # 73 property-named tests (98.85% line coverage)
├── tools/                       # AST linter, coverage runner, receipts, hygiene, evidence gen
├── app/streamlit_app.py         # Optional local Streamlit diagnostic UI
└── docs/                        # Committed SVGs, charts, replay, ADRs, metrics, Pages explorer
```

CLI exit codes (`python3 -m rag_chunk_attr.cli audit`):
- `0`: Audit completed and met all configured gates.
- `2`: Audit completed, but `--min-e2e-pass` gate tripped (the tool answered "no").
- `3`: Invalid CLI arguments or policy validation failure (the tool failed to run).

Make targets: `make hygiene`, `make lint`, `make test`, `make experiments`, `make receipts`, `make evidence`, and `make verify`. `tools/check_numbers.py` matches anchored phrases directly inside `README.md` (never bare digits and never concatenated with `CHANGELOG.md`), so mutating any published number fails the build immediately.

## Tech stack and Architecture Decision Records

| Component | Role in `rag-chunk-attr` | Why chosen here |
| --- | --- | --- |
| Python 3.11+ stdlib | Core attribution, IVF index, SHA-256 embedder | Zero-dependency offline execution across Python 3.11 to 3.13 CI matrices |
| SQLite + SQL views | Persistent attribution tables and cohort views | Portable analytical SQL (`sql/schema.sql`) mirroring BigQuery/Redshift schemas |
| Wire adapters (`adapters.py`) | Vertex AI Search, GPT-4, FAISS, Sentence Transformers | Validation-before-import contracts that stay testable without optional extras |
| `tools/run_tests.py` + `check_lint.py` | Unit tests, AST line coverage, 100-char lint | Reproducible JUnit XML and coverage JSON in air-gapped environments |
| Matplotlib + Pillow + ffmpeg | Charts, 1280x640 social card, terminal replay | Regenerable evidence tied directly to committed `docs/metrics.json` |

ADRs:
- [ADR-001: Counterfactual Three-Stage Attribution Over Heuristic Blame](docs/adr/ADR-001-counterfactual-three-stage-attribution.md)
- [ADR-002: Deterministic SHA-256 Signed Projection Embeddings for Offline Reproducibility](docs/adr/ADR-002-deterministic-hash-projection-embeddings.md)
- [ADR-003: Boring Standard-Library Core with Validation-Before-Import Adapters](docs/adr/ADR-003-boring-stdlib-core-and-optional-adapters.md)
- [ADR-004: Candidate-Scan Ratios Over Absolute Wall-Clock Milliseconds](docs/adr/ADR-004-candidate-scan-ratios-over-wall-clock-ms.md)
- [ADR-005: Offline Measurement Boundary and What Requires Live Cloud Inference](docs/adr/ADR-005-offline-measurement-boundary.md)

## The Pivot and future work

**Intentionally out of scope (The Pivot):** Live hybrid reranking (BM25 + dense cross-encoder) and metadata version-filtering are excluded from v1 because this tool's job is to *diagnose* retrieval rank loss rather than mask it. Trigger condition to add a reranker module: when `RETRIEVAL_RANK_LOSS` remains above 10% after metadata status filtering (`status = active`) is enabled in Vertex AI Search or FAISS metadata filters.

Next steps for v2:
- Plug `adapters.build_vertex_ai_search_request` and `adapters.build_openai_gpt4_request` into a shadow-traffic replay job over 600+ sampled production queries to clear the 0.5% SLA resolution floor.
- Add HNSW (`efSearch`) sweep support alongside IVF `nprobe` for comparing graph vs. inverted-list scan ratios.
- First metric to watch in production: weekly `false_pass_rate_pct` on sampled human-labeled queries alongside `RETRIEVAL_RANK_LOSS` share after document schema updates.
