# Changelog

All notable architectural milestones and measured benchmarks for `rag-chunk-attr`.

## [1.0.0] - 2026-12-02
### Added
- Committed visual evidence pipeline (`tools/generate_evidence.py`) generating `docs/banner.svg`, light-background `docs/architecture.svg`, matplotlib benchmark charts, 1280x640 OpenGraph social card (`assets/social-preview.png`), real terminal replay (`docs/video/demo.gif`, `docs/video/demo.mp4`, `docs/video/manifest.json`), and zero-CDN GitHub Pages explorer (`docs/index.html`).
- Five Architecture Decision Records (`ADR-001` through `ADR-005`) documenting counterfactual stage separation, SHA-256 deterministic embeddings, stdlib-first adapter boundaries, machine-independent scan ratios, and the offline measurement boundary.
- Full `README.md` with every published metric guarded directly by anchored phrases in `tools/check_numbers.py`.

## [0.3.0] - 2026-12-02
### Added
- `tools/collect_metrics.py`, `tools/check_numbers.py`, and `tools/check_repo_hygiene.py`.
- Cross-version Python 3.11, 3.12, and 3.13 GitHub Actions CI matrix verifying hygiene, AST lint, unit coverage, and committed receipts without optional extras.

## [0.2.0] - 2026-12-02
### Added
- 73 property-named unit tests reaching 98.85% line coverage via zero-dependency `tools/run_tests.py`.
- Four deterministic experiments (`exp1` through `exp4`) measuring stage shares, IVF `nprobe` frontier, chunking/overlap interactions, and adversarial false-pass leakage.

## [0.1.0] - 2026-12-02
### Added
- Core counterfactual three-stage RAG attribution engine (`IVF ANN -> Flat Oracle -> Gold Injection`), SQLite schema/views (`sql/schema.sql`, `sql/attribution_views.sql`), offline wire adapters (`Vertex AI Search`, `OpenAI GPT-4`, `FAISS`, `Sentence Transformers`), and CLI comparison mode.
### Fixed
- Replaced strided IVF centroid initialization with seeded random sampling after observing corpus-order bias concentrating query documents into two clusters.
- Separated `RETRIEVAL_RANK_LOSS` from `CHUNK_BOUNDARY_LOSS` using exact character-span integrity checks so deprecated version distractors are not misattributed to chunking.
