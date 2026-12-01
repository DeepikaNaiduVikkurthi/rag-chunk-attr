# ADR-002: Deterministic SHA-256 Signed Projection Embeddings for Offline Reproducibility

## Status
Accepted

## Context
Real dense bi-encoders (Vertex AI Embeddings, Sentence Transformers, BERT) require either live cloud API credentials or multi-hundred-megabyte model weight downloads, and floating-point reductions across GPU/CPU BLAS builds can shift tie-breaks between CI runners. Meanwhile, Python's built-in `hash()` changes across processes whenever `PYTHONHASHSEED` is randomized.

## Decision
The offline core uses a deterministic SHA-256 signed random-projection encoder (`DeterministicEmbedder`) over unigrams and bigrams, L2-normalized to unit length. Optional Sentence Transformers encoding lives behind `adapters.encode_with_sentence_transformers`, which validates inputs before importing the optional package.

## Consequences
- Bit-identical dense vectors and cluster assignments across Python 3.11, 3.12, 3.13, Linux, macOS, and Windows with zero network access.
- Preserves realistic lexical/semantic similarity and IVF Voronoi partitioning behavior for attribution experiments.
- Does not capture deep neural paraphrasing or cross-lingual synonyms; this boundary is documented explicitly in ADR-005.
