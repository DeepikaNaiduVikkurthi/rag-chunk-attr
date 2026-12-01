# ADR-001: Counterfactual Three-Stage Attribution Over Heuristic Blame

## Status
Accepted

## Context
Standard RAG evaluation frameworks (RAGAS, DeepEval) score an answer against retrieved chunks and report aggregate faithfulness or answer relevancy. When an end-to-end score drops, teams cannot tell from the aggregate score whether to fix chunking, tune ANN recall (`nprobe`), improve ranking/filtering, or rewrite prompts. Heuristic blame (such as checking whether the gold document ID appears anywhere in top-k) still conflates intact-span ranking misses with literal chunk-boundary splits.

## Decision
Every query executes three controlled counterfactual passes against an exact oracle:
1. **Stage 1 (E2E IVF ANN):** Run the production chunker, coarse-quantized IVF index, and generator.
2. **Stage 2 (Flat Oracle):** Replace only the ANN index with exact brute-force cosine search over the identical chunk set. Queries that flip from FAIL to PASS are causally assigned to `ANN_RECALL_LOSS`.
3. **Stage 3 (Gold Passage Injection):** Inject the unfragmented gold passage directly into the generator. Queries that fail Stage 2 yet pass Stage 3 are checked against exact character offsets (`evidence_span_intact`): split spans map to `CHUNK_BOUNDARY_LOSS`, while intact spans map to `RETRIEVAL_RANK_LOSS`. Queries that fail even Stage 3 map to `GENERATOR_FAITHFULNESS_LOSS`.

## Consequences
- Every failure lands in exactly one mutually exclusive bucket whose root cause is causally verified rather than guessed.
- Separating `CHUNK_BOUNDARY_LOSS` from `RETRIEVAL_RANK_LOSS` exposed a real failure mode on deprecated version distractors that naive two-stage checks misattributed to chunking.
- Requires labeled gold evidence spans on the evaluation fixture; unlabeled production traffic cannot run Stage 3 without sampled human annotations.
