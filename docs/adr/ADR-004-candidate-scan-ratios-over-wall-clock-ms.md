# ADR-004: Candidate-Scan Ratios Over Absolute Wall-Clock Milliseconds

## Status
Accepted

## Context
Publishing raw retrieval latency in milliseconds (for example, "14.2 ms per query") measures the CI runner's CPU load and memory bus rather than the algorithm. A single noisy shared runner shifts wall-clock numbers and breaks machine-checked documentation receipts.

## Decision
Both `FlatCosineIndex` and `IVFCosineIndex` return the exact integer count of candidate vectors scored per query (`candidates_scored`). Published efficiency figures report the machine-independent **candidate-scan reduction ratio** (`total_flat_candidates / total_ann_candidates`) and chunk inflation ratio (`chunks / baseline_chunks`).

## Consequences
- Every efficiency metric in `docs/metrics.json` and `README.md` is 100% deterministic across machines and Python versions.
- Engineers can translate scan reduction directly to memory-bandwidth savings on their target FAISS or Vertex AI Search hardware.
- Hardware-specific SIMD/cache effects (such as AVX-512 quantized distance kernels) must still be benchmarked on production hosts.
