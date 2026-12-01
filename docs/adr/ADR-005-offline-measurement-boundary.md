# ADR-005: Offline Measurement Boundary and What Requires Live Cloud Inference

## Status
Accepted

## Context
An honest evaluation harness must state which claims hold identically on an offline fixture and which claims strictly require live cloud models and production indexes. Overstating fixture results as production guarantees erodes trust during architecture review.

## Decision
Record the exact boundary between verified offline claims and live-service claims:
1. **Survives the offline fixture identically:** Counterfactual stage-separation logic, mutually exclusive root-cause accounting, chunk-boundary span-integrity detection, IVF Voronoi interaction when chunk count inflates, lexical RAGAS false-pass mechanics on deprecated documents, and binomial resolution-floor arithmetic (`1/N` and Rule-of-Three SLA sample sizing).
2. **Requires live Vertex AI Embeddings / Sentence Transformers + FAISS / Vertex AI Search:** Semantic recall on paraphrased queries with zero lexical overlap, real HNSW/IVF-PQ recall curves on 50K+ production embeddings, and hardware-specific p99 latency in milliseconds.
3. **Requires live Gemini / GPT-4 inference:** Prompt-sensitivity variance, long-context "lost in the middle" degradation, and non-deterministic hallucination rates under production temperatures.

## Consequences
- Reviewers know immediately what this repository proves offline and what must be re-measured after plugging in the Vertex AI Search and GPT-4 wire adapters.
- Prevents false confidence from small golden sets by surfacing that 200 queries cannot certify a 0.5% error SLA at 95% confidence (600 zero-error queries required).
