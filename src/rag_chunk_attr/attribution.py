"""Counterfactual three-stage RAG failure attribution and resolution-floor math.

An aggregate RAG score cannot separate chunking, ANN index recall, retrieval
ranking, and generation failures. This module runs three controlled passes
over every query (IVF ANN -> Exact Flat Oracle -> Gold Passage Injection) and
assigns each failure to a mutually exclusive, causally verified stage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from rag_chunk_attr.chunker import chunk_corpus, evidence_span_intact
from rag_chunk_attr.config import AuditPolicy
from rag_chunk_attr.corpus import BenchmarkCorpus, generate_corpus
from rag_chunk_attr.embeddings import DeterministicEmbedder
from rag_chunk_attr.evaluator import (
    exact_answer_passes,
    lexical_faithfulness_score,
    naive_ragas_passes,
)
from rag_chunk_attr.index import FlatCosineIndex, IVFCosineIndex
from rag_chunk_attr.pipeline import PolicyBoundGenerator


class FailureStage(str, Enum):
    """Mutually exclusive counterfactual attribution buckets."""

    PASS = "PASS"
    ANN_RECALL_LOSS = "ANN_RECALL_LOSS"
    CHUNK_BOUNDARY_LOSS = "CHUNK_BOUNDARY_LOSS"
    RETRIEVAL_RANK_LOSS = "RETRIEVAL_RANK_LOSS"
    GENERATOR_FAITHFULNESS_LOSS = "GENERATOR_FAITHFULNESS_LOSS"


@dataclass(frozen=True)
class QueryAttribution:
    """Per-query counterfactual trace across all three execution stages."""

    query_id: str
    cohort: str
    is_answerable: bool
    e2e_passed: bool
    flat_oracle_passed: bool
    gold_injection_passed: bool
    evidence_split_by_chunker: bool
    lexical_faithfulness: float
    naive_ragas_passed: bool
    ann_candidates_scored: int
    flat_candidates_scored: int
    failure_stage: FailureStage


@dataclass(frozen=True)
class AttributionReport:
    """Aggregated stage breakdown, scan ratios, and statistical resolution bounds."""

    policy: AuditPolicy
    num_documents: int
    num_chunks: int
    num_queries: int
    stage_counts: dict[str, int]
    stage_shares_pct: dict[str, float]
    e2e_pass_rate_pct: float
    flat_oracle_pass_rate_pct: float
    gold_injection_pass_rate_pct: float
    naive_ragas_pass_rate_pct: float
    false_pass_count: int
    false_pass_rate_pct: float
    avg_ann_candidates: float
    avg_flat_candidates: float
    scan_reduction_ratio: float
    resolution_floor_pct: float
    required_queries_for_sla: int
    records: tuple[QueryAttribution, ...]


def resolution_floor_pct(sample_size: int) -> float:
    """Return 1/N as a percentage, the smallest rate a sample of size N resolves."""
    if sample_size < 1:
        raise ValueError("sample_size must be >= 1")
    return round(100.0 / sample_size, 4)


def required_sample_size(
    target_error_rate: float,
    confidence_level: float = 0.95,
) -> int:
    """Compute exact binomial zero-error sample size: ceil(-ln(1-conf) / rate)."""
    if not (0.0 < target_error_rate < 1.0):
        raise ValueError("target_error_rate must be in (0, 1)")
    if not (0.5 <= confidence_level < 1.0):
        raise ValueError("confidence_level must be in [0.5, 1.0)")
    return math.ceil(-math.log(1.0 - confidence_level) / target_error_rate)


def _classify_stage(
    *,
    e2e_passed: bool,
    flat_passed: bool,
    gold_passed: bool,
    evidence_split: bool,
) -> FailureStage:
    """Assign mutually exclusive root cause from the three counterfactual runs."""
    if e2e_passed:
        return FailureStage.PASS
    if flat_passed:
        return FailureStage.ANN_RECALL_LOSS
    if gold_passed:
        if evidence_split:
            return FailureStage.CHUNK_BOUNDARY_LOSS
        return FailureStage.RETRIEVAL_RANK_LOSS
    return FailureStage.GENERATOR_FAITHFULNESS_LOSS


def run_counterfactual_audit(
    policy: AuditPolicy,
    corpus: BenchmarkCorpus | None = None,
) -> AttributionReport:
    """Execute the full three-stage counterfactual RAG attribution audit."""
    policy.validate()
    bench = corpus if corpus is not None else generate_corpus(policy.corpus, seed=policy.seed)
    chunks = chunk_corpus(bench.documents, policy.chunking)

    embedder = DeterministicEmbedder(policy.embeddings, seed=policy.seed)
    chunk_vecs = embedder.embed_batch([c.text for c in chunks])

    flat_index = FlatCosineIndex(chunks, chunk_vecs)
    ivf_index = IVFCosineIndex(chunks, chunk_vecs, num_clusters=policy.index.num_clusters)
    generator = PolicyBoundGenerator()

    records: list[QueryAttribution] = []
    stage_counts: dict[str, int] = {stage.value: 0 for stage in FailureStage}

    for query in bench.queries:
        q_vec = embedder.embed(query.question)

        # Stage 1: End-to-end quantized IVF retrieval + generation.
        ann_res = ivf_index.search(q_vec, top_k=policy.index.top_k, nprobe=policy.index.nprobe)
        ann_passages = [hit.chunk.text for hit in ann_res.hits]
        e2e_out = generator.generate(query, ann_passages)
        e2e_ok = exact_answer_passes(query, e2e_out)

        # Stage 2: Exact flat cosine oracle over the identical chunk set.
        flat_res = flat_index.search(q_vec, top_k=policy.index.top_k)
        flat_passages = [hit.chunk.text for hit in flat_res.hits]
        flat_out = generator.generate(query, flat_passages)
        flat_ok = exact_answer_passes(query, flat_out)

        # Stage 3: Gold unfragmented evidence injected directly into generator.
        gold_passages = [query.gold_passage] if query.gold_passage else []
        gold_out = generator.generate(query, gold_passages)
        gold_ok = exact_answer_passes(query, gold_out)

        if (
            query.is_answerable
            and query.gold_doc_id is not None
            and query.gold_span_start is not None
            and query.gold_span_end is not None
        ):
            span_intact = evidence_span_intact(
                chunks,
                query.gold_doc_id,
                query.gold_span_start,
                query.gold_span_end,
            )
            evidence_split = not span_intact
        else:
            evidence_split = False

        stage = _classify_stage(
            e2e_passed=e2e_ok,
            flat_passed=flat_ok,
            gold_passed=gold_ok,
            evidence_split=evidence_split,
        )
        stage_counts[stage.value] += 1

        lex_faith = lexical_faithfulness_score(e2e_out, ann_passages)
        ragas_ok = naive_ragas_passes(
            e2e_out,
            ann_passages,
            threshold=policy.evaluation.faithfulness_threshold,
        )

        records.append(
            QueryAttribution(
                query_id=query.query_id,
                cohort=query.cohort,
                is_answerable=query.is_answerable,
                e2e_passed=e2e_ok,
                flat_oracle_passed=flat_ok,
                gold_injection_passed=gold_ok,
                evidence_split_by_chunker=evidence_split,
                lexical_faithfulness=lex_faith,
                naive_ragas_passed=ragas_ok,
                ann_candidates_scored=ann_res.candidates_scored,
                flat_candidates_scored=flat_res.candidates_scored,
                failure_stage=stage,
            )
        )

    total_q = len(records)
    stage_shares = {
        k: round(100.0 * v / total_q, 2) for k, v in stage_counts.items()
    }
    e2e_passes = sum(1 for r in records if r.e2e_passed)
    flat_passes = sum(1 for r in records if r.flat_oracle_passed)
    gold_passes = sum(1 for r in records if r.gold_injection_passed)
    ragas_passes = sum(1 for r in records if r.naive_ragas_passed)
    false_passes = sum(1 for r in records if r.naive_ragas_passed and not r.e2e_passed)

    total_ann_cands = sum(r.ann_candidates_scored for r in records)
    total_flat_cands = sum(r.flat_candidates_scored for r in records)
    avg_ann = round(total_ann_cands / total_q, 2)
    avg_flat = round(total_flat_cands / total_q, 2)
    scan_ratio = round(total_flat_cands / total_ann_cands, 2) if total_ann_cands else 0.0

    return AttributionReport(
        policy=policy,
        num_documents=len(bench.documents),
        num_chunks=len(chunks),
        num_queries=total_q,
        stage_counts=stage_counts,
        stage_shares_pct=stage_shares,
        e2e_pass_rate_pct=round(100.0 * e2e_passes / total_q, 2),
        flat_oracle_pass_rate_pct=round(100.0 * flat_passes / total_q, 2),
        gold_injection_pass_rate_pct=round(100.0 * gold_passes / total_q, 2),
        naive_ragas_pass_rate_pct=round(100.0 * ragas_passes / total_q, 2),
        false_pass_count=false_passes,
        false_pass_rate_pct=round(100.0 * false_passes / total_q, 2),
        avg_ann_candidates=avg_ann,
        avg_flat_candidates=avg_flat,
        scan_reduction_ratio=scan_ratio,
        resolution_floor_pct=resolution_floor_pct(total_q),
        required_queries_for_sla=required_sample_size(
            policy.evaluation.target_sla_error_rate,
            policy.evaluation.confidence_level,
        ),
        records=tuple(records),
    )
