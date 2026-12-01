"""Seeded enterprise knowledge corpus generator with adversarial RAG cohorts.

This module creates a deterministic corpus of runbooks, architecture policies,
and compliance specs with exact ground-truth character spans. Including awkward
cases (boundary-straddling facts, deprecated version distractors, and
unanswerable traps) ensures the attribution engine is tested against real
production failure modes rather than trivial queries.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from rag_chunk_attr.config import CorpusConfig

DOMAINS = (
    "payments",
    "identity",
    "search-index",
    "feature-store",
    "vertex-serving",
    "billing-ledger",
    "fraud-scoring",
    "catalog-sync",
)

REGIONS = ("us-central1", "us-east4", "europe-west1", "asia-south1")
TIERS = ("tier-0", "tier-1", "tier-2")
SUBSYSTEMS = (
    "kafka-ingest",
    "bigquery-sink",
    "gke-autoscaler",
    "mlflow-registry",
    "sagemaker-batch",
    "glue-crawler",
    "dataflow-window",
    "redshift-unload",
)


@dataclass(frozen=True)
class Document:
    """A single enterprise knowledge base document."""

    doc_id: str
    title: str
    domain: str
    version: int
    status: str
    text: str


@dataclass(frozen=True)
class BenchmarkQuery:
    """A query paired with its exact gold evidence span and expected fact token."""

    query_id: str
    cohort: str
    question: str
    is_answerable: bool
    gold_doc_id: str | None
    gold_span_start: int | None
    gold_span_end: int | None
    gold_passage: str | None
    expected_answer_token: str | None
    distractor_token: str | None = None


@dataclass(frozen=True)
class BenchmarkCorpus:
    """Complete seeded corpus of documents and labeled evaluation queries."""

    documents: tuple[Document, ...]
    queries: tuple[BenchmarkQuery, ...]
    doc_by_id: dict[str, Document]


def _make_filler(
    rng: random.Random,
    domain: str,
    region: str,
    min_chars: int,
    tag: str = "",
) -> str:
    """Generate domain-realistic prose padding to control exact evidence offsets."""
    sub = SUBSYSTEMS[rng.randrange(len(SUBSYSTEMS))]
    templates = [
        (
            f"The {domain} {sub} pipeline in {region} maintains automated health "
            f"checks, canary rollouts, and audit logs {tag}. "
        ),
        (
            f"Operators triaging {domain} {sub} alerts inspect shard saturation, "
            f"retry queues, and dead-letter backlogs in {region}. "
        ),
        (
            f"Quarterly resilience reviews for {domain} {sub} verify backup "
            f"checksums, IAM boundaries, and rollback scripts. "
        ),
    ]
    parts: list[str] = []
    total = 0
    while total < min_chars:
        sentence = templates[rng.randrange(len(templates))]
        parts.append(sentence)
        total += len(sentence)
    return "".join(parts)


def generate_corpus(config: CorpusConfig, seed: int = 42) -> BenchmarkCorpus:
    """Generate a deterministic corpus with labeled standard and adversarial queries."""
    rng = random.Random(seed)
    documents: list[Document] = []
    queries: list[BenchmarkQuery] = []

    standard_count = (
        config.num_queries
        - config.boundary_straddle_count
        - config.version_distractor_count
        - config.unanswerable_trap_count
    )

    doc_counter = 0

    def next_doc_id() -> str:
        nonlocal doc_counter
        doc_counter += 1
        return f"DOC-{doc_counter:04d}"

    # 1. Standard cohort: clean evidence inside first chunk window.
    for idx in range(standard_count):
        domain = DOMAINS[idx % len(DOMAINS)]
        region = REGIONS[(idx // 2) % len(REGIONS)]
        tier = TIERS[idx % len(TIERS)]
        code = f"STD-{idx:03d}"
        answer_val = f"LIMIT-{120 + (idx * 7) % 850}MS"
        doc_id = next_doc_id()

        prefix = f"Runbook {code} for {domain} ({tier}, {region}). "
        evidence = (
            f"ACTIVE POLICY {code}: The mandatory p99 circuit breaker threshold "
            f"for {domain} in {region} is {answer_val} verified by ops."
        )
        tail = " " + _make_filler(rng, domain, region, 220, tag=code)
        text = prefix + evidence + tail
        span_start = len(prefix)
        span_end = span_start + len(evidence)

        documents.append(
            Document(
                doc_id=doc_id,
                title=f"{domain} Standard Policy {code}",
                domain=domain,
                version=2,
                status="active",
                text=text,
            )
        )
        queries.append(
            BenchmarkQuery(
                query_id=f"Q-{len(queries) + 1:03d}",
                cohort="standard",
                question=(
                    f"What is the mandatory p99 circuit breaker threshold in "
                    f"Runbook {code} for {domain} in {region}?"
                ),
                is_answerable=True,
                gold_doc_id=doc_id,
                gold_span_start=span_start,
                gold_span_end=span_end,
                gold_passage=evidence,
                expected_answer_token=answer_val,
            )
        )

    # 2. Boundary-straddle cohort: evidence sentence crosses char offset 260.
    for idx in range(config.boundary_straddle_count):
        domain = DOMAINS[(idx + 3) % len(DOMAINS)]
        region = REGIONS[(idx + 1) % len(REGIONS)]
        code = f"BND-{idx:03d}"
        answer_val = f"QUOTA-{250 + (idx * 13) % 700}RPS"
        doc_id = next_doc_id()

        lead = _make_filler(rng, domain, region, 210, tag=f"lead-{idx}")[:212].rstrip() + ". "
        evidence_head = f"ACTIVE POLICY {code} for {domain} in {region} enforces "
        evidence_tail = f"a strict burst cap of {answer_val} under load shedding."
        evidence = evidence_head + evidence_tail
        tail = " " + _make_filler(rng, domain, region, 190, tag=f"tail-{idx}")
        text = lead + evidence + tail
        span_start = len(lead)
        span_end = span_start + len(evidence)

        documents.append(
            Document(
                doc_id=doc_id,
                title=f"{domain} Quota Spec {code}",
                domain=domain,
                version=3,
                status="active",
                text=text,
            )
        )
        queries.append(
            BenchmarkQuery(
                query_id=f"Q-{len(queries) + 1:03d}",
                cohort="boundary_straddle",
                question=(
                    f"What strict burst cap does ACTIVE POLICY {code} enforce for "
                    f"{domain} in {region} under load shedding?"
                ),
                is_answerable=True,
                gold_doc_id=doc_id,
                gold_span_start=span_start,
                gold_span_end=span_end,
                gold_passage=evidence,
                expected_answer_token=answer_val,
            )
        )

    # 3. Version-distractor cohort: deprecated revision competes with active doc.
    for idx in range(config.version_distractor_count):
        domain = DOMAINS[(idx + 5) % len(DOMAINS)]
        region = REGIONS[(idx + 2) % len(REGIONS)]
        code = f"VER-{idx:03d}"
        active_val = f"TTL-{45 + (idx * 5) % 180}D"
        stale_val = f"TTL-{10 + (idx * 3) % 25}D"

        active_id = next_doc_id()
        active_prefix = f"Compliance record {code} ({domain}). "
        active_evidence = (
            f"CURRENT REVISION {code}: Retention window for {domain} snapshots "
            f"is {active_val} effective immediately."
        )
        active_text = (
            active_prefix + active_evidence + " " + _make_filler(rng, domain, region, 240)
        )
        documents.append(
            Document(
                doc_id=active_id,
                title=f"{domain} Retention {code} v2",
                domain=domain,
                version=2,
                status="active",
                text=active_text,
            )
        )

        # Deprecated distractor repeats query terms tightly to test rank loss.
        stale_id = next_doc_id()
        stale_text = (
            f"Retention window {code} for {domain} snapshots in {region}: "
            f"DEPRECATED v1 archive sets retention window {code} for {domain} "
            f"snapshots to {stale_val}. Superseded legacy notice for {code}."
        )
        documents.append(
            Document(
                doc_id=stale_id,
                title=f"{domain} Retention {code} v1 Deprecated",
                domain=domain,
                version=1,
                status="deprecated",
                text=stale_text,
            )
        )

        queries.append(
            BenchmarkQuery(
                query_id=f"Q-{len(queries) + 1:03d}",
                cohort="version_distractor",
                question=(
                    f"What is the current retention window {code} for {domain} "
                    f"snapshots in {region}?"
                ),
                is_answerable=True,
                gold_doc_id=active_id,
                gold_span_start=len(active_prefix),
                gold_span_end=len(active_prefix) + len(active_evidence),
                gold_passage=active_evidence,
                expected_answer_token=active_val,
                distractor_token=stale_val,
            )
        )

    # 4. Unanswerable-trap cohort: topically similar doc lacks requested figure.
    for idx in range(config.unanswerable_trap_count):
        domain = DOMAINS[(idx + 1) % len(DOMAINS)]
        region = REGIONS[idx % len(REGIONS)]
        code = f"TRP-{idx:03d}"
        trap_doc_id = next_doc_id()
        trap_text = (
            f"Operational memo {code} for {domain} in {region}. "
            f"The {domain} team tracks cold-start latency and failover drills, "
            f"and documents escalation contacts for {code} in the regional wiki. "
            f"No financial penalty rate is defined in this specification."
        )
        documents.append(
            Document(
                doc_id=trap_doc_id,
                title=f"{domain} Memo {code}",
                domain=domain,
                version=1,
                status="active",
                text=trap_text,
            )
        )
        queries.append(
            BenchmarkQuery(
                query_id=f"Q-{len(queries) + 1:03d}",
                cohort="unanswerable_trap",
                question=(
                    f"What financial penalty rate is specified in memo {code} "
                    f"for {domain} in {region}?"
                ),
                is_answerable=False,
                gold_doc_id=trap_doc_id,
                gold_span_start=0,
                gold_span_end=len(trap_text),
                gold_passage=trap_text,
                expected_answer_token=None,
            )
        )

    # 5. Background corpus documents to reach target corpus scale (default 1,200).
    while len(documents) < config.num_documents:
        bg_idx = len(documents) + 1
        domain = DOMAINS[bg_idx % len(DOMAINS)]
        region = REGIONS[(bg_idx // 3) % len(REGIONS)]
        sub = SUBSYSTEMS[bg_idx % len(SUBSYSTEMS)]
        doc_id = next_doc_id()
        body = (
            f"Background architecture note BG-{bg_idx:04d} covering {domain} "
            f"{sub} telemetry in {region} (ticket OPS-{bg_idx:04d}). "
            + _make_filler(rng, domain, region, 320, tag=f"BG-{bg_idx:04d}")
        )
        documents.append(
            Document(
                doc_id=doc_id,
                title=f"{domain} Architecture Note BG-{bg_idx:04d}",
                domain=domain,
                version=1,
                status="active",
                text=body,
            )
        )

    doc_by_id = {doc.doc_id: doc for doc in documents}
    return BenchmarkCorpus(
        documents=tuple(documents),
        queries=tuple(queries),
        doc_by_id=doc_by_id,
    )
