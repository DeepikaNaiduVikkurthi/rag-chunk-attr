"""Experiment 1: Baseline three-stage counterfactual attribution on 1,200 docs / 200 queries."""

from __future__ import annotations

import json
from pathlib import Path

from rag_chunk_attr.attribution import run_counterfactual_audit
from rag_chunk_attr.config import load_policy

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp1_stage_attribution.json"


def run() -> dict:
    policy = load_policy(ROOT / "config" / "default_policy.json")
    report = run_counterfactual_audit(policy)

    payload = {
        "experiment": "exp1_stage_attribution",
        "seed": policy.seed,
        "num_documents": report.num_documents,
        "num_chunks": report.num_chunks,
        "num_queries": report.num_queries,
        "chunk_strategy": policy.chunking.strategy,
        "chunk_size_chars": policy.chunking.chunk_size_chars,
        "overlap_chars": policy.chunking.overlap_chars,
        "num_clusters": policy.index.num_clusters,
        "nprobe": policy.index.nprobe,
        "top_k": policy.index.top_k,
        "e2e_pass_rate_pct": report.e2e_pass_rate_pct,
        "flat_oracle_pass_rate_pct": report.flat_oracle_pass_rate_pct,
        "gold_injection_pass_rate_pct": report.gold_injection_pass_rate_pct,
        "naive_ragas_pass_rate_pct": report.naive_ragas_pass_rate_pct,
        "false_pass_count": report.false_pass_count,
        "false_pass_rate_pct": report.false_pass_rate_pct,
        "avg_ann_candidates": report.avg_ann_candidates,
        "avg_flat_candidates": report.avg_flat_candidates,
        "scan_reduction_ratio": report.scan_reduction_ratio,
        "resolution_floor_pct": report.resolution_floor_pct,
        "required_queries_for_sla": report.required_queries_for_sla,
        "stage_counts": report.stage_counts,
        "stage_shares_pct": report.stage_shares_pct,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run()
    print(json.dumps(res, indent=2))
