"""Experiment 4: Adversarial cohort false-pass audit and statistical resolution floor."""

from __future__ import annotations

import json
from pathlib import Path

from rag_chunk_attr.attribution import (
    required_sample_size,
    resolution_floor_pct,
    run_counterfactual_audit,
)
from rag_chunk_attr.config import load_policy

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp4_resolution_floor_and_traps.json"


def run() -> dict:
    policy = load_policy(ROOT / "config" / "default_policy.json")
    report = run_counterfactual_audit(policy)

    cohort_order = (
        "standard",
        "boundary_straddle",
        "version_distractor",
        "unanswerable_trap",
    )
    cohorts: list[dict] = []
    for name in cohort_order:
        recs = [r for r in report.records if r.cohort == name]
        total = len(recs)
        exact_pass = sum(1 for r in recs if r.e2e_passed)
        ragas_pass = sum(1 for r in recs if r.naive_ragas_passed)
        false_pass = sum(1 for r in recs if r.naive_ragas_passed and not r.e2e_passed)
        cohorts.append(
            {
                "cohort": name,
                "queries": total,
                "exact_pass_count": exact_pass,
                "exact_pass_pct": round(100.0 * exact_pass / total, 2),
                "naive_ragas_pass_count": ragas_pass,
                "naive_ragas_pass_pct": round(100.0 * ragas_pass / total, 2),
                "false_pass_count": false_pass,
                "false_pass_pct": round(100.0 * false_pass / total, 2),
                "cohort_resolution_floor_pct": resolution_floor_pct(total),
            }
        )

    sla_table = [
        {
            "target_error_rate_pct": round(rate * 100.0, 2),
            "confidence_pct": 95.0,
            "required_zero_error_queries": required_sample_size(rate, 0.95),
            "supported_by_current_corpus": report.num_queries
            >= required_sample_size(rate, 0.95),
        }
        for rate in (0.02, 0.01, 0.005, 0.001)
    ]

    payload = {
        "experiment": "exp4_resolution_floor_and_traps",
        "total_queries": report.num_queries,
        "overall_resolution_floor_pct": report.resolution_floor_pct,
        "cohorts": cohorts,
        "sla_sample_requirements": sla_table,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run()
    print(json.dumps(res, indent=2))
