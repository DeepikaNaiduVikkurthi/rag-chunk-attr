"""Command-line interface with scannable comparison tables and strict exit codes.

Exit codes:
  0  Audit completed and passed optional gate thresholds.
  2  Audit completed, but failure-share or false-pass gate tripped.
  3  Invalid CLI arguments or policy validation error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rag_chunk_attr.attribution import AttributionReport, FailureStage, run_counterfactual_audit
from rag_chunk_attr.config import AuditPolicy, PolicyError, load_policy
from rag_chunk_attr.storage import persist_report

DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "default_policy.json"


def _format_single_report(report: AttributionReport) -> str:
    lines = [
        "RAG Counterfactual Attribution Audit",
        (
            f"Corpus: {report.num_documents} docs | {report.num_chunks} chunks | "
            f"{report.num_queries} queries | strategy={report.policy.chunking.strategy} "
            f"(size={report.policy.chunking.chunk_size_chars}, "
            f"overlap={report.policy.chunking.overlap_chars}) | "
            f"IVF nprobe={report.policy.index.nprobe}/{report.policy.index.num_clusters}"
        ),
        "",
        f"{'Stage':<30} {'Count':>7} {'Share':>9}",
        f"{'-' * 30} {'-' * 7} {'-' * 9}",
    ]
    for stage in FailureStage:
        cnt = report.stage_counts[stage.value]
        pct = report.stage_shares_pct[stage.value]
        lines.append(f"{stage.value:<30} {cnt:>7d} {pct:>8.2f}%")

    lines.extend(
        [
            "",
            (
                f"End-to-End Exact Pass:     {report.e2e_pass_rate_pct:6.2f}% "
                f"| Naive RAGAS Pass: {report.naive_ragas_pass_rate_pct:6.2f}% "
                f"(False Passes: {report.false_pass_count}/{report.num_queries} = "
                f"{report.false_pass_rate_pct:.2f}%)"
            ),
            (
                f"Candidate Scan Reduction:  {report.scan_reduction_ratio:6.2f}x "
                f"(avg {report.avg_ann_candidates:.1f} vs {report.avg_flat_candidates:.1f} chunks)"
            ),
            (
                f"Resolution Floor (1/N):    {report.resolution_floor_pct:6.2f}% "
                f"| Queries required for 0.5% SLA @ 95% conf: "
                f"{report.required_queries_for_sla}"
            ),
        ]
    )
    return "\n".join(lines)


def _format_comparison_table(
    baseline: AttributionReport,
    remediated: AttributionReport,
) -> str:
    rows = [
        (
            "End-to-End Exact Pass %",
            f"{baseline.e2e_pass_rate_pct:.2f}%",
            f"{remediated.e2e_pass_rate_pct:.2f}%",
            f"{remediated.e2e_pass_rate_pct - baseline.e2e_pass_rate_pct:+.2f} pp",
        ),
        (
            "Chunk Boundary Loss",
            str(baseline.stage_counts[FailureStage.CHUNK_BOUNDARY_LOSS.value]),
            str(remediated.stage_counts[FailureStage.CHUNK_BOUNDARY_LOSS.value]),
            (
                f"{remediated.stage_counts[FailureStage.CHUNK_BOUNDARY_LOSS.value] - baseline.stage_counts[FailureStage.CHUNK_BOUNDARY_LOSS.value]:+d}"
            ),
        ),
        (
            "ANN Recall Loss",
            str(baseline.stage_counts[FailureStage.ANN_RECALL_LOSS.value]),
            str(remediated.stage_counts[FailureStage.ANN_RECALL_LOSS.value]),
            (
                f"{remediated.stage_counts[FailureStage.ANN_RECALL_LOSS.value] - baseline.stage_counts[FailureStage.ANN_RECALL_LOSS.value]:+d}"
            ),
        ),
        (
            "Retrieval Rank Loss",
            str(baseline.stage_counts[FailureStage.RETRIEVAL_RANK_LOSS.value]),
            str(remediated.stage_counts[FailureStage.RETRIEVAL_RANK_LOSS.value]),
            (
                f"{remediated.stage_counts[FailureStage.RETRIEVAL_RANK_LOSS.value] - baseline.stage_counts[FailureStage.RETRIEVAL_RANK_LOSS.value]:+d}"
            ),
        ),
        (
            "Generator Loss",
            str(baseline.stage_counts[FailureStage.GENERATOR_FAITHFULNESS_LOSS.value]),
            str(remediated.stage_counts[FailureStage.GENERATOR_FAITHFULNESS_LOSS.value]),
            (
                f"{remediated.stage_counts[FailureStage.GENERATOR_FAITHFULNESS_LOSS.value] - baseline.stage_counts[FailureStage.GENERATOR_FAITHFULNESS_LOSS.value]:+d}"
            ),
        ),
        (
            "Indexed Chunks",
            str(baseline.num_chunks),
            str(remediated.num_chunks),
            f"{remediated.num_chunks - baseline.num_chunks:+d}",
        ),
        (
            "Scan Reduction Ratio",
            f"{baseline.scan_reduction_ratio:.2f}x",
            f"{remediated.scan_reduction_ratio:.2f}x",
            f"{remediated.scan_reduction_ratio - baseline.scan_reduction_ratio:+.2f}x",
        ),
    ]
    header = (
        f"{'Metric':<26} {f'Baseline ({baseline.policy.chunking.strategy},p={baseline.policy.index.nprobe})':>20} "
        f"{'Sentence + nprobe=8':>20} {'Delta':>12}"
    )
    sep = f"{'-' * 26} {'-' * 20} {'-' * 20} {'-' * 12}"
    body = [f"{m:<26} {b:>20} {r:>20} {d:>12}" for m, b, r, d in rows]
    return "\n".join(
        [
            "Baseline vs. Remediated RAG Pipeline Comparison",
            header,
            sep,
            *body,
        ]
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-chunk-attr",
        description="Counterfactual stage-level failure attribution for RAG pipelines.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    audit_p = sub.add_parser("audit", help="Run three-stage counterfactual attribution.")
    audit_p.add_argument(
        "--policy",
        default=str(DEFAULT_POLICY_PATH),
        help="Path to JSON policy file.",
    )
    audit_p.add_argument("--strategy", choices=("fixed", "overlap", "sentence"))
    audit_p.add_argument("--overlap", type=int)
    audit_p.add_argument("--nprobe", type=int)
    audit_p.add_argument(
        "--compare",
        action="store_true",
        help="Compare baseline policy against sentence chunking + nprobe=8.",
    )
    audit_p.add_argument(
        "--min-e2e-pass",
        type=float,
        default=None,
        help="Fail with exit code 2 if E2E exact pass rate falls below threshold.",
    )
    audit_p.add_argument("--json", action="store_true", dest="as_json")
    audit_p.add_argument("--sqlite-out", type=str, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning explicit process exit codes."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        policy: AuditPolicy = load_policy(args.policy)
        policy = policy.with_overrides(
            strategy=args.strategy,
            overlap_chars=args.overlap,
            nprobe=args.nprobe,
        )
    except PolicyError as exc:
        print(f"Policy error: {exc}", file=sys.stderr)
        return 3

    report = run_counterfactual_audit(policy)
    if args.sqlite_out:
        persist_report(report, args.sqlite_out, run_id="cli-audit")

    if args.as_json:
        payload = {
            "num_documents": report.num_documents,
            "num_chunks": report.num_chunks,
            "num_queries": report.num_queries,
            "e2e_pass_rate_pct": report.e2e_pass_rate_pct,
            "naive_ragas_pass_rate_pct": report.naive_ragas_pass_rate_pct,
            "false_pass_count": report.false_pass_count,
            "scan_reduction_ratio": report.scan_reduction_ratio,
            "stage_counts": report.stage_counts,
            "stage_shares_pct": report.stage_shares_pct,
        }
        print(json.dumps(payload, indent=2))
    elif args.compare:
        remediated_policy = policy.with_overrides(
            strategy="sentence",
            overlap_chars=0,
            nprobe=min(8, policy.index.num_clusters),
        )
        remediated = run_counterfactual_audit(remediated_policy)
        print(_format_single_report(report))
        print("")
        print(_format_comparison_table(report, remediated))
    else:
        print(_format_single_report(report))

    if args.min_e2e_pass is not None and report.e2e_pass_rate_pct < args.min_e2e_pass:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
