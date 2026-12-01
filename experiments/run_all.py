"""Run all four deterministic experiments and print a compact summary table."""

from __future__ import annotations

from experiments import (
    exp1_stage_attribution,
    exp2_ann_frontier,
    exp3_chunk_overlap_ablation,
    exp4_resolution_floor_and_traps,
)


def main() -> int:
    e1 = exp1_stage_attribution.run()
    e2 = exp2_ann_frontier.run()
    e3 = exp3_chunk_overlap_ablation.run()
    e4 = exp4_resolution_floor_and_traps.run()

    print("Completed 4 deterministic experiments:")
    print(
        f"  Exp 1 (Baseline):   E2E={e1['e2e_pass_rate_pct']}% | "
        f"ChunkLoss={e1['stage_counts']['CHUNK_BOUNDARY_LOSS']} | "
        f"FalsePasses={e1['false_pass_count']}/{e1['num_queries']}"
    )
    print(
        f"  Exp 2 (Frontier):   nprobe=1 ANNLoss={e2['sweep'][0]['ann_recall_loss_count']} "
        f"({e2['sweep'][0]['scan_reduction_ratio']}x) -> "
        f"nprobe=32 ANNLoss={e2['sweep'][-1]['ann_recall_loss_count']} "
        f"({e2['sweep'][-1]['scan_reduction_ratio']}x)"
    )
    print(f"  Exp 3 (Ablations):  {len(e3['ablations'])} chunking/nprobe configurations measured")
    print(
        f"  Exp 4 (Traps/SLA):  Resolution floor={e4['overall_resolution_floor_pct']}% | "
        f"Cohorts={len(e4['cohorts'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
