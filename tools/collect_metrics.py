"""Collect machine-verified test, coverage, and experiment metrics into docs/metrics.json.

Every published figure in README.md is derived from executed code here so no
statistic is typed by hand or allowed to drift silently across edits.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "docs" / "experiments"
OUT_PATH = ROOT / "docs" / "metrics.json"


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required report missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _run_cmd(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect verified repository metrics.")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-experiments", action="store_true")
    args = parser.parse_args(argv)

    if not args.skip_tests:
        _run_cmd(
            [
                sys.executable,
                "tools/run_tests.py",
                "--junit",
                "reports/junit.xml",
                "--coverage-json",
                "reports/coverage.json",
            ]
        )

    if not args.skip_experiments:
        _run_cmd([sys.executable, "experiments/run_all.py"])

    cov = _load_json(ROOT / "reports" / "coverage.json")
    exp1 = _load_json(EXP_DIR / "exp1_stage_attribution.json")
    exp2 = _load_json(EXP_DIR / "exp2_ann_frontier.json")
    exp3 = _load_json(EXP_DIR / "exp3_chunk_overlap_ablation.json")
    exp4 = _load_json(EXP_DIR / "exp4_resolution_floor_and_traps.json")

    sweep = {row["nprobe"]: row for row in exp2["sweep"]}
    ablations = {row["config_label"]: row for row in exp3["ablations"]}
    cohorts = {row["cohort"]: row for row in exp4["cohorts"]}

    metrics = {
        "tests_total": cov["tests_total"],
        "coverage_line_pct": cov["coverage_line_pct"],
        "num_documents": exp1["num_documents"],
        "num_chunks_baseline": exp1["num_chunks"],
        "num_queries": exp1["num_queries"],
        "baseline_e2e_pass_pct": exp1["e2e_pass_rate_pct"],
        "baseline_ragas_pass_pct": exp1["naive_ragas_pass_rate_pct"],
        "baseline_false_passes": exp1["false_pass_count"],
        "baseline_false_pass_pct": exp1["false_pass_rate_pct"],
        "baseline_chunk_loss_count": exp1["stage_counts"]["CHUNK_BOUNDARY_LOSS"],
        "baseline_chunk_loss_pct": exp1["stage_shares_pct"]["CHUNK_BOUNDARY_LOSS"],
        "baseline_rank_loss_count": exp1["stage_counts"]["RETRIEVAL_RANK_LOSS"],
        "baseline_rank_loss_pct": exp1["stage_shares_pct"]["RETRIEVAL_RANK_LOSS"],
        "baseline_gen_loss_count": exp1["stage_counts"]["GENERATOR_FAITHFULNESS_LOSS"],
        "baseline_gen_loss_pct": exp1["stage_shares_pct"]["GENERATOR_FAITHFULNESS_LOSS"],
        "baseline_ann_loss_count": exp1["stage_counts"]["ANN_RECALL_LOSS"],
        "baseline_scan_reduction": exp1["scan_reduction_ratio"],
        "sentence_nprobe1_ann_loss": sweep[1]["ann_recall_loss_count"],
        "sentence_nprobe8_e2e_pct": sweep[8]["e2e_pass_rate_pct"],
        "sentence_nprobe8_scan_reduction": sweep[8]["scan_reduction_ratio"],
        "sentence_nprobe32_e2e_pct": sweep[32]["e2e_pass_rate_pct"],
        "overlap64_p2_ann_loss": ablations["overlap_64_p2"]["ann_recall_loss"],
        "overlap128_p8_e2e_pct": ablations["overlap_128_p8"]["e2e_pass_rate_pct"],
        "overlap128_p8_inflation": ablations["overlap_128_p8"]["chunk_inflation_ratio"],
        "version_distractor_false_pass_pct": cohorts["version_distractor"]["false_pass_pct"],
        "unanswerable_false_pass_pct": cohorts["unanswerable_trap"]["false_pass_pct"],
        "resolution_floor_pct": exp1["resolution_floor_pct"],
        "required_queries_sla_05": exp1["required_queries_for_sla"],
    }

    anchors = {
        "tests_total": ["{} tests"],
        "coverage_line_pct": ["{}% line coverage"],
        "num_documents": ["{} enterprise documents", "{} documents"],
        "num_chunks_baseline": ["{} baseline chunks", "{} chunks"],
        "num_queries": ["{} labeled queries", "{} queries"],
        "baseline_e2e_pass_pct": ["{}% exact pass", "{}% end-to-end exact pass"],
        "baseline_ragas_pass_pct": ["{}% naive RAGAS"],
        "baseline_false_passes": ["{} false passes", "{}/200 false passes"],
        "baseline_false_pass_pct": ["{}% false-pass rate"],
        "baseline_chunk_loss_count": ["{} chunk-boundary losses", "CHUNK_BOUNDARY_LOSS | {}"],
        "baseline_chunk_loss_pct": ["{}% of all queries"],
        "baseline_rank_loss_count": ["{} retrieval-rank losses", "RETRIEVAL_RANK_LOSS | {}"],
        "baseline_rank_loss_pct": ["{}% retrieval-rank"],
        "baseline_gen_loss_count": ["{} generator losses", "GENERATOR_FAITHFULNESS_LOSS | {}"],
        "baseline_gen_loss_pct": ["{}% generator"],
        "baseline_ann_loss_count": ["{} ANN recall losses", "ANN_RECALL_LOSS | {}"],
        "baseline_scan_reduction": ["{}x scan reduction", "{}x candidate-scan reduction"],
        "sentence_nprobe1_ann_loss": ["{} ANN misses"],
        "sentence_nprobe8_e2e_pct": ["{}% at nprobe=8"],
        "sentence_nprobe8_scan_reduction": ["{}x scan savings"],
        "sentence_nprobe32_e2e_pct": ["{}% flat-oracle ceiling"],
        "overlap64_p2_ann_loss": ["spikes to {} ANN losses", "{} ANN recall losses at nprobe=2"],
        "overlap128_p8_e2e_pct": ["{}% exact pass at nprobe=8"],
        "overlap128_p8_inflation": ["{}x chunk inflation"],
        "version_distractor_false_pass_pct": ["{}% false-pass rate on version distractors"],
        "unanswerable_false_pass_pct": ["{}% false-pass rate on unanswerable traps"],
        "resolution_floor_pct": ["{}% resolution floor"],
        "required_queries_sla_05": ["{} zero-error queries"],
    }

    payload = {
        "metrics": metrics,
        "anchors": anchors,
        "checked_documents": [
            "README.md",
            "CHANGELOG.md",
            "docs/adr/ADR-001-counterfactual-three-stage-attribution.md",
            "docs/adr/ADR-002-deterministic-hash-projection-embeddings.md",
            "docs/adr/ADR-003-boring-stdlib-core-and-optional-adapters.md",
            "docs/adr/ADR-004-candidate-scan-ratios-over-wall-clock-ms.md",
            "docs/adr/ADR-005-offline-measurement-boundary.md",
        ],
        "note": "Every value is produced by running the test suite and deterministic experiments.",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(metrics)} verified metrics to {OUT_PATH.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
