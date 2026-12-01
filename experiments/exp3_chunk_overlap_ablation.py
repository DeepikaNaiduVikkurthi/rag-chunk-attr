"""Experiment 3: Chunking strategy ablation across nprobe=2 and nprobe=8."""

from __future__ import annotations

import json
from pathlib import Path

from rag_chunk_attr.attribution import FailureStage, run_counterfactual_audit
from rag_chunk_attr.config import load_policy
from rag_chunk_attr.corpus import generate_corpus

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp3_chunk_overlap_ablation.json"


def run() -> dict:
    base = load_policy(ROOT / "config" / "default_policy.json")
    corpus = generate_corpus(base.corpus, seed=base.seed)

    configs = [
        ("fixed_0", "fixed", 0),
        ("overlap_64", "overlap", 64),
        ("overlap_128", "overlap", 128),
        ("sentence", "sentence", 0),
    ]
    rows: list[dict] = []
    baseline_chunks: int | None = None

    for nprobe in (2, 8):
        for label, strategy, overlap in configs:
            pol = base.with_overrides(strategy=strategy, overlap_chars=overlap, nprobe=nprobe)
            rep = run_counterfactual_audit(pol, corpus=corpus)
            if baseline_chunks is None and label == "fixed_0":
                baseline_chunks = rep.num_chunks
            inflation = round(rep.num_chunks / (baseline_chunks or rep.num_chunks), 2)
            rows.append(
                {
                    "config_label": f"{label}_p{nprobe}",
                    "strategy": strategy,
                    "overlap_chars": overlap,
                    "nprobe": nprobe,
                    "num_chunks": rep.num_chunks,
                    "chunk_inflation_ratio": inflation,
                    "e2e_pass_rate_pct": rep.e2e_pass_rate_pct,
                    "chunk_boundary_loss": rep.stage_counts[
                        FailureStage.CHUNK_BOUNDARY_LOSS.value
                    ],
                    "ann_recall_loss": rep.stage_counts[FailureStage.ANN_RECALL_LOSS.value],
                    "retrieval_rank_loss": rep.stage_counts[
                        FailureStage.RETRIEVAL_RANK_LOSS.value
                    ],
                    "generator_loss": rep.stage_counts[
                        FailureStage.GENERATOR_FAITHFULNESS_LOSS.value
                    ],
                    "scan_reduction_ratio": rep.scan_reduction_ratio,
                }
            )

    payload = {
        "experiment": "exp3_chunk_overlap_ablation",
        "baseline_chunks": baseline_chunks,
        "ablations": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run()
    print(json.dumps(res, indent=2))
