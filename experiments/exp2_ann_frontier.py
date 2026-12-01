"""Experiment 2: IVF nprobe vs. ANN recall loss and candidate-scan reduction frontier."""

from __future__ import annotations

import json
from pathlib import Path

from rag_chunk_attr.attribution import FailureStage, run_counterfactual_audit
from rag_chunk_attr.config import load_policy
from rag_chunk_attr.corpus import generate_corpus

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "experiments" / "exp2_ann_frontier.json"


def run() -> dict:
    base = load_policy(ROOT / "config" / "default_policy.json")
    corpus = generate_corpus(base.corpus, seed=base.seed)
    nprobes = [1, 2, 4, 8, 16, 32]
    sweep: list[dict] = []

    for nprobe in nprobes:
        pol = base.with_overrides(strategy="sentence", overlap_chars=0, nprobe=nprobe)
        rep = run_counterfactual_audit(pol, corpus=corpus)
        sweep.append(
            {
                "nprobe": nprobe,
                "e2e_pass_rate_pct": rep.e2e_pass_rate_pct,
                "ann_recall_loss_count": rep.stage_counts[FailureStage.ANN_RECALL_LOSS.value],
                "ann_recall_loss_pct": rep.stage_shares_pct[FailureStage.ANN_RECALL_LOSS.value],
                "avg_ann_candidates": rep.avg_ann_candidates,
                "avg_flat_candidates": rep.avg_flat_candidates,
                "scan_reduction_ratio": rep.scan_reduction_ratio,
            }
        )

    payload = {
        "experiment": "exp2_ann_frontier",
        "chunk_strategy": "sentence",
        "num_clusters": base.index.num_clusters,
        "sweep": sweep,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = run()
    print(json.dumps(res, indent=2))
