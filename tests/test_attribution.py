"""Property tests for three-stage counterfactual attribution and resolution math."""

from __future__ import annotations

import unittest

from rag_chunk_attr.attribution import (
    FailureStage,
    required_sample_size,
    resolution_floor_pct,
    run_counterfactual_audit,
)
from rag_chunk_attr.config import AuditPolicy, ChunkingConfig, CorpusConfig, IndexConfig


class TestAttributionEngine(unittest.TestCase):
    def _small_policy(self, strategy: str = "fixed", nprobe: int = 1) -> AuditPolicy:
        return AuditPolicy(
            seed=42,
            corpus=CorpusConfig(
                num_documents=36,
                num_queries=40,
                boundary_straddle_count=12,
                version_distractor_count=8,
                unanswerable_trap_count=6,
            ),
            chunking=ChunkingConfig(strategy=strategy, chunk_size_chars=260, overlap_chars=0),
            index=IndexConfig(num_clusters=8, nprobe=nprobe, top_k=5),
        )

    def test_stage_counts_partition_all_queries_mutually_exclusively(self) -> None:
        report = run_counterfactual_audit(self._small_policy())
        self.assertEqual(sum(report.stage_counts.values()), report.num_queries)
        self.assertAlmostEqual(sum(report.stage_shares_pct.values()), 100.0, places=1)

    def test_audit_is_strictly_deterministic_across_repeated_runs(self) -> None:
        p = self._small_policy()
        r1 = run_counterfactual_audit(p)
        r2 = run_counterfactual_audit(p)
        self.assertEqual(r1.stage_counts, r2.stage_counts)
        self.assertEqual(r1.e2e_pass_rate_pct, r2.e2e_pass_rate_pct)
        self.assertEqual(r1.scan_reduction_ratio, r2.scan_reduction_ratio)

    def test_sentence_chunking_eliminates_chunk_boundary_loss(self) -> None:
        fixed_rep = run_counterfactual_audit(self._small_policy(strategy="fixed", nprobe=4))
        sent_rep = run_counterfactual_audit(self._small_policy(strategy="sentence", nprobe=4))
        self.assertGreater(fixed_rep.stage_counts[FailureStage.CHUNK_BOUNDARY_LOSS.value], 0)
        self.assertEqual(sent_rep.stage_counts[FailureStage.CHUNK_BOUNDARY_LOSS.value], 0)

    def test_full_nprobe_eliminates_ann_recall_loss(self) -> None:
        full_rep = run_counterfactual_audit(self._small_policy(strategy="sentence", nprobe=8))
        self.assertEqual(full_rep.stage_counts[FailureStage.ANN_RECALL_LOSS.value], 0)

    def test_version_distractor_produces_retrieval_rank_loss_not_boundary_loss(self) -> None:
        report = run_counterfactual_audit(self._small_policy(strategy="sentence", nprobe=8))
        ver_records = [r for r in report.records if r.cohort == "version_distractor"]
        rank_losses = [
            r for r in ver_records if r.failure_stage == FailureStage.RETRIEVAL_RANK_LOSS
        ]
        self.assertGreater(len(rank_losses), 0)
        for rec in rank_losses:
            self.assertFalse(rec.evidence_split_by_chunker)

    def test_naive_ragas_produces_non_zero_false_passes(self) -> None:
        report = run_counterfactual_audit(self._small_policy(strategy="fixed", nprobe=1))
        self.assertGreater(report.false_pass_count, 0)

    def test_resolution_floor_and_rule_of_three_sample_size(self) -> None:
        self.assertEqual(resolution_floor_pct(200), 0.5)
        self.assertEqual(required_sample_size(0.005, 0.95), 600)
        with self.assertRaises(ValueError):
            resolution_floor_pct(0)
        with self.assertRaises(ValueError):
            required_sample_size(0.0, 0.95)
        with self.assertRaises(ValueError):
            required_sample_size(0.01, 1.0)


if __name__ == "__main__":
    unittest.main()
