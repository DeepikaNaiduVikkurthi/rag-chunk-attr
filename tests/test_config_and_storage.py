"""Property tests for policy validation, overrides, and SQLite storage views."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rag_chunk_attr.attribution import run_counterfactual_audit
from rag_chunk_attr.config import (
    AuditPolicy,
    ChunkingConfig,
    CorpusConfig,
    EmbeddingConfig,
    EvaluationConfig,
    IndexConfig,
    PolicyError,
    load_policy,
)
from rag_chunk_attr.storage import persist_report, query_stage_breakdown

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPolicyValidation(unittest.TestCase):
    def test_default_policy_file_loads_and_validates(self) -> None:
        policy = load_policy(REPO_ROOT / "config" / "default_policy.json")
        self.assertEqual(policy.seed, 42)
        self.assertEqual(policy.corpus.num_documents, 1200)
        self.assertEqual(policy.corpus.num_queries, 200)

    def test_missing_policy_file_raises_policy_error(self) -> None:
        with self.assertRaises(PolicyError):
            load_policy(REPO_ROOT / "config" / "does_not_exist.json")

    def test_malformed_json_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(bad)

    def test_non_object_json_root_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "list.json"
            bad.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(bad)

    def test_non_object_section_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "sec.json"
            bad.write_text(json.dumps({"corpus": "invalid"}), encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(bad)

    def test_unknown_field_in_policy_raises_policy_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "extra.json"
            bad.write_text(json.dumps({"corpus": {"unknown_key": 1}}), encoding="utf-8")
            with self.assertRaises(PolicyError):
                load_policy(bad)

    def test_negative_seed_is_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(seed=-1).validate()

    def test_too_few_documents_is_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(corpus=CorpusConfig(num_documents=5)).validate()

    def test_too_few_queries_is_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(corpus=CorpusConfig(num_queries=4)).validate()

    def test_adversarial_cohorts_exceeding_queries_is_rejected(self) -> None:
        cfg = CorpusConfig(
            num_queries=20,
            boundary_straddle_count=10,
            version_distractor_count=8,
            unanswerable_trap_count=5,
        )
        with self.assertRaises(PolicyError):
            AuditPolicy(corpus=cfg).validate()

    def test_negative_cohort_count_is_rejected(self) -> None:
        cfg = CorpusConfig(boundary_straddle_count=-1)
        with self.assertRaises(PolicyError):
            AuditPolicy(corpus=cfg).validate()

    def test_invalid_chunking_strategy_is_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(chunking=ChunkingConfig(strategy="sliding")).validate()

    def test_small_chunk_size_is_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(chunking=ChunkingConfig(chunk_size_chars=40)).validate()

    def test_overlap_equal_to_chunk_size_is_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(
                chunking=ChunkingConfig(strategy="overlap", chunk_size_chars=200, overlap_chars=200)
            ).validate()

    def test_invalid_embedding_dimensions_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(embeddings=EmbeddingConfig(dimensions=8)).validate()

    def test_invalid_ngram_max_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(embeddings=EmbeddingConfig(ngram_max=4)).validate()

    def test_invalid_num_clusters_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(index=IndexConfig(num_clusters=1)).validate()

    def test_nprobe_exceeding_clusters_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(index=IndexConfig(num_clusters=8, nprobe=9)).validate()

    def test_invalid_top_k_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(index=IndexConfig(top_k=0)).validate()

    def test_invalid_evaluation_thresholds_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            AuditPolicy(evaluation=EvaluationConfig(faithfulness_threshold=0.0)).validate()
        with self.assertRaises(PolicyError):
            AuditPolicy(evaluation=EvaluationConfig(min_token_overlap=1.2)).validate()
        with self.assertRaises(PolicyError):
            AuditPolicy(evaluation=EvaluationConfig(confidence_level=1.0)).validate()
        with self.assertRaises(PolicyError):
            AuditPolicy(evaluation=EvaluationConfig(target_sla_error_rate=0.0)).validate()

    def test_with_overrides_returns_validated_copy(self) -> None:
        base = AuditPolicy()
        updated = base.with_overrides(strategy="sentence", nprobe=4, top_k=3)
        self.assertEqual(updated.chunking.strategy, "sentence")
        self.assertEqual(updated.index.nprobe, 4)
        self.assertEqual(updated.index.top_k, 3)
        self.assertEqual(base.chunking.strategy, "fixed")


class TestSQLiteStorage(unittest.TestCase):
    def test_persist_and_query_stage_breakdown_matches_python_counts(self) -> None:
        policy = AuditPolicy(
            corpus=CorpusConfig(
                num_documents=32,
                num_queries=24,
                boundary_straddle_count=6,
                version_distractor_count=4,
                unanswerable_trap_count=4,
            ),
            index=IndexConfig(num_clusters=6, nprobe=2, top_k=5),
        )
        report = run_counterfactual_audit(policy)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "audit.sqlite"
            persist_report(report, db, run_id="test-run")
            # Re-persisting same run_id replaces cleanly without duplicate key errors.
            persist_report(report, db, run_id="test-run")
            rows = query_stage_breakdown(db, "test-run")
            total_sql = sum(row["query_count"] for row in rows)
            self.assertEqual(total_sql, report.num_queries)
            for row in rows:
                self.assertEqual(
                    row["query_count"],
                    report.stage_counts[row["failure_stage"]],
                )


if __name__ == "__main__":
    unittest.main()
