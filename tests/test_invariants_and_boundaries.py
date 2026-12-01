"""Additional property tests covering SQL views, cohort invariants, and edge cases."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from rag_chunk_attr.attribution import (
    FailureStage,
    _classify_stage,
    required_sample_size,
    resolution_floor_pct,
    run_counterfactual_audit,
)
from rag_chunk_attr.chunker import chunk_document
from rag_chunk_attr.config import (
    AuditPolicy,
    ChunkingConfig,
    CorpusConfig,
    EmbeddingConfig,
    IndexConfig,
)
from rag_chunk_attr.corpus import Document, generate_corpus
from rag_chunk_attr.embeddings import DeterministicEmbedder
from rag_chunk_attr.index import FlatCosineIndex, IVFCosineIndex
from rag_chunk_attr.storage import persist_report


class TestCounterfactualClassificationMatrix(unittest.TestCase):
    def test_e2e_pass_always_maps_to_pass(self) -> None:
        self.assertEqual(
            _classify_stage(
                e2e_passed=True,
                flat_passed=True,
                gold_passed=True,
                evidence_split=False,
            ),
            FailureStage.PASS,
        )

    def test_e2e_fail_but_flat_pass_maps_to_ann_recall_loss(self) -> None:
        self.assertEqual(
            _classify_stage(
                e2e_passed=False,
                flat_passed=True,
                gold_passed=True,
                evidence_split=False,
            ),
            FailureStage.ANN_RECALL_LOSS,
        )

    def test_flat_fail_gold_pass_with_split_maps_to_chunk_boundary_loss(self) -> None:
        self.assertEqual(
            _classify_stage(
                e2e_passed=False,
                flat_passed=False,
                gold_passed=True,
                evidence_split=True,
            ),
            FailureStage.CHUNK_BOUNDARY_LOSS,
        )

    def test_flat_fail_gold_pass_without_split_maps_to_retrieval_rank_loss(self) -> None:
        self.assertEqual(
            _classify_stage(
                e2e_passed=False,
                flat_passed=False,
                gold_passed=True,
                evidence_split=False,
            ),
            FailureStage.RETRIEVAL_RANK_LOSS,
        )

    def test_gold_fail_maps_to_generator_faithfulness_loss(self) -> None:
        self.assertEqual(
            _classify_stage(
                e2e_passed=False,
                flat_passed=False,
                gold_passed=False,
                evidence_split=True,
            ),
            FailureStage.GENERATOR_FAITHFULNESS_LOSS,
        )


class TestSQLViewsAndCohorts(unittest.TestCase):
    def test_sql_cohort_false_passes_and_scan_efficiency_views_execute(self) -> None:
        policy = AuditPolicy(
            seed=42,
            corpus=CorpusConfig(
                num_documents=36,
                num_queries=28,
                boundary_straddle_count=8,
                version_distractor_count=6,
                unanswerable_trap_count=4,
            ),
            index=IndexConfig(num_clusters=8, nprobe=1, top_k=5),
        )
        report = run_counterfactual_audit(policy)
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "views.sqlite"
            persist_report(report, db, run_id="view-check")
            conn = sqlite3.connect(str(db))
            try:
                cohorts = conn.execute(
                    "SELECT cohort, total_queries, false_passes "
                    "FROM v_cohort_false_passes WHERE run_id = ?",
                    ("view-check",),
                ).fetchall()
                self.assertEqual(len(cohorts), 4)
                self.assertEqual(sum(r[1] for r in cohorts), 28)
                self.assertEqual(sum(r[2] for r in cohorts), report.false_pass_count)

                scan_row = conn.execute(
                    "SELECT scan_reduction_ratio FROM v_scan_efficiency WHERE run_id = ?",
                    ("view-check",),
                ).fetchone()
                self.assertIsNotNone(scan_row)
                self.assertAlmostEqual(scan_row[0], report.scan_reduction_ratio, places=1)
            finally:
                conn.close()

    def test_overlap_chunking_reduces_boundary_loss_at_higher_chunk_count(self) -> None:
        base = AuditPolicy(
            seed=42,
            corpus=CorpusConfig(
                num_documents=36,
                num_queries=30,
                boundary_straddle_count=10,
                version_distractor_count=5,
                unanswerable_trap_count=3,
            ),
            chunking=ChunkingConfig(strategy="fixed", chunk_size_chars=260, overlap_chars=0),
            index=IndexConfig(num_clusters=8, nprobe=8, top_k=5),
        )
        ov = base.with_overrides(strategy="overlap", overlap_chars=128)
        r_base = run_counterfactual_audit(base)
        r_ov = run_counterfactual_audit(ov)
        self.assertGreater(r_ov.num_chunks, r_base.num_chunks)
        self.assertLess(
            r_ov.stage_counts[FailureStage.CHUNK_BOUNDARY_LOSS.value],
            r_base.stage_counts[FailureStage.CHUNK_BOUNDARY_LOSS.value],
        )

    def test_sentence_chunker_handles_single_long_sentence_without_crashing(self) -> None:
        doc = Document(
            doc_id="DOC-LONG",
            title="Long",
            domain="payments",
            version=1,
            status="active",
            text="A" * 400,
        )
        chunks = chunk_document(doc, ChunkingConfig(strategy="sentence", chunk_size_chars=120))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "A" * 400)

    def test_ivf_handles_more_requested_clusters_than_chunks_gracefully(self) -> None:
        cfg = CorpusConfig(
            num_documents=20,
            num_queries=10,
            boundary_straddle_count=2,
            version_distractor_count=2,
            unanswerable_trap_count=2,
        )
        corpus = generate_corpus(cfg, seed=7)
        docs = corpus.documents[:2]
        chunks = chunk_document(docs[0], ChunkingConfig(strategy="fixed", chunk_size_chars=260))
        emb = DeterministicEmbedder(EmbeddingConfig(dimensions=32, ngram_max=1))
        vecs = emb.embed_batch([c.text for c in chunks])
        ivf = IVFCosineIndex(chunks, vecs, num_clusters=10, seed=7)
        self.assertEqual(ivf.num_clusters, len(chunks))
        res = ivf.search(vecs[0], top_k=2, nprobe=10)
        flat = FlatCosineIndex(chunks, vecs).search(vecs[0], top_k=2)
        self.assertEqual(res.hits[0].chunk.chunk_id, flat.hits[0].chunk.chunk_id)

    def test_resolution_floor_decreases_monotonically_with_sample_size(self) -> None:
        self.assertGreater(resolution_floor_pct(50), resolution_floor_pct(200))
        self.assertGreater(
            required_sample_size(0.001, 0.95),
            required_sample_size(0.005, 0.95),
        )

    def test_streamlit_bundle_loader_reads_json_directory(self) -> None:
        import sys

        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from app.streamlit_app import load_experiment_bundle

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "exp1.json"
            p.write_text(json.dumps({"ok": True}), encoding="utf-8")
            bundle = load_experiment_bundle(Path(tmp))
            self.assertEqual(bundle, {"exp1": {"ok": True}})


if __name__ == "__main__":
    unittest.main()
