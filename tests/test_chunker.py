"""Property tests for document chunking and evidence-span integrity checks."""

from __future__ import annotations

import unittest

from rag_chunk_attr.chunker import chunk_corpus, chunk_document, evidence_span_intact
from rag_chunk_attr.config import ChunkingConfig, PolicyError
from rag_chunk_attr.corpus import Document


class TestChunker(unittest.TestCase):
    def _sample_doc(self) -> Document:
        text = (
            "First introductory sentence about payments telemetry in us-central1. "
            "Second operational sentence covering canary checks and logs. "
            "ACTIVE POLICY BND-001 enforces a strict burst cap of QUOTA-450RPS. "
            "Fourth closing sentence about quarterly resilience reviews."
        )
        return Document(
            doc_id="DOC-0001",
            title="Sample",
            domain="payments",
            version=1,
            status="active",
            text=text,
        )

    def test_fixed_chunking_covers_entire_document_without_gaps(self) -> None:
        doc = self._sample_doc()
        chunks = chunk_document(doc, ChunkingConfig(strategy="fixed", chunk_size_chars=100))
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].start_char, 0)
        self.assertEqual(chunks[-1].end_char, len(doc.text))
        for prev, nxt in zip(chunks, chunks[1:]):
            self.assertEqual(prev.end_char, nxt.start_char)

    def test_overlap_chunking_advances_by_size_minus_overlap(self) -> None:
        doc = self._sample_doc()
        chunks = chunk_document(
            doc,
            ChunkingConfig(strategy="overlap", chunk_size_chars=120, overlap_chars=40),
        )
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[1].start_char - chunks[0].start_char, 80)

    def test_sentence_chunking_keeps_evidence_sentence_intact(self) -> None:
        doc = self._sample_doc()
        ev = "ACTIVE POLICY BND-001 enforces a strict burst cap of QUOTA-450RPS."
        start = doc.text.index(ev)
        end = start + len(ev)
        chunks = chunk_document(doc, ChunkingConfig(strategy="sentence", chunk_size_chars=140))
        self.assertTrue(evidence_span_intact(chunks, doc.doc_id, start, end))

    def test_fixed_chunking_detects_split_evidence_span(self) -> None:
        doc = self._sample_doc()
        ev = "ACTIVE POLICY BND-001 enforces a strict burst cap of QUOTA-450RPS."
        start = doc.text.index(ev)
        end = start + len(ev)
        # Choose chunk size landing directly inside the evidence sentence.
        cut = start + 20
        chunks = chunk_document(doc, ChunkingConfig(strategy="fixed", chunk_size_chars=cut))
        self.assertFalse(evidence_span_intact(chunks, doc.doc_id, start, end))

    def test_evidence_span_intact_ignores_other_document_ids(self) -> None:
        doc = self._sample_doc()
        chunks = chunk_document(doc, ChunkingConfig(strategy="sentence", chunk_size_chars=300))
        self.assertFalse(evidence_span_intact(chunks, "DOC-9999", 0, 10))

    def test_unsupported_strategy_raises_policy_error(self) -> None:
        doc = self._sample_doc()
        with self.assertRaises(PolicyError):
            chunk_document(doc, ChunkingConfig(strategy="unknown"))

    def test_chunk_corpus_preserves_document_order(self) -> None:
        d1 = self._sample_doc()
        d2 = Document(
            doc_id="DOC-0002",
            title="Second",
            domain="identity",
            version=1,
            status="active",
            text="Short single sentence policy.",
        )
        chunks = chunk_corpus((d1, d2), ChunkingConfig(strategy="sentence", chunk_size_chars=260))
        self.assertEqual(chunks[-1].doc_id, "DOC-0002")


if __name__ == "__main__":
    unittest.main()
