"""Property tests for corpus generation, SHA-256 embeddings, and IVF/flat indexes."""

from __future__ import annotations

import math
import unittest

from rag_chunk_attr.chunker import chunk_corpus
from rag_chunk_attr.config import ChunkingConfig, CorpusConfig, EmbeddingConfig
from rag_chunk_attr.corpus import generate_corpus
from rag_chunk_attr.embeddings import DeterministicEmbedder, tokenize
from rag_chunk_attr.index import FlatCosineIndex, IVFCosineIndex, cosine_similarity


class TestCorpusAndEmbeddings(unittest.TestCase):
    def test_corpus_generation_is_bit_identical_for_same_seed(self) -> None:
        cfg = CorpusConfig(
            num_documents=80,
            num_queries=20,
            boundary_straddle_count=5,
            version_distractor_count=4,
            unanswerable_trap_count=3,
        )
        c1 = generate_corpus(cfg, seed=42)
        c2 = generate_corpus(cfg, seed=42)
        self.assertEqual(c1.documents, c2.documents)
        self.assertEqual(c1.queries, c2.queries)
        self.assertEqual(len(c1.documents), 80)
        self.assertEqual(len(c1.queries), 20)

    def test_boundary_straddle_queries_actually_cross_260_char_offset(self) -> None:
        cfg = CorpusConfig(
            num_documents=80,
            num_queries=20,
            boundary_straddle_count=6,
            version_distractor_count=4,
            unanswerable_trap_count=2,
        )
        corpus = generate_corpus(cfg, seed=42)
        straddlers = [q for q in corpus.queries if q.cohort == "boundary_straddle"]
        self.assertEqual(len(straddlers), 6)
        for q in straddlers:
            assert q.gold_span_start is not None and q.gold_span_end is not None
            self.assertLess(q.gold_span_start, 260)
            self.assertGreater(q.gold_span_end, 260)

    def test_embedder_produces_unit_norm_vectors_across_ngram_settings(self) -> None:
        for ngram in (1, 2, 3):
            emb = DeterministicEmbedder(EmbeddingConfig(dimensions=64, ngram_max=ngram), seed=7)
            vec = emb.embed("ACTIVE POLICY STD-001 circuit breaker LIMIT-120MS")
            self.assertEqual(len(vec), 64)
            norm = math.sqrt(sum(v * v for v in vec))
            self.assertAlmostEqual(norm, 1.0, places=6)

    def test_embedder_handles_empty_text_without_div_zero(self) -> None:
        emb = DeterministicEmbedder(EmbeddingConfig(dimensions=32, ngram_max=2))
        vec = emb.embed("   !!!   ")
        self.assertEqual(vec, (0.0,) * 32)

    def test_tokenize_preserves_hyphenated_policy_codes(self) -> None:
        toks = tokenize("Check STD-012 and QUOTA-450RPS now.")
        self.assertIn("std-012", toks)
        self.assertIn("quota-450rps", toks)


class TestIndexes(unittest.TestCase):
    def setUp(self) -> None:
        cfg = CorpusConfig(
            num_documents=60,
            num_queries=16,
            boundary_straddle_count=4,
            version_distractor_count=3,
            unanswerable_trap_count=2,
        )
        self.corpus = generate_corpus(cfg, seed=42)
        self.chunks = chunk_corpus(
            self.corpus.documents,
            ChunkingConfig(strategy="fixed", chunk_size_chars=260),
        )
        self.embedder = DeterministicEmbedder(EmbeddingConfig(dimensions=64, ngram_max=2))
        self.vecs = self.embedder.embed_batch([c.text for c in self.chunks])

    def test_flat_index_scores_all_chunks_and_matches_full_nprobe_ivf(self) -> None:
        flat = FlatCosineIndex(self.chunks, self.vecs)
        ivf = IVFCosineIndex(self.chunks, self.vecs, num_clusters=8, seed=42)
        q_vec = self.embedder.embed(self.corpus.queries[0].question)

        flat_res = flat.search(q_vec, top_k=5)
        ivf_full = ivf.search(q_vec, top_k=5, nprobe=8)

        self.assertEqual(flat_res.candidates_scored, flat.size)
        self.assertEqual(ivf_full.candidates_scored, ivf.size + 8)
        self.assertEqual(
            [h.chunk.chunk_id for h in flat_res.hits],
            [h.chunk.chunk_id for h in ivf_full.hits],
        )

    def test_ivf_lower_nprobe_scores_fewer_candidates_than_flat(self) -> None:
        flat = FlatCosineIndex(self.chunks, self.vecs)
        ivf = IVFCosineIndex(self.chunks, self.vecs, num_clusters=8, seed=42)
        q_vec = self.embedder.embed(self.corpus.queries[0].question)
        ivf_low = ivf.search(q_vec, top_k=5, nprobe=1)
        self.assertLess(ivf_low.candidates_scored, flat.size)

    def test_index_rejects_mismatched_lengths_and_invalid_params(self) -> None:
        with self.assertRaises(ValueError):
            FlatCosineIndex(self.chunks[:2], self.vecs[:1])
        with self.assertRaises(ValueError):
            IVFCosineIndex(self.chunks[:2], self.vecs[:1], num_clusters=2)
        with self.assertRaises(ValueError):
            IVFCosineIndex(self.chunks, self.vecs, num_clusters=0)
        with self.assertRaises(ValueError):
            IVFCosineIndex([], [], num_clusters=2)
        ivf = IVFCosineIndex(self.chunks, self.vecs, num_clusters=4)
        with self.assertRaises(ValueError):
            ivf.search(self.vecs[0], top_k=3, nprobe=0)

    def test_cosine_similarity_of_identical_unit_vector_is_one(self) -> None:
        self.assertAlmostEqual(cosine_similarity(self.vecs[0], self.vecs[0]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
