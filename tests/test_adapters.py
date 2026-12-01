"""Property tests for offline wire adapters and validation-before-import invariants."""

from __future__ import annotations

import builtins
import sys
import types
import unittest

from rag_chunk_attr.adapters import (
    AdapterValidationError,
    build_faiss_ivf_index,
    build_openai_gpt4_request,
    build_vertex_ai_search_request,
    encode_with_sentence_transformers,
)


class TestOfflineWireAdapters(unittest.TestCase):
    def test_vertex_ai_search_payload_matches_discovery_engine_contract(self) -> None:
        payload = build_vertex_ai_search_request(
            project_id="ml-prod-123",
            location="global",
            data_store_id="enterprise-runbooks",
            query="p99 circuit breaker threshold",
            top_k=5,
        )
        self.assertIn("projects/ml-prod-123/locations/global", payload["servingConfig"])
        self.assertEqual(payload["pageSize"], 5)
        self.assertIn("active", payload["filter"])

    def test_vertex_ai_search_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(AdapterValidationError):
            build_vertex_ai_search_request(
                project_id="", location="global", data_store_id="ds", query="q"
            )
        with self.assertRaises(AdapterValidationError):
            build_vertex_ai_search_request(
                project_id="p", location="global", data_store_id="ds", query="   "
            )
        with self.assertRaises(AdapterValidationError):
            build_vertex_ai_search_request(
                project_id="p", location="global", data_store_id="ds", query="q", top_k=0
            )

    def test_openai_gpt4_payload_embeds_numbered_passages(self) -> None:
        payload = build_openai_gpt4_request(
            question="What is the burst cap?",
            context_passages=["Passage one.", "Passage two."],
        )
        self.assertEqual(payload["model"], "gpt-4")
        self.assertEqual(payload["temperature"], 0.0)
        self.assertIn("[1] Passage one.", payload["messages"][1]["content"])
        self.assertIn("[2] Passage two.", payload["messages"][1]["content"])

    def test_openai_gpt4_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(AdapterValidationError):
            build_openai_gpt4_request(question="", context_passages=["a"])
        with self.assertRaises(AdapterValidationError):
            build_openai_gpt4_request(question="q", context_passages=[])
        with self.assertRaises(AdapterValidationError):
            build_openai_gpt4_request(question="q", context_passages=["a"], temperature=1.5)

    def test_faiss_validation_runs_before_optional_import(self) -> None:
        """Pin CI trap #1: bad inputs must raise AdapterValidationError even without faiss."""
        real_import = builtins.__import__

        def refuse_faiss(name: str, *args, **kwargs):
            if name.startswith("faiss"):
                raise ModuleNotFoundError("No module named 'faiss'")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = refuse_faiss
        try:
            with self.assertRaises(AdapterValidationError):
                build_faiss_ivf_index([], num_clusters=2, nprobe=1)
            with self.assertRaises(AdapterValidationError):
                build_faiss_ivf_index([(1.0,)], num_clusters=1, nprobe=1)
            with self.assertRaises(AdapterValidationError):
                build_faiss_ivf_index([(1.0, 0.0), (1.0,)], num_clusters=1, nprobe=1)
            with self.assertRaises(AdapterValidationError):
                build_faiss_ivf_index([(1.0, 0.0)], num_clusters=4, nprobe=1)
            with self.assertRaises(AdapterValidationError):
                build_faiss_ivf_index([(1.0, 0.0), (0.0, 1.0)], num_clusters=2, nprobe=5)
        finally:
            builtins.__import__ = real_import

    def test_faiss_adapter_trains_and_sets_nprobe_on_fake_backend(self) -> None:
        fake_faiss = types.ModuleType("faiss")

        class _FakeIVF:
            def __init__(self, quantizer, dims, nlist, metric):
                self.dims = dims
                self.nlist = nlist
                self.trained = False
                self.added = 0
                self.nprobe = 0

            def train(self, mat):
                self.trained = True

            def add(self, mat):
                self.added = len(mat)

        fake_faiss.METRIC_INNER_PRODUCT = 0
        fake_faiss.IndexFlatIP = lambda dims: ("flat", dims)
        fake_faiss.IndexIVFFlat = _FakeIVF

        old = sys.modules.get("faiss")
        sys.modules["faiss"] = fake_faiss
        try:
            idx = build_faiss_ivf_index(
                [(1.0, 0.0), (0.0, 1.0)],
                num_clusters=2,
                nprobe=2,
            )
            self.assertTrue(idx.trained)
            self.assertEqual(idx.added, 2)
            self.assertEqual(idx.nprobe, 2)
        finally:
            if old is None:
                sys.modules.pop("faiss", None)
            else:
                sys.modules["faiss"] = old

    def test_sentence_transformers_validation_runs_before_optional_import(self) -> None:
        real_import = builtins.__import__

        def refuse_st(name: str, *args, **kwargs):
            if name.startswith("sentence_transformers"):
                raise ModuleNotFoundError("No module named 'sentence_transformers'")
            return real_import(name, *args, **kwargs)

        builtins.__import__ = refuse_st
        try:
            with self.assertRaises(AdapterValidationError):
                encode_with_sentence_transformers([])
            with self.assertRaises(AdapterValidationError):
                encode_with_sentence_transformers(["hello"], model_name="")
            with self.assertRaises(AdapterValidationError):
                encode_with_sentence_transformers([123])  # type: ignore[list-item]
        finally:
            builtins.__import__ = real_import

    def test_sentence_transformers_adapter_encodes_with_fake_backend(self) -> None:
        fake_st = types.ModuleType("sentence_transformers")

        class _FakeModel:
            def __init__(self, name: str):
                self.name = name

            def encode(self, texts, normalize_embeddings=True):
                return [[0.6, 0.8] for _ in texts]

        fake_st.SentenceTransformer = _FakeModel
        old = sys.modules.get("sentence_transformers")
        sys.modules["sentence_transformers"] = fake_st
        try:
            vecs = encode_with_sentence_transformers(["doc a", "doc b"])
            self.assertEqual(vecs, [(0.6, 0.8), (0.6, 0.8)])
        finally:
            if old is None:
                sys.modules.pop("sentence_transformers", None)
            else:
                sys.modules["sentence_transformers"] = old


if __name__ == "__main__":
    unittest.main()
