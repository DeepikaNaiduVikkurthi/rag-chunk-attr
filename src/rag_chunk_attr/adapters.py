"""Offline wire-format adapters and validation-before-import bridges.

Optional production backends (FAISS, Sentence Transformers, Vertex AI Search,
and OpenAI GPT-4) live behind explicit adapter boundaries. All input contracts
are validated BEFORE importing any optional package so no-extras environments
fail fast on invalid arguments instead of raising ModuleNotFoundError first.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class AdapterValidationError(ValueError):
    """Raised when an adapter request violates contract constraints."""


@dataclass(frozen=True)
class VertexSearchPayload:
    """Offline wire representation of a Google Cloud Vertex AI Search request."""

    serving_config: str
    query: str
    page_size: int
    filter_expression: str


def build_vertex_ai_search_request(
    *,
    project_id: str,
    location: str,
    data_store_id: str,
    query: str,
    top_k: int = 5,
    status_filter: str = "active",
) -> dict[str, Any]:
    """Build a Vertex AI Discovery Engine search JSON payload offline."""
    if not project_id.strip() or not data_store_id.strip():
        raise AdapterValidationError("project_id and data_store_id must be non-empty")
    if not query.strip():
        raise AdapterValidationError("query must be non-empty")
    if top_k < 1 or top_k > 50:
        raise AdapterValidationError("top_k must be between 1 and 50")

    serving_config = (
        f"projects/{project_id}/locations/{location}/collections/default_collection/"
        f"dataStores/{data_store_id}/servingConfigs/default_search"
    )
    return {
        "servingConfig": serving_config,
        "query": query.strip(),
        "pageSize": top_k,
        "filter": f'status: ANY("{status_filter}")',
        "contentSearchSpec": {
            "snippetSpec": {"returnSnippet": True},
            "extractiveContentSpec": {"maxExtractiveAnswerCount": 1},
        },
    }


def build_openai_gpt4_request(
    *,
    question: str,
    context_passages: list[str],
    model: str = "gpt-4",
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build an OpenAI Chat Completions wire payload for grounded RAG answering."""
    if not question.strip():
        raise AdapterValidationError("question must be non-empty")
    if not context_passages:
        raise AdapterValidationError("context_passages must contain at least one passage")
    if not (0.0 <= temperature <= 1.0):
        raise AdapterValidationError("temperature must be between 0.0 and 1.0")

    numbered = "\n\n".join(
        f"[{idx}] {text}" for idx, text in enumerate(context_passages, start=1)
    )
    return {
        "model": model,
        "temperature": temperature,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer strictly from the numbered context passages. "
                    "Reply INSUFFICIENT_EVIDENCE if the answer is absent."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{numbered}\n\nQuestion: {question.strip()}",
            },
        ],
    }


def build_faiss_ivf_index(
    vectors: list[tuple[float, ...]],
    *,
    num_clusters: int,
    nprobe: int,
) -> Any:
    """Validate IVF parameters BEFORE importing optional faiss-cpu backend."""
    if not vectors:
        raise AdapterValidationError("vectors must be non-empty")
    dims = len(vectors[0])
    if dims < 2:
        raise AdapterValidationError("vector dimension must be at least 2")
    if any(len(v) != dims for v in vectors):
        raise AdapterValidationError("all vectors must share identical dimension")
    if num_clusters < 1 or num_clusters > len(vectors):
        raise AdapterValidationError("num_clusters must be between 1 and len(vectors)")
    if nprobe < 1 or nprobe > num_clusters:
        raise AdapterValidationError("nprobe must be between 1 and num_clusters")

    import faiss  # type: ignore[import-not-found]
    import numpy as np

    mat = np.asarray(vectors, dtype="float32")
    quantizer = faiss.IndexFlatIP(dims)
    index = faiss.IndexIVFFlat(quantizer, dims, num_clusters, faiss.METRIC_INNER_PRODUCT)
    index.train(mat)
    index.add(mat)
    index.nprobe = nprobe
    return index


def encode_with_sentence_transformers(
    texts: list[str],
    *,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> list[tuple[float, ...]]:
    """Validate inputs BEFORE importing optional sentence-transformers backend."""
    if not texts:
        raise AdapterValidationError("texts must be non-empty")
    if not model_name.strip():
        raise AdapterValidationError("model_name must be non-empty")
    if any(not isinstance(t, str) for t in texts):
        raise AdapterValidationError("all elements in texts must be strings")

    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    model = SentenceTransformer(model_name)
    encoded = model.encode(texts, normalize_embeddings=True)
    return [tuple(float(x) for x in row) for row in encoded]
