"""Exact flat cosine index and deterministic IVF coarse-quantized ANN index.

Both indexes return the exact count of candidate vectors scored per query so
retrieval cost is measured as a machine-independent scan ratio rather than
runner-dependent wall-clock milliseconds.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from rag_chunk_attr.chunker import Chunk


def cosine_similarity(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Compute dot product of two L2-normalized vectors."""
    return sum(x * y for x, y in zip(a, b))


@dataclass(frozen=True)
class SearchHit:
    """Single retrieved chunk with its similarity score."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class SearchResult:
    """Top-k retrieval results paired with exact candidate-scan accounting."""

    hits: tuple[SearchHit, ...]
    candidates_scored: int


class FlatCosineIndex:
    """Exact brute-force cosine index serving as the retrieval oracle."""

    def __init__(self, chunks: list[Chunk], vectors: list[tuple[float, ...]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have identical length")
        self._chunks = chunks
        self._vectors = vectors

    @property
    def size(self) -> int:
        """Total number of indexed chunks."""
        return len(self._chunks)

    def search(self, query_vec: tuple[float, ...], top_k: int) -> SearchResult:
        """Score every chunk vector and return deterministic top-k hits."""
        scored = [
            (cosine_similarity(query_vec, vec), chunk.chunk_id, chunk)
            for chunk, vec in zip(self._chunks, self._vectors)
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        hits = tuple(SearchHit(chunk=c, score=s) for s, _, c in scored[:top_k])
        return SearchResult(hits=hits, candidates_scored=len(self._chunks))


class IVFCosineIndex:
    """Deterministic coarse-quantized IVF index mirroring FAISS IndexIVFFlat."""

    def __init__(
        self,
        chunks: list[Chunk],
        vectors: list[tuple[float, ...]],
        num_clusters: int,
        iterations: int = 4,
        seed: int = 42,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have identical length")
        if num_clusters < 1:
            raise ValueError("num_clusters must be >= 1")
        if not chunks:
            raise ValueError("cannot build IVF index on empty chunk list")

        self._chunks = chunks
        self._vectors = vectors
        self.num_clusters = min(num_clusters, len(chunks))
        self._centroids, self._lists = self._fit(iterations, seed)

    def _fit(
        self,
        iterations: int,
        seed: int,
    ) -> tuple[list[tuple[float, ...]], list[list[int]]]:
        """Run deterministic seeded centroid sampling and spherical k-means."""
        n = len(self._vectors)
        k = self.num_clusters
        dims = len(self._vectors[0])
        rng = random.Random(seed)
        init_indices = rng.sample(range(n), k)
        centroids = [self._vectors[idx] for idx in init_indices]
        lists: list[list[int]] = [[] for _ in range(k)]

        for _ in range(iterations):
            lists = [[] for _ in range(k)]
            for idx, vec in enumerate(self._vectors):
                best_c = 0
                best_sim = -2.0
                for c_idx, centroid in enumerate(centroids):
                    sim = cosine_similarity(vec, centroid)
                    if sim > best_sim:
                        best_sim = sim
                        best_c = c_idx
                lists[best_c].append(idx)

            new_centroids: list[tuple[float, ...]] = []
            for c_idx, members in enumerate(lists):
                if not members:
                    new_centroids.append(centroids[c_idx])
                    continue
                acc = [0.0] * dims
                for m_idx in members:
                    mv = self._vectors[m_idx]
                    for d in range(dims):
                        acc[d] += mv[d]
                norm = math.sqrt(sum(v * v for v in acc))
                if norm == 0.0:
                    new_centroids.append(centroids[c_idx])
                else:
                    inv = 1.0 / norm
                    new_centroids.append(tuple(v * inv for v in acc))
            centroids = new_centroids

        return centroids, lists

    @property
    def size(self) -> int:
        """Total number of indexed chunks."""
        return len(self._chunks)

    def search(self, query_vec: tuple[float, ...], top_k: int, nprobe: int) -> SearchResult:
        """Probe top nprobe coarse centroids and rank chunks in those lists."""
        if nprobe < 1:
            raise ValueError("nprobe must be >= 1")
        effective_probe = min(nprobe, self.num_clusters)

        centroid_scores = [
            (cosine_similarity(query_vec, c), idx)
            for idx, c in enumerate(self._centroids)
        ]
        centroid_scores.sort(key=lambda item: (-item[0], item[1]))
        probed_ids = [idx for _, idx in centroid_scores[:effective_probe]]

        candidates_scored = self.num_clusters
        scored: list[tuple[float, str, Chunk]] = []
        for cluster_id in probed_ids:
            members = self._lists[cluster_id]
            candidates_scored += len(members)
            for m_idx in members:
                chunk = self._chunks[m_idx]
                sim = cosine_similarity(query_vec, self._vectors[m_idx])
                scored.append((sim, chunk.chunk_id, chunk))

        scored.sort(key=lambda item: (-item[0], item[1]))
        hits = tuple(SearchHit(chunk=c, score=s) for s, _, c in scored[:top_k])
        return SearchResult(hits=hits, candidates_scored=candidates_scored)
