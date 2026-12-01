"""Deterministic SHA-256 signed random-projection text embedder.

Python's built-in hash() changes across processes unless PYTHONHASHSEED is
pinned. Hashing n-grams with SHA-256 guarantees bit-identical dense vectors
across Python versions, operating systems, and CI runners with zero network
calls or model downloads.
"""

from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache

from rag_chunk_attr.config import EmbeddingConfig

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric and hyphenated code tokens."""
    return _TOKEN_RE.findall(text.lower())


@lru_cache(maxsize=65536)
def _project_feature(feature: str, dimensions: int, seed: int) -> tuple[int, float, int, float]:
    """Map a lexical feature deterministically to two signed vector buckets."""
    digest = hashlib.sha256(f"{seed}:{feature}".encode("utf-8")).digest()
    idx1 = int.from_bytes(digest[0:4], "big") % dimensions
    sign1 = 1.0 if (digest[4] & 1) == 0 else -1.0
    idx2 = int.from_bytes(digest[5:9], "big") % dimensions
    sign2 = 1.0 if (digest[9] & 1) == 0 else -1.0
    return idx1, sign1, idx2, sign2


class DeterministicEmbedder:
    """Offline dense vector encoder using seeded SHA-256 signed projections."""

    def __init__(self, config: EmbeddingConfig, seed: int = 42) -> None:
        self.config = config
        self.seed = seed

    def embed(self, text: str) -> tuple[float, ...]:
        """Encode text into an L2-normalized dense vector."""
        tokens = tokenize(text)
        dims = self.config.dimensions
        vec = [0.0] * dims
        if not tokens:
            return tuple(vec)

        # Upweight identifier-like tokens (codes with digits) slightly,
        # reflecting enterprise policy search behavior.
        for tok in tokens:
            weight = 1.6 if any(ch.isdigit() for ch in tok) else 1.0
            i1, s1, i2, s2 = _project_feature(tok, dims, self.seed)
            vec[i1] += s1 * weight
            vec[i2] += s2 * (0.5 * weight)

        if self.config.ngram_max >= 2 and len(tokens) >= 2:
            for a, b in zip(tokens, tokens[1:]):
                i1, s1, i2, s2 = _project_feature(f"{a}_{b}", dims, self.seed)
                vec[i1] += s1 * 0.75
                vec[i2] += s2 * 0.35

        if self.config.ngram_max >= 3 and len(tokens) >= 3:
            for a, b, c in zip(tokens, tokens[1:], tokens[2:]):
                i1, s1, i2, s2 = _project_feature(f"{a}_{b}_{c}", dims, self.seed)
                vec[i1] += s1 * 0.45
                vec[i2] += s2 * 0.20

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return tuple(vec)
        inv = 1.0 / norm
        return tuple(v * inv for v in vec)

    def embed_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        """Encode a list of texts in deterministic order."""
        return [self.embed(text) for text in texts]
