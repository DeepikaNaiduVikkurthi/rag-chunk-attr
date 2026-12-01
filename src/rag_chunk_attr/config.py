"""Policy schema, JSON loading, and boundary validation for audit runs.

This module keeps all corpus sizes, chunking parameters, ANN index settings,
and evaluation thresholds out of code so every experiment is controlled from
an explicit policy file or typed override.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

VALID_CHUNK_STRATEGIES = ("fixed", "overlap", "sentence")


class PolicyError(ValueError):
    """Raised when an audit policy violates an architectural invariant."""


@dataclass(frozen=True)
class CorpusConfig:
    """Sizing and adversarial cohort counts for the deterministic benchmark."""

    num_documents: int = 1200
    num_queries: int = 200
    boundary_straddle_count: int = 56
    version_distractor_count: int = 32
    unanswerable_trap_count: int = 24


@dataclass(frozen=True)
class ChunkingConfig:
    """Document splitting strategy and character window parameters."""

    strategy: str = "fixed"
    chunk_size_chars: int = 260
    overlap_chars: int = 0


@dataclass(frozen=True)
class EmbeddingConfig:
    """Deterministic projection vector settings."""

    dimensions: int = 192
    ngram_max: int = 2


@dataclass(frozen=True)
class IndexConfig:
    """Coarse-quantized IVF ANN and retrieval depth settings."""

    num_clusters: int = 24
    nprobe: int = 2
    top_k: int = 5


@dataclass(frozen=True)
class EvaluationConfig:
    """Faithfulness gate, resolution floor, and SLA target parameters."""

    faithfulness_threshold: float = 0.55
    min_token_overlap: float = 0.45
    confidence_level: float = 0.95
    target_sla_error_rate: float = 0.005


@dataclass(frozen=True)
class AuditPolicy:
    """Complete, validated configuration for a counterfactual RAG audit."""

    seed: int = 42
    corpus: CorpusConfig = CorpusConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    embeddings: EmbeddingConfig = EmbeddingConfig()
    index: IndexConfig = IndexConfig()
    evaluation: EvaluationConfig = EvaluationConfig()

    def validate(self) -> None:
        """Verify all policy invariants before any index or corpus work starts."""
        if self.seed < 0:
            raise PolicyError("seed must be non-negative")
        c = self.corpus
        if c.num_documents < 20:
            raise PolicyError("num_documents must be at least 20")
        if c.num_queries < 10:
            raise PolicyError("num_queries must be at least 10")
        special = (
            c.boundary_straddle_count
            + c.version_distractor_count
            + c.unanswerable_trap_count
        )
        if special > c.num_queries:
            raise PolicyError(
                "sum of adversarial cohort counts cannot exceed num_queries"
            )
        if min(
            c.boundary_straddle_count,
            c.version_distractor_count,
            c.unanswerable_trap_count,
        ) < 0:
            raise PolicyError("adversarial cohort counts must be non-negative")

        ch = self.chunking
        if ch.strategy not in VALID_CHUNK_STRATEGIES:
            raise PolicyError(
                f"chunking.strategy must be one of {VALID_CHUNK_STRATEGIES}"
            )
        if ch.chunk_size_chars < 80:
            raise PolicyError("chunk_size_chars must be at least 80")
        if ch.overlap_chars < 0 or ch.overlap_chars >= ch.chunk_size_chars:
            raise PolicyError(
                "overlap_chars must be non-negative and strictly less than chunk_size_chars"
            )

        emb = self.embeddings
        if emb.dimensions < 16 or emb.dimensions > 2048:
            raise PolicyError("embeddings.dimensions must be between 16 and 2048")
        if emb.ngram_max not in (1, 2, 3):
            raise PolicyError("embeddings.ngram_max must be 1, 2, or 3")

        idx = self.index
        if idx.num_clusters < 2:
            raise PolicyError("index.num_clusters must be at least 2")
        if idx.nprobe < 1 or idx.nprobe > idx.num_clusters:
            raise PolicyError("index.nprobe must be between 1 and num_clusters")
        if idx.top_k < 1 or idx.top_k > 50:
            raise PolicyError("index.top_k must be between 1 and 50")

        ev = self.evaluation
        if not (0.0 < ev.faithfulness_threshold <= 1.0):
            raise PolicyError("faithfulness_threshold must be in (0, 1]")
        if not (0.0 < ev.min_token_overlap <= 1.0):
            raise PolicyError("min_token_overlap must be in (0, 1]")
        if not (0.5 <= ev.confidence_level < 1.0):
            raise PolicyError("confidence_level must be in [0.5, 1.0)")
        if not (0.0 < ev.target_sla_error_rate < 1.0):
            raise PolicyError("target_sla_error_rate must be in (0, 1)")

    def with_overrides(
        self,
        *,
        strategy: str | None = None,
        chunk_size_chars: int | None = None,
        overlap_chars: int | None = None,
        nprobe: int | None = None,
        top_k: int | None = None,
    ) -> AuditPolicy:
        """Return a validated copy of the policy with selected fields replaced."""
        new_chunking = replace(
            self.chunking,
            strategy=strategy if strategy is not None else self.chunking.strategy,
            chunk_size_chars=(
                chunk_size_chars
                if chunk_size_chars is not None
                else self.chunking.chunk_size_chars
            ),
            overlap_chars=(
                overlap_chars
                if overlap_chars is not None
                else self.chunking.overlap_chars
            ),
        )
        new_index = replace(
            self.index,
            nprobe=nprobe if nprobe is not None else self.index.nprobe,
            top_k=top_k if top_k is not None else self.index.top_k,
        )
        updated = replace(self, chunking=new_chunking, index=new_index)
        updated.validate()
        return updated


def _require_dict(raw: dict[str, Any], key: str) -> dict[str, Any]:
    val = raw.get(key, {})
    if not isinstance(val, dict):
        raise PolicyError(f"policy section '{key}' must be a JSON object")
    return val


def load_policy(path: str | Path) -> AuditPolicy:
    """Load and validate an AuditPolicy from a JSON file."""
    policy_path = Path(path)
    if not policy_path.is_file():
        raise PolicyError(f"policy file not found: {policy_path}")
    try:
        raw = json.loads(policy_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PolicyError(f"invalid JSON in policy file: {exc}") from exc
    if not isinstance(raw, dict):
        raise PolicyError("policy root must be a JSON object")

    try:
        policy = AuditPolicy(
            seed=int(raw.get("seed", 42)),
            corpus=CorpusConfig(**_require_dict(raw, "corpus")),
            chunking=ChunkingConfig(**_require_dict(raw, "chunking")),
            embeddings=EmbeddingConfig(**_require_dict(raw, "embeddings")),
            index=IndexConfig(**_require_dict(raw, "index")),
            evaluation=EvaluationConfig(**_require_dict(raw, "evaluation")),
        )
    except TypeError as exc:
        raise PolicyError(f"unexpected field in policy JSON: {exc}") from exc

    policy.validate()
    return policy
