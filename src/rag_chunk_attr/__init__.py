"""Counterfactual stage-level failure attribution for RAG pipelines."""

from rag_chunk_attr.attribution import (
    AttributionReport,
    FailureStage,
    QueryAttribution,
    run_counterfactual_audit,
)
from rag_chunk_attr.config import AuditPolicy, PolicyError, load_policy

__version__ = "1.0.0"

__all__ = [
    "AttributionReport",
    "AuditPolicy",
    "FailureStage",
    "PolicyError",
    "QueryAttribution",
    "__version__",
    "load_policy",
    "run_counterfactual_audit",
]
