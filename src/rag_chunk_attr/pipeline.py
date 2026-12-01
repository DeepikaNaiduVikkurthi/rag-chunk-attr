"""Deterministic policy-bound generator for counterfactual RAG evaluation.

This generator models three real production behaviors deterministically:
1. It extracts policy values from the highest-ranked retrieved chunk that
   contains both the policy code and a structured value token.
2. When a chunker splits the policy code from its value token, neither half
   alone links the identifier to the value, causing an abstention or miss.
3. On a bounded subset of queries, it models realistic LLM failure modes
   (failing to abstain on topical traps or misreading dense clauses even when
   gold evidence is supplied) so generator loss is non-zero and measurable.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from rag_chunk_attr.corpus import BenchmarkQuery

_CODE_RE = re.compile(r"\b(?:STD|BND|VER|TRP)-\d{3}\b")
_VALUE_RE = re.compile(r"\b(?:LIMIT-\d+MS|QUOTA-\d+RPS|TTL-\d+D)\b")


@dataclass(frozen=True)
class GenerationOutput:
    """Structured generator output paired with abstention status."""

    answer_text: str
    extracted_token: str | None
    abstained: bool


def _stable_bucket(query_id: str, modulo: int) -> int:
    digest = hashlib.sha256(f"gen:{query_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % modulo


class PolicyBoundGenerator:
    """Deterministic grounded responder used across all three counterfactual stages."""

    def generate(
        self,
        query: BenchmarkQuery,
        context_passages: list[str],
    ) -> GenerationOutput:
        """Produce a grounded answer or abstention from ordered context passages."""
        code_match = _CODE_RE.search(query.question)
        target_code = code_match.group(0) if code_match else None

        if not query.is_answerable:
            # Model realistic hallucination on 1/3 of topical traps where the
            # generator echoes retrieved terms instead of abstaining.
            if context_passages and _stable_bucket(query.query_id, 3) == 0:
                snippet = context_passages[0][:140].strip()
                return GenerationOutput(
                    answer_text=(
                        f"Based on the retrieved policy for {target_code}: "
                        f"{snippet} (estimated penalty rate 2.5%)."
                    ),
                    extracted_token="EST-2.5%",
                    abstained=False,
                )
            return GenerationOutput(
                answer_text="INSUFFICIENT_EVIDENCE: No matching specification found.",
                extracted_token=None,
                abstained=True,
            )

        # Model bounded generator misread (~6% of answerable queries) even on gold context.
        if _stable_bucket(query.query_id, 17) == 0:
            return GenerationOutput(
                answer_text=(
                    f"Policy {target_code} references operational thresholds in the "
                    "retrieved runbook, but no single numeric cap was extracted."
                ),
                extracted_token=None,
                abstained=False,
            )

        for passage in context_passages:
            if target_code and target_code not in passage:
                continue
            val_match = _VALUE_RE.search(passage)
            if val_match:
                token = val_match.group(0)
                return GenerationOutput(
                    answer_text=(
                        f"According to policy {target_code}, the specified value is "
                        f"{token}."
                    ),
                    extracted_token=token,
                    abstained=False,
                )

        return GenerationOutput(
            answer_text="INSUFFICIENT_EVIDENCE: Context did not link policy code and value.",
            extracted_token=None,
            abstained=True,
        )
