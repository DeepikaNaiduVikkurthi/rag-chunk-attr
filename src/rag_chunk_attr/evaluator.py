"""Oracle verdict checker and RAGAS-style lexical faithfulness scorer.

Keeping the ground-truth oracle separate from the lexical faithfulness proxy
lets the audit measure how often a standard faithfulness metric silently marks
an ungrounded or wrong-version answer as passing.
"""

from __future__ import annotations

from rag_chunk_attr.corpus import BenchmarkQuery
from rag_chunk_attr.embeddings import tokenize
from rag_chunk_attr.pipeline import GenerationOutput

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "in",
        "for",
        "of",
        "to",
        "on",
        "by",
        "and",
        "or",
        "with",
        "no",
        "not",
        "this",
        "that",
        "based",
        "according",
        "specified",
        "value",
        "policy",
        "retrieved",
    }
)


def exact_answer_passes(query: BenchmarkQuery, output: GenerationOutput) -> bool:
    """Return True if the generator matches the ground-truth oracle expectation."""
    if not query.is_answerable:
        return output.abstained
    if output.abstained or output.extracted_token is None:
        return False
    return output.extracted_token == query.expected_answer_token


def lexical_faithfulness_score(
    output: GenerationOutput,
    context_passages: list[str],
) -> float:
    """Compute fraction of content tokens in the answer supported by context."""
    if output.abstained:
        return 1.0
    ans_tokens = [t for t in tokenize(output.answer_text) if t not in _STOPWORDS]
    if not ans_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for passage in context_passages:
        ctx_tokens.update(tokenize(passage))
    supported = sum(1 for tok in ans_tokens if tok in ctx_tokens)
    return round(supported / len(ans_tokens), 4)


def naive_ragas_passes(
    output: GenerationOutput,
    context_passages: list[str],
    threshold: float,
) -> bool:
    """Simulate a standard faithfulness-only RAGAS gate that lacks gold labels."""
    if output.abstained:
        return False
    return lexical_faithfulness_score(output, context_passages) >= threshold
