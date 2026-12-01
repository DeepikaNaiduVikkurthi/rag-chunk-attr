"""Property tests for PolicyBoundGenerator, oracle checks, and lexical faithfulness."""

from __future__ import annotations

import unittest

from rag_chunk_attr.corpus import BenchmarkQuery
from rag_chunk_attr.evaluator import (
    exact_answer_passes,
    lexical_faithfulness_score,
    naive_ragas_passes,
)
from rag_chunk_attr.pipeline import GenerationOutput, PolicyBoundGenerator


class TestEvaluatorAndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.gen = PolicyBoundGenerator()

    def test_generator_extracts_exact_token_when_code_and_value_cooccur(self) -> None:
        q = BenchmarkQuery(
            query_id="Q-002",
            cohort="standard",
            question="What is the limit in Runbook STD-001?",
            is_answerable=True,
            gold_doc_id="DOC-0001",
            gold_span_start=0,
            gold_span_end=40,
            gold_passage="ACTIVE POLICY STD-001: threshold is LIMIT-250MS.",
            expected_answer_token="LIMIT-250MS",
        )
        out = self.gen.generate(q, [q.gold_passage or ""])
        self.assertFalse(out.abstained)
        self.assertEqual(out.extracted_token, "LIMIT-250MS")
        self.assertTrue(exact_answer_passes(q, out))

    def test_generator_abstains_when_chunk_splits_code_from_value(self) -> None:
        q = BenchmarkQuery(
            query_id="Q-003",
            cohort="boundary_straddle",
            question="What burst cap does BND-001 enforce?",
            is_answerable=True,
            gold_doc_id="DOC-0002",
            gold_span_start=0,
            gold_span_end=60,
            gold_passage="ACTIVE POLICY BND-001 enforces QUOTA-500RPS.",
            expected_answer_token="QUOTA-500RPS",
        )
        split_passages = ["ACTIVE POLICY BND-001 enforces ", "a burst cap of QUOTA-500RPS."]
        out = self.gen.generate(q, split_passages)
        self.assertTrue(out.abstained)
        self.assertFalse(exact_answer_passes(q, out))

    def test_deprecated_chunk_ranked_first_causes_wrong_token_and_false_ragas_pass(self) -> None:
        q = BenchmarkQuery(
            query_id="Q-004",
            cohort="version_distractor",
            question="What is the current retention window VER-001?",
            is_answerable=True,
            gold_doc_id="DOC-0003",
            gold_span_start=0,
            gold_span_end=50,
            gold_passage="CURRENT REVISION VER-001: TTL-90D.",
            expected_answer_token="TTL-90D",
            distractor_token="TTL-10D",
        )
        context = [
            "DEPRECATED v1 VER-001 retention window TTL-10D.",
            "CURRENT REVISION VER-001: TTL-90D.",
        ]
        out = self.gen.generate(q, context)
        self.assertEqual(out.extracted_token, "TTL-10D")
        self.assertFalse(exact_answer_passes(q, out))
        self.assertTrue(naive_ragas_passes(out, context, threshold=0.55))

    def test_unanswerable_query_passes_only_on_abstention(self) -> None:
        q = BenchmarkQuery(
            query_id="Q-010",
            cohort="unanswerable_trap",
            question="What financial penalty rate is in TRP-001?",
            is_answerable=False,
            gold_doc_id="DOC-0010",
            gold_span_start=0,
            gold_span_end=40,
            gold_passage="Operational memo TRP-001 has no penalty rate.",
            expected_answer_token=None,
        )
        abstain = GenerationOutput("INSUFFICIENT_EVIDENCE", None, True)
        halluc = GenerationOutput("Penalty rate is 2.5% for TRP-001.", "EST-2.5%", False)
        self.assertTrue(exact_answer_passes(q, abstain))
        self.assertFalse(exact_answer_passes(q, halluc))
        self.assertEqual(lexical_faithfulness_score(abstain, ["any"]), 1.0)
        self.assertFalse(naive_ragas_passes(abstain, ["any"], threshold=0.5))

    def test_lexical_faithfulness_returns_zero_for_empty_answer_tokens(self) -> None:
        out = GenerationOutput("the is a", None, False)
        self.assertEqual(lexical_faithfulness_score(out, ["some context"]), 0.0)


if __name__ == "__main__":
    unittest.main()
