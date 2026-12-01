"""Property tests for CLI output modes, exit codes, and SQLite export."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from rag_chunk_attr.cli import main

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestCLI(unittest.TestCase):
    def _write_small_policy(self, directory: str) -> Path:
        path = Path(directory) / "policy.json"
        payload = {
            "seed": 42,
            "corpus": {
                "num_documents": 60,
                "num_queries": 20,
                "boundary_straddle_count": 6,
                "version_distractor_count": 4,
                "unanswerable_trap_count": 2,
            },
            "chunking": {"strategy": "fixed", "chunk_size_chars": 260, "overlap_chars": 0},
            "embeddings": {"dimensions": 64, "ngram_max": 2},
            "index": {"num_clusters": 6, "nprobe": 1, "top_k": 5},
            "evaluation": {
                "faithfulness_threshold": 0.55,
                "min_token_overlap": 0.45,
                "confidence_level": 0.95,
                "target_sla_error_rate": 0.005,
            },
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_cli_json_mode_returns_zero_and_valid_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._write_small_policy(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["audit", "--policy", str(policy), "--json"])
            self.assertEqual(rc, 0)
            data = json.loads(buf.getvalue())
            self.assertEqual(data["num_queries"], 20)
            self.assertIn("CHUNK_BOUNDARY_LOSS", data["stage_counts"])

    def test_cli_compare_mode_prints_baseline_and_remediated_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._write_small_policy(tmp)
            db = Path(tmp) / "out.sqlite"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["audit", "--policy", str(policy), "--compare", "--sqlite-out", str(db)])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Baseline vs. Remediated RAG Pipeline Comparison", out)
            self.assertTrue(db.is_file())

    def test_cli_returns_exit_code_2_when_min_e2e_pass_gate_trips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._write_small_policy(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["audit", "--policy", str(policy), "--min-e2e-pass", "99.9"])
            self.assertEqual(rc, 2)

    def test_cli_returns_exit_code_3_on_invalid_policy(self) -> None:
        err = io.StringIO()
        with redirect_stderr(err):
            rc = main(["audit", "--policy", str(REPO_ROOT / "config" / "missing.json")])
        self.assertEqual(rc, 3)
        self.assertIn("Policy error:", err.getvalue())


if __name__ == "__main__":
    unittest.main()
