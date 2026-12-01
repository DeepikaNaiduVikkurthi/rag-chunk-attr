"""SQLite persistence layer applying sql/schema.sql and sql/attribution_views.sql.

Persisting attribution traces into relational tables allows downstream BI
dashboards (BigQuery, QuickSight, Tableau, or Streamlit) to slice false passes
and stage breakdown shares with standard SQL.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rag_chunk_attr.attribution import AttributionReport

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SCHEMA = _REPO_ROOT / "sql" / "schema.sql"
_DEFAULT_VIEWS = _REPO_ROOT / "sql" / "attribution_views.sql"


def persist_report(
    report: AttributionReport,
    db_path: str | Path,
    run_id: str = "run-default",
    *,
    schema_path: Path = _DEFAULT_SCHEMA,
    views_path: Path = _DEFAULT_VIEWS,
) -> Path:
    """Write an AttributionReport into SQLite and create analytical views."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target))
    try:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        conn.executescript(views_path.read_text(encoding="utf-8"))

        created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        p = report.policy
        conn.execute("DELETE FROM query_attributions WHERE run_id = ?", (run_id,))
        conn.execute("DELETE FROM audit_runs WHERE run_id = ?", (run_id,))
        conn.execute(
            """
            INSERT INTO audit_runs (
                run_id, created_utc, seed, chunk_strategy, chunk_size_chars,
                overlap_chars, num_clusters, nprobe, top_k,
                num_documents, num_chunks, num_queries
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                created_utc,
                p.seed,
                p.chunking.strategy,
                p.chunking.chunk_size_chars,
                p.chunking.overlap_chars,
                p.index.num_clusters,
                p.index.nprobe,
                p.index.top_k,
                report.num_documents,
                report.num_chunks,
                report.num_queries,
            ),
        )
        conn.executemany(
            """
            INSERT INTO query_attributions (
                run_id, query_id, cohort, is_answerable, e2e_passed,
                flat_oracle_passed, gold_injection_passed,
                evidence_split_by_chunker, lexical_faithfulness,
                naive_ragas_passed, ann_candidates_scored,
                flat_candidates_scored, failure_stage
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    r.query_id,
                    r.cohort,
                    int(r.is_answerable),
                    int(r.e2e_passed),
                    int(r.flat_oracle_passed),
                    int(r.gold_injection_passed),
                    int(r.evidence_split_by_chunker),
                    r.lexical_faithfulness,
                    int(r.naive_ragas_passed),
                    r.ann_candidates_scored,
                    r.flat_candidates_scored,
                    r.failure_stage.value,
                )
                for r in report.records
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return target


def query_stage_breakdown(db_path: str | Path, run_id: str) -> list[dict[str, Any]]:
    """Read stage breakdown rows from the SQL view v_stage_breakdown."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT failure_stage, query_count, share_pct
            FROM v_stage_breakdown
            WHERE run_id = ?
            ORDER BY query_count DESC, failure_stage ASC
            """,
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()
