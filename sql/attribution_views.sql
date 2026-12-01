-- Analytical views for stage-level failure share, cohort exposure, and scan savings.

CREATE VIEW IF NOT EXISTS v_stage_breakdown AS
SELECT
    run_id,
    failure_stage,
    COUNT(*) AS query_count,
    ROUND(100.0 * COUNT(*) / (
        SELECT COUNT(*) FROM query_attributions q2 WHERE q2.run_id = q1.run_id
    ), 2) AS share_pct
FROM query_attributions q1
GROUP BY run_id, failure_stage;

CREATE VIEW IF NOT EXISTS v_cohort_false_passes AS
SELECT
    run_id,
    cohort,
    COUNT(*) AS total_queries,
    SUM(CASE WHEN e2e_passed = 1 THEN 1 ELSE 0 END) AS exact_passes,
    SUM(CASE WHEN naive_ragas_passed = 1 AND e2e_passed = 0 THEN 1 ELSE 0 END) AS false_passes,
    ROUND(
        100.0 * SUM(CASE WHEN naive_ragas_passed = 1 AND e2e_passed = 0 THEN 1 ELSE 0 END)
        / COUNT(*),
        2
    ) AS false_pass_pct
FROM query_attributions
GROUP BY run_id, cohort;

CREATE VIEW IF NOT EXISTS v_scan_efficiency AS
SELECT
    run_id,
    ROUND(AVG(ann_candidates_scored), 2) AS avg_ann_candidates,
    ROUND(AVG(flat_candidates_scored), 2) AS avg_flat_candidates,
    ROUND(
        1.0 * SUM(flat_candidates_scored) / NULLIF(SUM(ann_candidates_scored), 0),
        2
    ) AS scan_reduction_ratio
FROM query_attributions
GROUP BY run_id;
