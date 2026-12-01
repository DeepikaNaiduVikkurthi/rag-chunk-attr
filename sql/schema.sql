-- Schema for persisting counterfactual RAG attribution runs and stage verdicts.

CREATE TABLE IF NOT EXISTS audit_runs (
    run_id TEXT PRIMARY KEY,
    created_utc TEXT NOT NULL,
    seed INTEGER NOT NULL,
    chunk_strategy TEXT NOT NULL,
    chunk_size_chars INTEGER NOT NULL,
    overlap_chars INTEGER NOT NULL,
    num_clusters INTEGER NOT NULL,
    nprobe INTEGER NOT NULL,
    top_k INTEGER NOT NULL,
    num_documents INTEGER NOT NULL,
    num_chunks INTEGER NOT NULL,
    num_queries INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS query_attributions (
    run_id TEXT NOT NULL,
    query_id TEXT NOT NULL,
    cohort TEXT NOT NULL,
    is_answerable INTEGER NOT NULL,
    e2e_passed INTEGER NOT NULL,
    flat_oracle_passed INTEGER NOT NULL,
    gold_injection_passed INTEGER NOT NULL,
    evidence_split_by_chunker INTEGER NOT NULL,
    lexical_faithfulness REAL NOT NULL,
    naive_ragas_passed INTEGER NOT NULL,
    ann_candidates_scored INTEGER NOT NULL,
    flat_candidates_scored INTEGER NOT NULL,
    failure_stage TEXT NOT NULL,
    PRIMARY KEY (run_id, query_id),
    FOREIGN KEY (run_id) REFERENCES audit_runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_query_attr_stage
    ON query_attributions (run_id, failure_stage);

CREATE INDEX IF NOT EXISTS idx_query_attr_cohort
    ON query_attributions (run_id, cohort);
