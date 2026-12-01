"""Optional local Streamlit diagnostic dashboard for inspecting attribution runs.

Run with: streamlit run app/streamlit_app.py
Reads the committed JSON outputs under docs/experiments/ so no network calls
or API keys are required.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "docs" / "experiments"


def load_experiment_bundle(exp_dir: Path = EXP_DIR) -> dict[str, dict]:
    """Load all committed experiment JSON payloads."""
    bundle: dict[str, dict] = {}
    for path in sorted(exp_dir.glob("*.json")):
        bundle[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return bundle


def main() -> None:
    """Render the interactive Streamlit dashboard if streamlit is installed."""
    import streamlit as st  # type: ignore[import-not-found]

    st.set_page_config(page_title="rag-chunk-attr Explorer", layout="wide")
    st.title("rag-chunk-attr: Counterfactual RAG Failure Attribution")

    bundle = load_experiment_bundle()
    exp1 = bundle.get("exp1_stage_attribution", {})
    if not exp1:
        st.warning("Run `make experiments` first to generate docs/experiments/*.json.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("End-to-End Exact Pass", f"{exp1['e2e_pass_rate_pct']}%")
    c2.metric("Naive RAGAS Pass", f"{exp1['naive_ragas_pass_rate_pct']}%")
    c3.metric("False Passes", f"{exp1['false_pass_count']} / {exp1['num_queries']}")
    c4.metric("Scan Reduction Ratio", f"{exp1['scan_reduction_ratio']}x")

    st.subheader("Stage-Level Failure Breakdown")
    st.bar_chart(exp1["stage_counts"])

    exp2 = bundle.get("exp2_ann_frontier", {})
    if exp2:
        st.subheader("IVF nprobe vs. Candidate Scan Reduction")
        st.dataframe(exp2["sweep"], use_container_width=True)


if __name__ == "__main__":
    main()
