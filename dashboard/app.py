"""KhmerAnnotate — Visual XLM-R Quality & Training Tracker (Streamlit + Altair + Neon PostgreSQL)."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt
import pandas as pd
import streamlit as st

from dashboard.db import QualityTrackerDB
from dashboard.sync import (
    ingest_iaa_payload,
    ingest_qa_payload,
    ingest_split_payload,
    ingest_training_payload,
)

TEAM_MEMBERS = [
    "Sousdey (Model Lead)",
    "Chansothearith (Project Lead)",
    "Sivming (Rulebook Lead)",
    "Meas (Platform Lead)",
    "Darren (Data Source Lead)",
    "Vibolrathana (Tools Lead)",
]

# Expected benchmark profile shown when the database has 0 logged runs yet
EXPECTED_PREVIEW_RUNS = [
    {
        "id": 1,
        "run_name": "target-baseline (expected)",
        "snapshot_name": "v1-target-2000",
        "model_name": "xlm-roberta-base",
        "split_evaluated": "test",
        "epochs": 8,
        "learning_rate": 3e-5,
        "overall_precision": 0.74,
        "overall_recall": 0.72,
        "overall_f1": 0.73,
        "macro_f1": 0.727,
        "per_f1": 0.76,
        "loc_f1": 0.73,
        "org_f1": 0.70,
        "err_correct": 220,
        "err_boundary": 16,
        "err_type": 10,
        "err_boundary_type": 4,
        "err_missed": 20,
        "err_spurious": 14,
        "meets_target": True,
        "created_at": "Expected Target",
    }
]

EXPECTED_PREVIEW_SNAP = {
    "snapshot_name": "v1-target-2000 (expected)",
    "sources": "VOA Khmer",
    "licence": "Public Domain",
    "raw_articles": 200,
    "cleaned_sentences": 4867,
    "segmented_sentences": 4867,
    "annotated_sentences": 2000,
    "train_sentences": 1600,
    "dev_sentences": 200,
    "test_sentences": 200,
    "total_entities": 3000,
    "per_entities": 1050,
    "loc_entities": 1150,
    "org_entities": 800,
    "broken_khmer_clusters": 0,
    "has_doc_leakage": False,
    "seed": 42,
}

st.set_page_config(
    page_title="KhmerAnnotate — Visual XLM-R Quality Tracker",
    page_icon=":bar_chart:",
    layout="wide",
)


def _resolve_database_url() -> str:
    try:
        secret_url = st.secrets.get("DATABASE_URL", "")
        if secret_url:
            return str(secret_url)
    except Exception:
        pass
    return os.getenv("DATABASE_URL", "")


@st.cache_resource
def get_db(database_url: str) -> QualityTrackerDB:
    db = QualityTrackerDB(database_url or None)
    db.init_db()
    return db


def _to_csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    if not rows:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _chart_target_vs_actual(run: dict[str, Any]) -> alt.LayerChart:
    """Grouped bar chart of Actual F1 vs 0.70 Target with dashed threshold rule."""
    df = pd.DataFrame(
        [
            {"Entity": "Overall", "Series": "Actual F1", "Score": float(run["overall_f1"])},
            {"Entity": "Overall", "Series": "Target (0.70)", "Score": 0.70},
            {"Entity": "PER", "Series": "Actual F1", "Score": float(run["per_f1"])},
            {"Entity": "PER", "Series": "Target (0.70)", "Score": 0.70},
            {"Entity": "LOC", "Series": "Actual F1", "Score": float(run["loc_f1"])},
            {"Entity": "LOC", "Series": "Target (0.70)", "Score": 0.70},
            {"Entity": "ORG", "Series": "Actual F1", "Score": float(run["org_f1"])},
            {"Entity": "ORG", "Series": "Target (0.70)", "Score": 0.70},
        ]
    )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Entity:N", sort=["Overall", "PER", "LOC", "ORG"], title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Series:N",
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1.05]), title="Span F1"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=["Actual F1", "Target (0.70)"], range=["#2563eb", "#94a3b8"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Entity:N", "Series:N", alt.Tooltip("Score:Q", format=".4f")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"y": [0.70]}))
        .mark_rule(color="#ef4444", strokeDash=[6, 4], size=2)
        .encode(y="y:Q")
    )
    return (bars + rule).properties(height=280)


def _chart_prf_breakdown(run: dict[str, Any]) -> alt.Chart:
    """Horizontal bar comparison of Precision, Recall, Overall F1, and Macro F1."""
    df = pd.DataFrame(
        [
            {"Metric": "Precision", "Score": float(run["overall_precision"])},
            {"Metric": "Recall", "Score": float(run["overall_recall"])},
            {"Metric": "Overall F1", "Score": float(run["overall_f1"])},
            {"Metric": "Macro F1", "Score": float(run["macro_f1"])},
        ]
    )
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("Metric:N", sort=["Overall F1", "Macro F1", "Precision", "Recall"], title=None),
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 1.05]), title="Score"),
            color=alt.condition(
                alt.datum.Score >= 0.70,
                alt.value("#10b981"),
                alt.value("#f59e0b"),
            ),
            tooltip=["Metric:N", alt.Tooltip("Score:Q", format=".4f")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [0.70]}))
        .mark_rule(color="#ef4444", strokeDash=[6, 4], size=2)
        .encode(x="x:Q")
    )
    return (bars + rule).properties(height=200)


def _chart_error_breakdown(run: dict[str, Any]) -> alt.Chart:
    """Horizontal bar chart of Span Error Categories."""
    df = pd.DataFrame(
        [
            {"Category": "Correct Spans", "Count": int(run["err_correct"]), "Type": "Correct"},
            {"Category": "Boundary Error (លោក/ខេត្ត)", "Count": int(run["err_boundary"]), "Type": "Error"},
            {"Category": "Type Confusion (LOC/ORG)", "Count": int(run["err_type"]), "Type": "Error"},
            {"Category": "Boundary + Type", "Count": int(run["err_boundary_type"]), "Type": "Error"},
            {"Category": "Missed Entity (FN)", "Count": int(run["err_missed"]), "Type": "Error"},
            {"Category": "Spurious Entity (FP)", "Count": int(run["err_spurious"]), "Type": "Error"},
        ]
    )
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("Category:N", sort=None, title=None),
            x=alt.X("Count:Q", title="Entity Span Count"),
            color=alt.Color(
                "Type:N",
                scale=alt.Scale(domain=["Correct", "Error"], range=["#10b981", "#f97316"]),
                legend=None,
            ),
            tooltip=["Category:N", "Count:Q"],
        )
        .properties(height=220)
    )


def _chart_run_progression(runs: list[dict[str, Any]]) -> alt.LayerChart:
    """Multi-line trajectory of Overall, PER, LOC, ORG F1 across runs."""
    ordered = list(reversed(runs))
    rows = []
    for idx, r in enumerate(ordered, 1):
        label = f"#{idx} {r['run_name']}"
        rows.extend(
            [
                {"Run": label, "Order": idx, "Entity": "Overall F1", "F1": float(r["overall_f1"])},
                {"Run": label, "Order": idx, "Entity": "PER F1", "F1": float(r["per_f1"])},
                {"Run": label, "Order": idx, "Entity": "LOC F1", "F1": float(r["loc_f1"])},
                {"Run": label, "Order": idx, "Entity": "ORG F1", "F1": float(r["org_f1"])},
            ]
        )
    df = pd.DataFrame(rows)
    lines = (
        alt.Chart(df)
        .mark_line(point=alt.OverlayMarkDef(size=70))
        .encode(
            x=alt.X("Run:N", sort=alt.EncodingSortField(field="Order", order="ascending"), title="Experiment Run"),
            y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1.05]), title="Span F1"),
            color=alt.Color("Entity:N", legend=alt.Legend(orient="top", title=None)),
            tooltip=["Run:N", "Entity:N", alt.Tooltip("F1:Q", format=".4f")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"y": [0.70]}))
        .mark_rule(color="#ef4444", strokeDash=[6, 4], size=2)
        .encode(y="y:Q")
    )
    return (lines + rule).properties(height=260)


def _chart_gates_progress(scorecard: dict[str, Any], preview_mode: bool) -> alt.Chart:
    """Normalized 0-100% completion bar chart for every Capstone quality gate."""
    rows = []
    for item in scorecard["items"]:
        exp = float(item["expected_value"])
        act = item["actual_value"]
        if preview_mode and act is None:
            pct = 100.0
            status = "EXPECTED TARGET"
        elif act is None:
            pct = 0.0
            status = "PENDING"
        elif item["status"] == "PASS":
            pct = 100.0
            status = "PASS"
        else:
            pct = min(max((float(act) / exp) * 100.0, 5.0), 99.0) if exp > 0 else 0.0
            status = "BELOW TARGET"
        rows.append(
            {
                "Gate": item["label"],
                "Completion %": round(pct, 1),
                "Status": status,
                "Expected": f"{item['operator']} {exp:g}",
                "Actual": "Expected" if (preview_mode and act is None) else ("—" if act is None else f"{act:g}"),
            }
        )
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            y=alt.Y("Gate:N", sort=None, title=None),
            x=alt.X("Completion %:Q", scale=alt.Scale(domain=[0, 100]), title="Target Completion (%)"),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["PASS", "EXPECTED TARGET", "BELOW TARGET", "PENDING"],
                    range=["#10b981", "#3b82f6", "#ef4444", "#cbd5e1"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Gate:N", "Expected:N", "Actual:N", "Status:N"],
        )
        .properties(height=280)
    )


def _chart_data_splits_and_entities(snap: dict[str, Any]) -> tuple[alt.Chart, alt.Chart]:
    split_df = pd.DataFrame(
        [
            {"Split": "Train (80%)", "Sentences": int(snap["train_sentences"])},
            {"Split": "Dev (10%)", "Sentences": int(snap["dev_sentences"])},
            {"Split": "Test (10%)", "Sentences": int(snap["test_sentences"])},
        ]
    )
    ent_df = pd.DataFrame(
        [
            {"Entity": "PER (Person)", "Count": int(snap["per_entities"])},
            {"Entity": "LOC (Location)", "Count": int(snap["loc_entities"])},
            {"Entity": "ORG (Organisation)", "Count": int(snap["org_entities"])},
        ]
    )
    c_split = (
        alt.Chart(split_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#2563eb")
        .encode(
            x=alt.X("Split:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Sentences:Q", title="Sentences"),
            tooltip=["Split:N", "Sentences:Q"],
        )
        .properties(height=230)
    )
    c_ent = (
        alt.Chart(ent_df)
        .mark_arc(innerRadius=50)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                "Entity:N",
                scale=alt.Scale(
                    domain=["PER (Person)", "LOC (Location)", "ORG (Organisation)"],
                    range=["#3b82f6", "#10b981", "#f59e0b"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Entity:N", "Count:Q"],
        )
        .properties(height=230)
    )
    return c_split, c_ent


def main() -> None:
    db = get_db(_resolve_database_url())
    scorecard = db.compute_readiness_scorecard()
    real_runs = db.list_training_runs()
    real_snaps = db.list_snapshots()

    with st.sidebar:
        st.markdown("### KhmerAnnotate")
        st.success("DB: Neon PostgreSQL") if db.is_postgres else st.info("DB: Local SQLite")
        preview_default = len(real_runs) == 0
        preview_mode = st.toggle(
            "Preview Expected Target Visuals",
            value=preview_default,
            help="Shows expected >= 0.70 F1 benchmark visuals before real GPU runs are logged.",
        )
        st.metric("Gates Passed", f"{scorecard['passed']} / {scorecard['total_targets']}")
        st.progress(min(max(scorecard["readiness_pct"] / 100.0, 0.0), 1.0))
        if st.button("Refresh"):
            st.rerun()

    runs = real_runs if real_runs else (EXPECTED_PREVIEW_RUNS if preview_mode else [])
    active_run = runs[0] if runs else None
    active_snap = real_snaps[0] if real_snaps else (EXPECTED_PREVIEW_SNAP if preview_mode else None)

    mode_badge = "LIVE RECORDED RUNS" if real_runs else ("EXPECTED TARGET PREVIEW" if preview_mode else "NO RUNS LOGGED")
    st.markdown(f"## XLM-RoBERTa NER Quality Dashboard  `{mode_badge}`")

    # Top KPI Strip (4 XLM-R Final Model Targets)
    k1, k2, k3, k4 = st.columns(4)
    if active_run:
        k1.metric("Overall Test F1", f"{active_run['overall_f1']:.4f}", f"{active_run['overall_f1'] - 0.70:+.4f} vs 0.70")
        k2.metric("PER F1 (Person)", f"{active_run['per_f1']:.4f}", f"{active_run['per_f1'] - 0.70:+.4f} vs 0.70")
        k3.metric("LOC F1 (Location)", f"{active_run['loc_f1']:.4f}", f"{active_run['loc_f1'] - 0.70:+.4f} vs 0.70")
        k4.metric("ORG F1 (Organisation)", f"{active_run['org_f1']:.4f}", f"{active_run['org_f1'] - 0.70:+.4f} vs 0.70")
    else:
        k1.metric("Overall Test F1", "—", "Target >= 0.70")
        k2.metric("PER F1 (Person)", "—", "Target >= 0.70")
        k3.metric("LOC F1 (Location)", "—", "Target >= 0.70")
        k4.metric("ORG F1 (Organisation)", "—", "Target >= 0.70")

    tab_viz, tab_data, tab_log = st.tabs(["XLM-R Visuals", "Data & Gate Visuals", "Log / Sync"])

    # ------------------------------------------------------------------
    # Tab 1: XLM-R Visuals
    with tab_viz:
        if not active_run:
            st.info("Turn on **Preview Expected Target Visuals** in the sidebar or log a run in **Log / Sync**.")
        else:
            if len(runs) > 1:
                idx = st.selectbox(
                    "Select Experiment Run",
                    range(len(runs)),
                    format_func=lambda i: f"{runs[i]['run_name']} ({runs[i]['model_name']} | F1={runs[i]['overall_f1']:.4f})",
                )
                active_run = runs[idx]

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("#### 1. Per-Entity F1 vs `0.70` Target")
                st.altair_chart(_chart_target_vs_actual(active_run), use_container_width=True)
            with c_right:
                st.markdown("#### 2. Span Error Breakdown")
                st.altair_chart(_chart_error_breakdown(active_run), use_container_width=True)

            c_b1, c_b2 = st.columns(2)
            with c_b1:
                st.markdown("#### 3. Precision / Recall / F1 Balance")
                st.altair_chart(_chart_prf_breakdown(active_run), use_container_width=True)
            with c_b2:
                st.markdown("#### 4. F1 Progression Across Runs")
                st.altair_chart(_chart_run_progression(runs), use_container_width=True)

            with st.expander("View Experiment Table & Export CSV"):
                table_rows = [
                    {
                        "Run": r["run_name"],
                        "Model": r["model_name"],
                        "Split": r["split_evaluated"],
                        "Prec": round(r["overall_precision"], 4),
                        "Rec": round(r["overall_recall"], 4),
                        "Overall F1": round(r["overall_f1"], 4),
                        "PER F1": round(r["per_f1"], 4),
                        "LOC F1": round(r["loc_f1"], 4),
                        "ORG F1": round(r["org_f1"], 4),
                        "Pass (>=0.70)": r["meets_target"],
                    }
                    for r in runs
                ]
                st.dataframe(pd.DataFrame(table_rows), hide_index=True)
                st.download_button(
                    "Download CSV",
                    data=_to_csv_bytes(table_rows),
                    file_name="xlmr_runs.csv",
                    mime="text/csv",
                )

    # ------------------------------------------------------------------
    # Tab 2: Data & Gate Visuals
    with tab_data:
        st.markdown("#### 5. All 9 Quality Gates Completion")
        st.altair_chart(_chart_gates_progress(scorecard, preview_mode), use_container_width=True)

        if active_snap:
            d1, d2 = st.columns(2)
            c_split, c_ent = _chart_data_splits_and_entities(active_snap)
            with d1:
                st.markdown("#### 6. Leak-Free `80/10/10` Split (`seed=42`)")
                st.altair_chart(c_split, use_container_width=True)
            with d2:
                st.markdown("#### 7. Entity Balance (`PER` / `LOC` / `ORG`)")
                st.altair_chart(c_ent, use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 3: Log / Sync
    with tab_log:
        col_form, col_json = st.columns(2)

        with col_form:
            st.markdown("#### Log XLM-R Run")
            with st.form("quick_run_form"):
                f1, f2 = st.columns(2)
                run_name = f1.text_input("Run Name", value="xlmr-v1-seed42")
                model_name = f2.selectbox(
                    "Model", ["xlm-roberta-base", "microsoft/mdeberta-v3-base"]
                )

                f3, f4, f5, f6 = st.columns(4)
                overall_f1 = f3.number_input("Overall F1", 0.0, 1.0, 0.74, 0.01)
                per_f1 = f4.number_input("PER F1", 0.0, 1.0, 0.78, 0.01)
                loc_f1 = f5.number_input("LOC F1", 0.0, 1.0, 0.75, 0.01)
                org_f1 = f6.number_input("ORG F1", 0.0, 1.0, 0.70, 0.01)

                f7, f8, f9 = st.columns(3)
                prec = f7.number_input("Precision", 0.0, 1.0, 0.75, 0.01)
                rec = f8.number_input("Recall", 0.0, 1.0, 0.73, 0.01)
                by = f9.selectbox("By", TEAM_MEMBERS)

                if st.form_submit_button("Save Run", type="primary"):
                    db.record_training_run(
                        run_name=run_name,
                        model_name=model_name,
                        overall_precision=prec,
                        overall_recall=rec,
                        overall_f1=overall_f1,
                        macro_f1=round((per_f1 + loc_f1 + org_f1) / 3.0, 4),
                        per_f1=per_f1,
                        loc_f1=loc_f1,
                        org_f1=org_f1,
                        recorded_by=by,
                    )
                    st.success("Saved XLM-R run.")
                    st.rerun()

        with col_json:
            st.markdown("#### Upload Pipeline JSON")
            kind = st.selectbox(
                "JSON Type",
                [
                    "XLM-R Eval / Summary (metrics.json / run_summary.json)",
                    "IAA Report (iaa_metrics.json)",
                    "Label QA Report (qa_report.json)",
                    "Split Report (split_report.json)",
                ],
            )
            tag = st.text_input("Name / Batch", value="v1-curated")
            up_by = st.selectbox("Recorded By", TEAM_MEMBERS, key="up_by")
            uploaded = st.file_uploader("JSON File", type=["json"])

            if st.button("Import JSON"):
                if uploaded is None:
                    st.warning("Select a JSON file first.")
                else:
                    try:
                        payload = json.loads(uploaded.getvalue().decode("utf-8"))
                        if kind.startswith("XLM-R"):
                            if "metrics" in payload:
                                ingest_training_payload(
                                    db, run_name=tag, eval_payload=payload, recorded_by=up_by
                                )
                            else:
                                ingest_training_payload(
                                    db, run_name=tag, summary_payload=payload, recorded_by=up_by
                                )
                        elif kind.startswith("IAA"):
                            ingest_iaa_payload(db, payload, batch_name=tag, recorded_by=up_by)
                        elif kind.startswith("Label"):
                            ingest_qa_payload(db, payload, batch_name=tag, recorded_by=up_by)
                        else:
                            ingest_split_payload(db, payload, snapshot_name=tag, recorded_by=up_by)
                        st.success("Imported into database.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Import failed: {exc}")


if __name__ == "__main__":
    main()
