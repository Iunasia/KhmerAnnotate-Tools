"""KhmerAnnotate — XLM-R Final Quality & Training Dashboard (Streamlit + Neon PostgreSQL)."""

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

XLMR_QUALITY_SPEC = [
    ("overall_f1", "Overall Span F1 (Micro)", ">= 0.70", "Primary XLM-R benchmark (held-out test)"),
    ("per_f1", "PER F1 (Person)", ">= 0.70", "Titles/honorifics excluded (លោក = O)"),
    ("loc_f1", "LOC F1 (Location)", ">= 0.70", "ខេត្ត/ខណ្ឌ included; ប្រទេស/តំបន់ excluded"),
    ("org_f1", "ORG F1 (Organisation)", ">= 0.70", "Outermost institutional span"),
]

DATA_GATE_SPEC = [
    ("curated_sentences", "Curated Sentences", ">= 2,000"),
    ("iaa_span_f1", "IAA Agreement (Span F1)", ">= 0.80"),
    ("qa_open_errors", "Label Checker Errors", "= 0"),
    ("doc_leakage_count", "Train/Test Article Leakage", "= 0"),
    ("broken_khmer_clusters", "Broken Khmer Clusters", "= 0"),
]

st.set_page_config(
    page_title="KhmerAnnotate — XLM-R Quality Tracker",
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


def _fmt_f1(val: float | None, target: float = 0.70) -> tuple[str, str]:
    if val is None:
        return "—", f"Target >= {target:.2f}"
    delta = val - target
    return f"{val:.4f}", f"{delta:+.4f} vs {target:.2f}"


def main() -> None:
    db = get_db(_resolve_database_url())
    scorecard = db.compute_readiness_scorecard()
    items_by_key = {item["target_key"]: item for item in scorecard["items"]}
    latest_run = scorecard["latest_run"]
    latest_iaa = scorecard["latest_iaa"]
    latest_qa = scorecard["latest_qa"]
    latest_snap = scorecard["latest_snapshot"]

    # Sidebar — compact status only
    with st.sidebar:
        st.markdown("### KhmerAnnotate")
        st.caption("XLM-RoBERTa NER Quality Tracker")
        st.success("DB: Neon PostgreSQL") if db.is_postgres else st.info("DB: Local SQLite")
        st.metric("Gates Passed", f"{scorecard['passed']} / {scorecard['total_targets']}")
        st.progress(min(max(scorecard["readiness_pct"] / 100.0, 0.0), 1.0))
        st.markdown(
            "**Model Spec**\n"
            "- Base: `xlm-roberta-base`\n"
            "- Schema: `CoNLL-2002` (7 BIO)\n"
            "- Split: `80/10/10` by article (`seed=42`)\n"
            "- Target F1: `>= 0.70`"
        )
        if st.button("Refresh"):
            st.rerun()

    st.markdown("## XLM-RoBERTa Final Quality Targets")

    # 1. Hero Strip: XLM-R Final Model Quality (Overall, PER, LOC, ORG)
    m1, m2, m3, m4 = st.columns(4)
    val, delta = _fmt_f1(latest_run["overall_f1"] if latest_run else None)
    m1.metric("Overall Test F1", val, delta)

    val, delta = _fmt_f1(latest_run["per_f1"] if latest_run else None)
    m2.metric("PER F1 (Person)", val, delta)

    val, delta = _fmt_f1(latest_run["loc_f1"] if latest_run else None)
    m3.metric("LOC F1 (Location)", val, delta)

    val, delta = _fmt_f1(latest_run["org_f1"] if latest_run else None)
    m4.metric("ORG F1 (Organisation)", val, delta)

    # 2. Compact Pre-Training Gates Strip
    g1, g2, g3, g4 = st.columns(4)
    sents_act = items_by_key.get("curated_sentences", {}).get("actual_value")
    g1.metric("Curated Sentences", "—" if sents_act is None else f"{int(sents_act):,}", "Target >= 2,000")

    iaa_act = latest_iaa["span_f1"] if (latest_iaa and latest_iaa["span_f1"] is not None) else None
    g2.metric("IAA Agreement F1", "—" if iaa_act is None else f"{iaa_act:.4f}", "Target >= 0.80")

    qa_err = latest_qa["error_count"] if latest_qa else None
    g3.metric("Label QA Errors", "—" if qa_err is None else str(qa_err), "Target = 0")

    leak_status = "—" if not latest_snap else ("LEAK" if latest_snap["has_doc_leakage"] else "0 (Pass)")
    g4.metric("Article Leakage", leak_status, "Target = 0")

    tab_xlmr, tab_gates, tab_log = st.tabs(["XLM-R Quality", "Data & QA Gates", "Log / Sync"])

    # ------------------------------------------------------------------
    # Tab 1: XLM-R Final Quality (clean charts + compact spec table)
    with tab_xlmr:
        col_spec, col_chart = st.columns([1.2, 1])

        with col_spec:
            st.markdown("#### Final Model Quality Definition")
            spec_rows = []
            for key, label, target_str, rule in XLMR_QUALITY_SPEC:
                item = items_by_key.get(key, {})
                act = item.get("actual_value")
                spec_rows.append(
                    {
                        "Metric": label,
                        "Target": target_str,
                        "Actual": "—" if act is None else f"{act:.4f}",
                        "Status": item.get("status", "PENDING"),
                        "Criteria": rule,
                    }
                )
            st.dataframe(pd.DataFrame(spec_rows), hide_index=True)

        with col_chart:
            st.markdown("#### Target (`0.70`) vs Latest XLM-R F1")
            chart_df = pd.DataFrame(
                {
                    "Target (0.70)": [0.70, 0.70, 0.70, 0.70],
                    "Actual F1": [
                        float(latest_run["overall_f1"]) if latest_run else 0.0,
                        float(latest_run["per_f1"]) if latest_run else 0.0,
                        float(latest_run["loc_f1"]) if latest_run else 0.0,
                        float(latest_run["org_f1"]) if latest_run else 0.0,
                    ],
                },
                index=["Overall", "PER", "LOC", "ORG"],
            )
            st.bar_chart(chart_df)

        runs = db.list_training_runs()
        if runs:
            st.markdown("#### Experiment Runs")
            run_table = [
                {
                    "Run": r["run_name"],
                    "Model": r["model_name"],
                    "Split": r["split_evaluated"],
                    "Epochs": r["epochs"],
                    "LR": r["learning_rate"],
                    "Prec": round(r["overall_precision"], 4),
                    "Rec": round(r["overall_recall"], 4),
                    "Overall F1": round(r["overall_f1"], 4),
                    "PER F1": round(r["per_f1"], 4),
                    "LOC F1": round(r["loc_f1"], 4),
                    "ORG F1": round(r["org_f1"], 4),
                    "Pass (>=0.70)": r["meets_target"],
                    "Date": r["created_at"][:10],
                }
                for r in runs
            ]
            st.dataframe(pd.DataFrame(run_table), hide_index=True)

            c_dl, c_err = st.columns([1, 2])
            with c_dl:
                st.download_button(
                    "Export Runs CSV",
                    data=_to_csv_bytes(run_table),
                    file_name="xlmr_training_runs.csv",
                    mime="text/csv",
                )
            with c_err:
                latest = runs[0]
                if any(
                    latest[k] > 0
                    for k in ("err_correct", "err_boundary", "err_type", "err_missed", "err_spurious")
                ):
                    err_df = pd.DataFrame(
                        {
                            "Spans": [
                                latest["err_correct"],
                                latest["err_boundary"],
                                latest["err_type"],
                                latest["err_missed"],
                                latest["err_spurious"],
                            ]
                        },
                        index=["Correct", "Boundary Err", "Type Err", "Missed (FN)", "Spurious (FP)"],
                    )
                    st.bar_chart(err_df)

    # ------------------------------------------------------------------
    # Tab 2: Pre-Training Data & QA Gates
    with tab_gates:
        col_g, col_d = st.columns(2)
        with col_g:
            st.markdown("#### Required Pre-Training Gates")
            gate_rows = []
            for key, label, target_str in DATA_GATE_SPEC:
                item = items_by_key.get(key, {})
                act = item.get("actual_value")
                gate_rows.append(
                    {
                        "Gate": label,
                        "Expected": target_str,
                        "Actual": "—" if act is None else f"{act:g}",
                        "Status": item.get("status", "PENDING"),
                    }
                )
            st.dataframe(pd.DataFrame(gate_rows), hide_index=True)

        with col_d:
            st.markdown("#### Latest Dataset Split (`80/10/10`)")
            if latest_snap:
                split_df = pd.DataFrame(
                    {
                        "Sentences": [
                            latest_snap["train_sentences"],
                            latest_snap["dev_sentences"],
                            latest_snap["test_sentences"],
                        ]
                    },
                    index=["Train (80%)", "Dev (10%)", "Test (10%)"],
                )
                st.bar_chart(split_df)
            else:
                st.caption("No split recorded yet.")

        iaa_list = db.list_qa_checks("iaa", limit=10)
        qa_list = db.list_qa_checks("label_audit", limit=10)
        if iaa_list or qa_list:
            c_iaa, c_qa = st.columns(2)
            if iaa_list:
                with c_iaa:
                    st.markdown("#### IAA Checks")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Batch": r["batch_name"],
                                    "Sents": r["sentences_checked"],
                                    "Span F1": r["span_f1"],
                                    "Kappa": r["token_kappa"],
                                    "Pass": r["passed"],
                                }
                                for r in iaa_list
                            ]
                        ),
                        hide_index=True,
                    )
            if qa_list:
                with c_qa:
                    st.markdown("#### Label QA Checks")
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Batch": r["batch_name"],
                                    "Sents": r["sentences_checked"],
                                    "Errors": r["error_count"],
                                    "Warnings": r["warning_count"],
                                    "Pass": r["passed"],
                                }
                                for r in qa_list
                            ]
                        ),
                        hide_index=True,
                    )

    # ------------------------------------------------------------------
    # Tab 3: Log / Sync Results (Quick Form + JSON Drop)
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
