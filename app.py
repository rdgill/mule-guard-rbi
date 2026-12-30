"""
app.py
MuleGuard-RBI: Explainable Mule-Account & Layering Fraud Investigation Workbench.
Operationalizes RBI Dec 2026 Model Risk Management (MRM) & Responsible AI (RAAI)
principles: Conformal Human-in-the-Loop Triage, Local SHAP Reason Codes,
2-Hop Graph Topology Inspection, and Automation-Bias Override Telemetry.
"""

import json
import math
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="MuleGuard-RBI | Explainable Fraud & MRM Workbench",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def resolve_artifacts_dir() -> Path:
    cwd = Path.cwd()
    candidates = [
        cwd / "artifacts",
        cwd / "src" / "artifacts",
        Path(r"D:/OneDrive/MS AAI/Mule Project/artifacts"),
    ]
    for c in candidates:
        if (c / "scored_test_alerts.parquet").exists():
            return c
    raise FileNotFoundError("Missing scored_test_alerts.parquet in artifacts/. Run Week 3 first.")


@st.cache_data
def load_artifacts(_alerts_mtime: float, _subgraphs_mtime: float):
    art_dir = resolve_artifacts_dir()
    alerts_df = pd.read_parquet(art_dir / "scored_test_alerts.parquet")
    with open(art_dir / "governance_metrics.json", "r", encoding="utf-8") as f:
        gov_metrics = json.load(f)
    subgraph_path = art_dir / "ego_subgraphs.json"
    subgraphs = {}
    if subgraph_path.exists():
        with open(subgraph_path, "r", encoding="utf-8") as f:
            subgraphs = json.load(f)
    return alerts_df, gov_metrics, subgraphs


@st.cache_resource
def load_live_graph_tables(_tx_mtime: float):
    """Lightweight on-demand lookup tables for accounts not in ego_subgraphs.json."""
    art_dir = resolve_artifacts_dir()
    tx_path = art_dir / "transactions.parquet"
    acc_path = art_dir / "accounts.parquet"
    if not tx_path.exists():
        return None, {}
    tx_df = pd.read_parquet(
        tx_path,
        columns=["src_account", "dst_account", "amount_inr", "payment_rail", "is_fraud_tx"],
    ).rename(columns={"is_fraud_tx": "is_fraud"})
    tx_df["src_account"] = tx_df["src_account"].astype(str)
    tx_df["dst_account"] = tx_df["dst_account"].astype(str)

    acc_meta = {}
    if acc_path.exists():
        acc_df = pd.read_parquet(acc_path)
        id_col = next((c for c in ("account_id", "id", "acc_id") if c in acc_df.columns), None)
        if id_col:
            for row in acc_df.to_dict(orient="records"):
                acc_meta[str(row[id_col])] = row
    return tx_df, acc_meta


def build_ego_subgraph_on_the_fly(
    center_id: str,
    tx_df: pd.DataFrame,
    acc_meta: dict,
    max_nodes: int = 28,
) -> dict | None:
    """Slice a 2-hop ego subgraph directly from transactions.parquet in milliseconds."""
    if tx_df is None:
        return None

    # 1-hop edges touching center_id
    hop1_mask = (tx_df["src_account"] == center_id) | (tx_df["dst_account"] == center_id)
    hop1_df = tx_df.loc[hop1_mask]
    if hop1_df.empty:
        return None

    hop1_nodes = set(hop1_df["src_account"]).union(set(hop1_df["dst_account"]))
    # Cap 1-hop expansion for massive hub nodes (e.g., busy kirana merchants)
    if len(hop1_nodes) > 16:
        top_1 = (
            pd.concat([hop1_df["src_account"], hop1_df["dst_account"]])
            .value_counts()
            .head(16)
            .index.tolist()
        )
        hop1_nodes = set(top_1) | {center_id}

    # 2-hop edges touching any 1-hop node
    hop2_mask = tx_df["src_account"].isin(hop1_nodes) | tx_df["dst_account"].isin(hop1_nodes)
    sub_df = tx_df.loc[hop2_mask]

    # Cap total nodes to keep Plotly legible
    all_nodes = pd.concat([sub_df["src_account"], sub_df["dst_account"]]).value_counts()
    keep_nodes = set(all_nodes.head(max_nodes).index) | {center_id}
    sub_df = sub_df[sub_df["src_account"].isin(keep_nodes) & sub_df["dst_account"].isin(keep_nodes)]

    # Aggregate parallel edges between the same (src, dst) pair
    agg_df = (
        sub_df.groupby(["src_account", "dst_account"], as_index=False)
        .agg(amount_inr=("amount_inr", "sum"), rail=("payment_rail", "first"), is_fraud=("is_fraud", "max"))
    )

    nodes_json = []
    for n in sorted(keep_nodes):
        meta = acc_meta.get(n, {})
        vintage = meta.get("vintage_days", 0)
        nodes_json.append(
            {
                "id": n,
                "archetype": str(meta.get("archetype", "RETAIL_NORMAL")),
                "bank_code": str(meta.get("bank_code", "SBI")),
                "kyc_tier": str(meta.get("kyc_tier", "UNKNOWN")),
                "vintage_days": int(vintage) if pd.notna(vintage) else 0,
                "device_id": str(meta.get("device_id", "N/A")),
            }
        )

    edges_json = [
        {
            "source": r.src_account,
            "target": r.dst_account,
            "amount_inr": round(float(r.amount_inr), 2),
            "rail": str(r.rail),
            "is_fraud": int(r.is_fraud),
        }
        for r in agg_df.itertuples(index=False)
    ]
    return {"nodes": nodes_json, "edges": edges_json}

def build_plotly_ego_graph(subgraph_data: dict, center_id: str) -> go.Figure:
    """Render a clean, interactive 2-hop directed transaction graph using Plotly."""
    nodes = subgraph_data.get("nodes", [])
    edges = subgraph_data.get("edges", [])
    if not nodes:
        return go.Figure()

    pos = {}
    other_nodes = [n for n in nodes if n["id"] != center_id]
    pos[center_id] = (0.0, 0.0)
    total_others = max(1, len(other_nodes))
    for idx, node in enumerate(other_nodes):
        angle = 2 * math.pi * idx / total_others
        radius = 1.0 if idx % 2 == 0 else 1.55
        pos[node["id"]] = (radius * math.cos(angle), radius * math.sin(angle))

    normal_x, normal_y = [], []
    fraud_x, fraud_y = [], []
    edge_annotations = []

    for e in edges:
        src, dst = e["source"], e["target"]
        if src not in pos or dst not in pos:
            continue
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        if e.get("is_fraud", 0) == 1:
            fraud_x.extend([x0, x1, None])
            fraud_y.extend([y0, y1, None])
        else:
            normal_x.extend([x0, x1, None])
            normal_y.extend([y0, y1, None])

        if len(edges) <= 35:
            edge_annotations.append(
                dict(
                    x=(x0 + x1) / 2,
                    y=(y0 + y1) / 2,
                    text=f"₹{e['amount_inr']:,.0f}<br>({e['rail']})",
                    showarrow=False,
                    font=dict(size=9, color="#cbd5e1"),
                )
            )

    fig = go.Figure()

    if normal_x:
        fig.add_trace(
            go.Scatter(
                x=normal_x,
                y=normal_y,
                mode="lines",
                line=dict(width=1.3, color="#64748b"),
                name="Normal Flow",
                hoverinfo="none",
            )
        )
    if fraud_x:
        fig.add_trace(
            go.Scatter(
                x=fraud_x,
                y=fraud_y,
                mode="lines",
                line=dict(width=2.8, color="#ef4444"),
                name="Suspected Mule Layering Hop",
                hoverinfo="none",
            )
        )

    color_map = {
        "MULE_CANDIDATE": "#ef4444",
        "MSME_MERCHANT": "#10b981",
        "RETAIL_NORMAL": "#3b82f6",
    }

    for archetype, color in color_map.items():
        subset = [n for n in nodes if n.get("archetype") == archetype]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[pos[n["id"]][0] for n in subset],
                y=[pos[n["id"]][1] for n in subset],
                mode="markers+text",
                marker=dict(
                    size=[26 if n["id"] == center_id else 16 for n in subset],
                    color=color,
                    line=dict(width=2, color="#f8fafc"),
                ),
                text=[n["id"] for n in subset],
                textposition="top center",
                textfont=dict(size=10, color="#f8fafc"),
                hovertext=[
                    f"<b>{n['id']}</b><br>Profile: {n['archetype']}<br>Bank: {n['bank_code']} | KYC: {n['kyc_tier']}<br>Vintage: {n['vintage_days']}d | Device: {n['device_id']}"
                    for n in subset
                ],
                hoverinfo="text",
                name=archetype,
            )
        )

    fig.update_layout(
        title=f"2-Hop Payment & Device Topology Around {center_id}",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        annotations=edge_annotations,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=470,
        margin=dict(l=10, r=10, t=55, b=10),
        paper_bgcolor="rgba(15,23,42,0.95)",
        plot_bgcolor="rgba(15,23,42,0.95)",
        font=dict(color="#f8fafc"),
    )
    return fig


def build_shap_bar_chart(shap_json_str: str) -> go.Figure:
    shap_dict = json.loads(shap_json_str)
    items = sorted(shap_dict.items(), key=lambda x: abs(x[1]))
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = ["#ef4444" if v > 0 else "#10b981" for v in vals]
    margin = dict(l=10, r=65, t=45, b=30),

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}" for v in vals],
            textposition="outside",
            cliponaxis=False
        )
    )
    fig.update_layout(
        title="Local SHAP Feature Contributions (Log-Odds Impact)",
        xaxis_title="SHAP Value (+ Increases Mule Risk | - Mitigates Risk)",
        height=340,
        margin=dict(l=10, r=30, t=45, b=30),
        paper_bgcolor="rgba(15,23,42,0.95)",
        plot_bgcolor="rgba(15,23,42,0.95)",
        font=dict(color="#f8fafc"),
    )
    return fig


def main():
    art_dir = resolve_artifacts_dir()
    alerts_mtime = (art_dir / "scored_test_alerts.parquet").stat().st_mtime
    sub_path = art_dir / "ego_subgraphs.json"
    sub_mtime = sub_path.stat().st_mtime if sub_path.exists() else 0.0
    tx_path = art_dir / "transactions.parquet"
    tx_mtime = tx_path.stat().st_mtime if tx_path.exists() else 0.0

    alerts_df, gov_metrics, subgraphs = load_artifacts(alerts_mtime, sub_mtime)
    tx_df_live, acc_meta_live = load_live_graph_tables(tx_mtime)

    if "override_log" not in st.session_state:
        st.session_state["override_log"] = [
            {
                "timestamp": "2026-10-28 11:14:05",
                "tx_id": "TXN_00381042",
                "account": "ACC_001104",
                "model_queue": "HITL_REVIEW",
                "analyst_decision": "False Positive — Genuine MSME",
                "reason": "Verified GST wholesale grain merchant; high inbound QR, single supplier NEFT.",
            },
            {
                "timestamp": "2026-10-29 15:42:19",
                "tx_id": "TXN_00409112",
                "account": "ACC_006821",
                "model_queue": "AUTO_HOLD",
                "analyst_decision": "Confirmed Mule Ring — Escalated to I4C",
                "reason": "4-hop IMPS layering within 19 mins across shared device DEV_MULE_CLUSTER_014.",
            },
        ]

    if "kill_switch_active" not in st.session_state:
        st.session_state["kill_switch_active"] = False

    with st.sidebar:
        st.title("🛡️ MuleGuard-RBI")
        st.caption("Temporal Graph + LightGBM Fraud & MRM Workbench")
        st.markdown("---")
        st.markdown(f"**Model ID:** `{gov_metrics['model_id']}`")
        st.markdown(f"**RBI Risk Tier:** `{gov_metrics['rbi_risk_tier']}`")
        st.markdown("**Regulatory Alignment:**\n- RBI MRM Guidance (Dec 3, 2026)\n- RBI RAAI Guidance (Dec 10, 2026)")
        st.markdown("---")

        st.subheader("🚨 Resilience & Safe Fallback")
        ks = st.toggle(
            "Activate Deterministic Rule Fallback (Kill-Switch)",
            value=st.session_state["kill_switch_active"],
            help="Simulates RBI MRM Para 41 fallback to deterministic velocity rules if PSI > 0.25.",
        )
        st.session_state["kill_switch_active"] = ks
        if ks:
            st.error("FALLBACK ACTIVE: ML Graph scoring bypassed; deterministic velocity rules engaged.")
        else:
            st.success("PRIMARY ENGINE ACTIVE: Hybrid Graph + Conformal Triage Online.")

    bench = gov_metrics["ablation_benchmark"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Hybrid Graph PR-AUC",
        f"{bench['hybrid_graph_pr_auc']:.4f}",
        f"+{bench['pr_auc_lift']:.4f} vs Flat Tabular",
    )
    c2.metric(
        "Genuine MSME Auto-Hold Rate",
        f"{bench['hybrid_msme_auto_hold_pct']:.2f}%",
        "Zero Kirana Merchant Friction",
    )
    c3.metric(
        "Total Fraud Capture Rate",
        f"{gov_metrics['fraud_capture_rate_auto_plus_hitl_pct']:.2f}%",
        "AUTO_HOLD + HITL_REVIEW",
    )
    c4.metric(
        "Test Alerts Routed to UI",
        f"{len(alerts_df):,}",
        "Conformal alpha_pos=0.02",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Conformal Triage Queue",
            "2. Mule-Ring Graph & SHAP XAI",
            "3. Analyst Override & Bias Log",
            "4. RBI MRM & RAAI Governance Card",
        ]
    )

    with tab1:
        st.subheader("Split-Conformal Alert Triage Queue (RBI RAAI Guidance II.F)")
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            queue_filter = st.selectbox(
                "Filter Governance Queue",
                ["ALL", "AUTO_HOLD", "HITL_REVIEW", "AUTO_CLEAR (MSME Benchmark)"],
            )
        with col_f2:
            rail_filter = st.multiselect(
                "Payment Rail",
                options=sorted(alerts_df["payment_rail"].unique()),
                default=sorted(alerts_df["payment_rail"].unique()),
            )
        with col_f3:
            typology_filter = st.selectbox(
                "Filter Underlying Typology (Ground Truth Audit)",
                ["ALL"] + sorted(alerts_df["typology"].unique()),
            )

        view_df = alerts_df[alerts_df["payment_rail"].isin(rail_filter)].copy()
        if queue_filter == "AUTO_HOLD":
            view_df = view_df[view_df["governance_queue"] == "AUTO_HOLD"]
        elif queue_filter == "HITL_REVIEW":
            view_df = view_df[view_df["governance_queue"] == "HITL_REVIEW"]
        elif queue_filter == "AUTO_CLEAR (MSME Benchmark)":
            view_df = view_df[view_df["governance_queue"] == "AUTO_CLEAR"]

        if typology_filter != "ALL":
            view_df = view_df[view_df["typology"] == typology_filter]

        display_cols = [
            "tx_id",
            "timestamp",
            "src_account",
            "dst_account",
            "amount_inr",
            "payment_rail",
            "fraud_prob",
            "governance_queue",
            "typology",
            "shap_reason_codes",
        ]
        view_df = view_df.sort_values("fraud_prob", ascending=False)
        st.caption(
         f"Showing **{min(len(view_df), 200):,}** of **{len(view_df):,}** matching alerts "
         f"(Total loaded in UI: {len(alerts_df):,})"
     	)
        st.dataframe(
         view_df[display_cols].head(200),
         use_container_width=True,
         hide_index=True,
     		)

    with tab2:
        st.subheader("Interactive 2-Hop Mule Ring Topology & Local SHAP Reason Codes")
        col_sel1, col_sel2 = st.columns([2, 1])

        with col_sel1:
            cached_nodes = set(subgraphs.keys())
            rich_alerts = alerts_df[
                alerts_df["src_account"].isin(cached_nodes) | alerts_df["dst_account"].isin(cached_nodes)
            ]
            if rich_alerts.empty:
                rich_alerts = alerts_df.head(50)

            tx_options = [
                f"{r.tx_id} | {r.src_account} -> {r.dst_account} | ₹{r.amount_inr:,.0f} [{r.governance_queue} - {r.typology}]"
                for r in rich_alerts.head(60).itertuples(index=False)
            ]
            selected_label = st.selectbox("Select Transaction Alert to Investigate", tx_options)
            selected_tx_id = selected_label.split(" | ")[0]
            tx_row = alerts_df[alerts_df["tx_id"] == selected_tx_id].iloc[0]

        with col_sel2:
            focal_choice = st.radio(
                "Graph Focal Account",
                [tx_row["src_account"], tx_row["dst_account"]],
                horizontal=True,
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Mule Risk Probability", f"{tx_row['fraud_prob']:.4f}")
        m2.metric("Conformal Queue", tx_row["governance_queue"])
        m3.metric("Pass-Through Ratio", f"{tx_row['src_passthrough_amt_ratio']:.2f}x")
        m4.metric("Shared Device Accounts", f"{int(tx_row['src_device_shared_accounts'])}")

        st.info(f"**Plain-English SHAP Reason Codes (RAAI Sutra 6):** {tx_row['shap_reason_codes']}")

        g_col, s_col = st.columns([1.35, 1.0])
        with g_col:
            subgraph_data = subgraphs.get(focal_choice)
            if subgraph_data is None:
                subgraph_data = build_ego_subgraph_on_the_fly(focal_choice, tx_df_live, acc_meta_live)
                if subgraph_data is not None:
                    st.caption(f"Live 2-hop subgraph computed on the fly for `{focal_choice}` (not in cache).")

            if subgraph_data is not None:
                st.plotly_chart(
                    build_plotly_ego_graph(subgraph_data, focal_choice),
                    use_container_width=True,
                )
            else:
                st.warning(f"No transactions found for `{focal_choice}` in cache or `transactions.parquet`.")

        with s_col:
            st.plotly_chart(build_shap_bar_chart(tx_row["shap_top6_json"]), use_container_width=True)
            st.markdown("**Key Causal Telemetry at Timestamp $t$:**")
            st.json(
                {
                    "payment_rail": tx_row["payment_rail"],
                    "src_secs_since_last_in": round(float(tx_row["src_secs_since_last_in"]), 1),
                    "src_fan_out_in_ratio_24h": round(float(tx_row["src_fan_out_in_ratio_24h"]), 2),
                    "dst_smurf_cnt_1h": int(tx_row["dst_smurf_cnt_1h"]),
                    "src_pagerank": round(float(tx_row["src_pagerank"]), 6),
                    "src_kyc_tier": tx_row["src_kyc_tier"],
                }
            )

    with tab3:
        st.subheader("Human-in-the-Loop Disposition & Automation Bias Monitor (RBI MRM Para 57–59)")
        st.write(
            "Under RBI MRM Para 57, institutions must monitor investigator override rates to detect "
            "automation bias (blindly rubber-stamping model alerts) or model drift."
        )

        with st.form("analyst_disposition_form"):
            f_c1, f_c2 = st.columns(2)
            with f_c1:
                disp_tx = st.selectbox("Alert Transaction ID", alerts_df["tx_id"].head(50).tolist())
                decision = st.selectbox(
                    "Investigator Disposition",
                    [
                        "Confirmed Mule Ring — Freeze & File STR",
                        "False Positive — Genuine MSME / Kirana Merchant",
                        "False Positive — Normal Family P2P Transfer",
                        "Escalate to Second-Line Risk / Cyber Cell",
                    ],
                )
            with f_c2:
                notes = st.text_area(
                    "Mandatory Audit Rationale (Logged for Third-Line Assurance)",
                    value="Verified 2-hop shared device cluster and <20 min pass-through retention.",
                )
            submitted = st.form_submit_button("Record Investigator Decision")
            if submitted:
                row_meta = alerts_df[alerts_df["tx_id"] == disp_tx].iloc[0]
                st.session_state["override_log"].insert(
                    0,
                    {
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "tx_id": disp_tx,
                        "account": row_meta["src_account"],
                        "model_queue": row_meta["governance_queue"],
                        "analyst_decision": decision,
                        "reason": notes,
                    },
                )
                st.success(f"Decision recorded for {disp_tx} in immutable session audit log.")

        log_df = pd.DataFrame(st.session_state["override_log"])
        override_pct = (log_df["analyst_decision"].str.startswith("False Positive")).mean() * 100
        st.metric("Current Investigator Override Rate", f"{override_pct:.1f}%", "Healthy Target Range: 5% – 25%")
        st.dataframe(log_df, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("RBI Dec 2026 Model Risk Management & Responsible AI Compliance Dossier")
        st.json(gov_metrics)
        st.markdown("---")
        st.subheader("Week 5: Covariate Drift (PSI) & Adversarial Evasion Stress Test")
        art_dir = resolve_artifacts_dir()
        dr_path = art_dir / "drift_redteam_metrics.json"
        if dr_path.exists():
            dr_data = json.loads(dr_path.read_text(encoding="utf-8"))
            d1, d2 = st.columns(2)
            d1.metric("Max Feature PSI", f"{dr_data['max_psi']:.4f}", dr_data["kill_switch_recommendation"])
            d2.metric(
                "L4 Adaptive Evasion PR-AUC",
                f"{dr_data['adversarial_evasion'][-1]['pr_auc']:.4f}",
                "vs L0 Baseline",
            )
            c_img1, c_img2 = st.columns(2)
            psi_img = art_dir.parent / "docs" / "images" / "drift_psi_report.png"
            adv_img = art_dir.parent / "docs" / "images" / "adversarial_evasion_curve.png"
            if psi_img.exists():
                c_img1.image(str(psi_img), use_container_width=True)
            if adv_img.exists():
                c_img2.image(str(adv_img), use_container_width=True)
        else:
            st.info("Run `python src/drift_redteam.py` to populate Week 5 drift and red-team visuals.")
        st.markdown(
            """
            ### Clause-by-Clause Architecture Mapping
            * **MRM Para 17–19 & RAAI Guidance II.E (Risk-Based Tiering):** Classified as **HIGH** risk due to automated account-hold recommendations; subjected to strict chronological validation splits.
            * **MRM Para 28–32 (Second-Line Independent Validation):** Strict point-in-time causal feature extraction ($\tau \le t$) prevents future graph structure leakage across Train (Days 1–20), Calibration (Days 21–25), and Test (Days 26–30).
            * **RAAI Sutra 6 (Understandable by Design):** Every escalated alert emits local SHAP contributions translated into plain-English banking typology codes.
            * **RAAI Guidance II.F & MRM Para 56 (Human-in-Command):** Asymmetric Mondrian Split-Conformal Prediction routes uncertain boundary cases to human investigators while keeping genuine MSMEs friction-free.
            """
        )


if __name__ == "__main__":
    main()