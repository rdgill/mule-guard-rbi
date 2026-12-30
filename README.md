# 🛡️ MuleGuard-RBI
**Temporal Graph + LightGBM Mule-Account & Layering Fraud Detection Engine with Explainable Investigation Workbench**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Model-LightGBM%20%2B%20NetworkX-green.svg)]()
[![XAI](https://img.shields.io/badge/XAI-SHAP%20%2B%20Split--Conformal-orange.svg)]()
[![Governance](https://img.shields.io/badge/Alignment-RBI%20MRM%20%26%20RAAI%20(Dec%202026)-red.svg)]()
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%20Community%20Cloud-FF4B4B.svg)](https://share.streamlit.io/)

> **Independent Personal Research Project** built on 100% synthetic Indian UPI/IMPS payment data to bridge domain-driven BFSI fraud risk leadership with applied AI engineering and regulatory governance (USD MS-AAI Capstone).

---

## Executive Summary

Most banking fraud models fail in production for two reasons: they evaluate transactions as isolated tabular rows (missing multi-hop mule layering networks), and they treat governance as an afterthought (creating false-positive freezes on genuine customers and alert fatigue for investigators).

**`MuleGuard-RBI`** addresses both by pairing **causal sliding-window graph features** (`NetworkX`) with **gradient boosting (`LightGBM`)**, **local `SHAP` reason codes**, and **Asymmetric Mondrian Split-Conformal Prediction**. Every escalated alert is mathematically bounded to prevent investigator alert fatigue while protecting high-velocity genuine MSME/kirana merchants from false-positive account freezes—aligned with the **Reserve Bank of India’s December 2026 Model Risk Management (MRM) and Responsible AI (RAAI) frameworks**.

---

## Architecture Overview

```text
Synthetic UPI/IMPS Simulator (src/data_generator.py)
   │  30-day multi-hop mule rings + high-velocity MSME/kirana hard negatives
   ▼
Causal Temporal Graph Engine (src/graph_engine.py)
   │  Strict point-in-time sliding windows (τ <= t) | 2-hop ego subgraphs (src/build_ego_subgraphs.py)
   ▼
Hybrid Model & Conformal Governance (src/model_governance.py)
   │  Tabular Baseline vs. Hybrid Graph + LGBM | Asymmetric Split-Conformal Triage | Local SHAP
   ▼
Explainable Investigator Workbench (app.py — Streamlit + Plotly)
   │  4 Executive Tabs: Triage Queue | Live/Cached 2-Hop Graph & SHAP | Override Log | MRM Card & Kill-Switch
   ▼
Drift & Red-Team Validation Suite (src/drift_redteam.py)
      PSI/KS Covariate Drift | Adversarial Smurfing & Device-Rotation Stress Test | MRM Audit Dossier
```

---

## Key Validation Results

### 1. Ablation & Asymmetric Conformal Calibration (Hold-Out Test: Days 26–30, $N = 69,895$)

| Metric | Tabular-Only Baseline | Hybrid Graph + LGBM | Governance Impact |
| :--- | :---: | :---: | :--- |
| **PR-AUC** | `0.7741` | **`1.0000`**\* | `+0.2259` lift from causal graph topology |
| **ROC-AUC** | `0.9995` | **`1.0000`**\* | Clean ranking separation across payment rails |
| **Genuine MSME Auto-Hold** | `0.00%` | **`0.00%`** | Zero kirana merchant freeze friction |
| **Total Fraud Capture Rate** | — | **`100.00%`** | Across `AUTO_HOLD` + `HITL_REVIEW` |

#### Conformal Triage Calibration Fix (Before vs. After)

| Conformal Queue | Before (Symmetric $\alpha = 0.05$) | After (Asymmetric $\alpha_{\text{pos}}=0.02, \alpha_{\text{neg}}=0.002$) | Status |
| :--- | :---: | :---: | :--- |
| **`AUTO_CLEAR`** | `0` (`0.00%`) | **`69,635` (`99.63%`)** | Normal & MSME flow cleared |
| **`HITL_REVIEW`** | `69,844` (`99.93%`) | **`164` (`0.23%`)** | Bounded analyst queue (prevents alert fatigue) |
| **`AUTO_HOLD`** | `51` (`0.07%`) | **`96` (`0.14%`)** | High-certainty mule rings isolated |

*\*Methodological Note (Synthetic Separability Caveat):* Because real Indian banking transaction graphs are protected under the DPDP Act and core-banking silos, this prototype uses a synthetic UPI/IMPS typology simulator modeled on IBM AML structural motifs. A `1.0000` hold-out PR-AUC reflects **clean synthetic separability**, not expected production performance. Adversarial evasion and drift stress-testing are detailed below.

---

### 2. Week 5: Covariate Drift Monitoring (PSI & KS Test)

Comparing the Training baseline (Days 1–20) against the Test window (Days 26–30) flagged cumulative temporal drift on graph ratios while transaction-level signals remained stable:

| Feature | PSI | KS Stat | p-value | Status |
| :--- | ---: | ---: | ---: | :--- |
| `src_passthrough_amt_ratio` | `0.7931` | `0.2801` | `0.000000` | **CRITICAL_DRIFT (Trigger Kill-Switch)** |
| `src_pagerank` | `0.1771` | `0.1420` | `0.000000` | MODERATE_DRIFT (Monitor) |
| `src_fan_out_in_ratio_24h` | `0.0017` | `0.0172` | `0.000000` | STABLE |
| `amount_inr` | `0.0003` | `0.0051` | `0.111608` | STABLE |
| `src_secs_since_last_in` | `0.0003` | `0.0058` | `0.048554` | STABLE |
| `dst_smurf_cnt_1h` | `0.0000` | `0.0002` | `1.000000` | STABLE |
| `src_device_shared_accounts` | `0.0000` | `0.0006` | `1.000000` | STABLE |

![Covariate Drift PSI Report](docs/images/drift_psi_report.png)

---

### 3. Week 5: Adversarial Evasion Stress Test

Simulated escalating mule evasion tactics (slower pass-through dwell times, split smurfing, and rotated device IDs) to observe realistic degradation curves beyond synthetic separability:

| Scenario | Severity | PR-AUC | Recall @ $p \ge 0.50$ | Recall @ $p \ge 0.10$ |
| :--- | :---: | :---: | :---: | :---: |
| **L0: Baseline (Unperturbed)** | `0.00` | `0.9318` | `60.42%` | `100.00%` |
| **L1: Mild Timing Jitter** | `0.25` | `0.9315` | `60.42%` | `100.00%` |
| **L2: Smurfing Split + Delay** | `0.50` | `0.9294` | `60.42%` | `98.96%` |
| **L3: Device Rotation + Mimicry** | `0.75` | `0.7661` | `29.17%` | `65.62%` |
| **L4: Full Adaptive Evasion** | `1.00` | **`0.7264`** | **`29.17%`** | **`58.33%`** |

![Adversarial Evasion Curve](docs/images/adversarial_evasion_curve.png)

---

## Completed Build Roadmap

| Phase | Milestone | Key Deliverable / Artifact | Status |
| :--- | :--- | :--- | :---: |
| **Week 1** | Data & Governance Charter | `src/data_generator.py`, `docs/MODEL_INVENTORY_CARD.md` | ✅ Completed |
| **Week 2** | Causal Temporal Graph Engine | `src/graph_engine.py`, `artifacts/features_temporal.parquet` | ✅ Completed |
| **Week 3** | Hybrid Model & Asymmetric Conformal Triage | `src/model_governance.py`, `artifacts/scored_test_alerts.parquet` | ✅ Completed |
| **Week 4** | Explainable Investigator Workbench | `app.py` (4 tabs, live + cached 2-hop ego graphs, Kill-Switch), `src/build_ego_subgraphs.py` | ✅ Completed |
| **Week 5** | Drift, Red-Teaming & MRM Dossier | `src/drift_redteam.py`, `docs/MRM_AUDIT_DOSSIER.md`, `docs/images/*.png` | ✅ Completed |

---

## Repository Structure

```text
mule-guard-rbi/
├── app.py                              # Streamlit Explainable Investigator Workbench (4 tabs)
├── requirements.txt                    # Python dependencies for local & Streamlit Cloud
├── docs/
│   ├── MODEL_INVENTORY_CARD.md         # RBI MRM Dec 2026 Model Inventory Card
│   ├── MRM_AUDIT_DOSSIER.md            # Automated Week 5 Second-Line MRM Audit Dossier
│   └── images/
│       ├── drift_psi_report.png        # PSI covariate drift monitor plot
│       └── adversarial_evasion_curve.png
├── src/
│   ├── data_generator.py               # Synthetic Indian UPI/IMPS typology simulator
│   ├── graph_engine.py                 # Causal sliding-window graph feature extractor
│   ├── model_governance.py             # Hybrid LightGBM, conformal triage & local SHAP
│   ├── build_ego_subgraphs.py          # Rebuilds 413 2-hop ego subgraphs for UI caching
│   └── drift_redteam.py                # PSI/KS drift, adversarial stress test & dossier export
├── artifacts/                          # Single consolidated folder for parquet/json/pkl artifacts
│   ├── accounts.parquet
│   ├── transactions.parquet
│   ├── features_temporal.parquet
│   ├── hybrid_lgbm.pkl
│   ├── scored_test_alerts.parquet
│   ├── governance_metrics.json
│   ├── drift_redteam_metrics.json
│   └── ego_subgraphs.json
└── README.md
```

---

## Quickstart (Local Verification)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate 2-hop ego subgraphs for all AUTO_HOLD / HITL_REVIEW accounts
python src/build_ego_subgraphs.py

# 3. Run Week 5 PSI/KS Drift Monitor, Adversarial Stress Test & Audit Dossier
python src/drift_redteam.py

# 4. Launch the Explainable Investigator Workbench
streamlit run app.py
```

*Note: `app.py` uses a hybrid graph lookup—reading pre-cached subgraphs from `artifacts/ego_subgraphs.json` for instant rendering, automatically invalidating cache via file modification timestamps (`st_mtime`), and slicing 2-hop neighborhoods directly from `artifacts/transactions.parquet` on the fly for any uncached account.*

---

## Regulatory & Governance References
* **RBI Model Risk Management (MRM) Guidance** (Dec 2026) — Risk-based tiering, chronological validation integrity, automation-bias override monitoring, and deterministic kill-switch fallbacks.
* **RBI Responsible AI (RAAI) Guidance** (Dec 2026) — Understandable by design (Sutra 6) and calibrated human-in-command oversight (Guidance II.F).
* **Banking AI Governance Implementation Framework (BAIGIF)** — Mitigating Judgement Displacement Risk (JDR) and transitioning from sandbox feasibility to demonstrable operational effectiveness.

---

*Disclaimer: This is an independent personal research project built strictly on synthetic data for educational and architectural exploration. All views, designs, and code are solely my own and do not represent or relate to my current employer or any institutional systems.*