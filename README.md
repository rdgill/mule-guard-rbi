# 🛡️ MuleGuard-RBI
**Temporal Graph + LightGBM Mule-Account & Layering Fraud Detection Engine with Explainable Investigation Workbench**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Model-LightGBM%20%2B%20NetworkX-green.svg)]()
[![XAI](https://img.shields.io/badge/XAI-SHAP%20%2B%20Split--Conformal-orange.svg)]()
[![Governance](https://img.shields.io/badge/Alignment-RBI%20MRM%20%26%20RAAI%20(Dec%202026)-red.svg)]()

> **Independent Personal Research Project** built on 100% synthetic Indian UPI/IMPS payment data to bridge domain-driven BFSI fraud risk leadership with applied AI engineering and regulatory governance.

---

## Executive Summary

Most banking fraud models fail in production for two reasons: they evaluate transactions as isolated tabular rows, and they treat governance as an afterthought.

**`MuleGuard-RBI`** addresses both by pairing **causal sliding-window graph features** (`NetworkX`) with **gradient boosting (`LightGBM`)**, **local `SHAP` reason codes**, and **Asymmetric Mondrian Split-Conformal Prediction**. Every escalated alert is mathematically bounded to prevent investigator alert fatigue while protecting high-velocity genuine MSME/kirana merchants from false-positive account freezes—aligned with the **Reserve Bank of India’s December 2026 Model Risk Management (MRM) and Responsible AI (RAAI) frameworks**.

---

## Architecture Overview

```text
Synthetic UPI/IMPS Simulator (src/data_generator.py)
   │  30-day multi-hop mule rings + high-velocity MSME/kirana edge cases
   ▼
Causal Temporal Graph Engine (src/graph_engine.py)
   │  Strict point-in-time sliding windows (τ <= t) | Cached 2-hop ego subgraphs
   ▼
Hybrid Model & Conformal Governance (src/model_governance.py)
   │  Tabular Baseline vs. Hybrid Graph + LGBM | Asymmetric Split-Conformal Triage | Local SHAP
   ▼
Explainable Investigator Workbench (app.py — Streamlit + Plotly)
   │  4 Executive Tabs: Triage Queue | 2-Hop Graph & SHAP | Override/Bias Log | MRM Kill-Switch Card
   ▼
Drift & Red-Team Validation (Planned — src/drift_redteam.py)
      PSI/KS Concept Drift | Adversarial Smurfing Evasion | PDF MRM Audit Dossier
```

---

## Latest Validation Results (Asymmetric Conformal Calibration)

Evaluated on a strict **chronological hold-out test split** (Days 26–30, $N = 69,895$ transactions) after calibrating on Days 21–25:

| Metric | Tabular-Only Baseline | Hybrid Graph + LGBM (Patched) | Governance Impact |
| :--- | :---: | :---: | :--- |
| **PR-AUC** | `0.7741` | **`1.0000`**\* | `+0.2259` lift from causal graph topology |
| **ROC-AUC** | `0.9995` | **`1.0000`**\* | Clean ranking separation across payment rails |
| **Genuine MSME Auto-Hold** | `0.00%` | **`0.00%`** | Zero kirana merchant freeze friction |
| **Total Fraud Capture Rate** | — | **`100.00%`** | Across `AUTO_HOLD` + `HITL_REVIEW` |

### Conformal Triage Calibration Fix (Before vs. After)

| Conformal Queue | Before (Symmetric $\alpha = 0.05$) | After (Asymmetric $\alpha_{\text{pos}}=0.02, \alpha_{\text{neg}}=0.002$) | Status |
| :--- | :---: | :---: | :--- |
| **`AUTO_CLEAR`** | `0` (`0.00%`) | **`69,635` (`99.63%`)** | Normal & MSME flow cleared |
| **`HITL_REVIEW`** | `69,844` (`99.93%`) | **`164` (`0.23%`)** | Bounded analyst queue (prevents alert fatigue) |
| **`AUTO_HOLD`** | `51` (`0.07%`) | **`96` (`0.14%`)** | High-certainty mule rings isolated |
| **Sample `Prob: 1.000` Tx** | `HITL_REVIEW` *(miscalibrated)* | **`AUTO_HOLD`** (`TXN_00421961`) | Quantile saturation resolved |

*\*Methodological Note (Synthetic Separability Caveat):* Because real Indian banking transaction graphs are protected under the DPDP Act and core-banking silos, this prototype uses a synthetic UPI/IMPS typology simulator modeled on IBM AML structural motifs. A `1.0000` hold-out PR-AUC reflects **clean synthetic separability**, not expected production performance. Adversarial evasion and noise stress-testing are scheduled next in `src/drift_redteam.py`.

---

## Day-by-Day Build Roadmap & Progress

| Day | Milestone | Key Deliverable / Artifact | Status |
| :--- | :--- | :--- | :---: |
| **Day 1** | Repository Setup & Governance Charter | Initialized `github.com/rdgill/mule-guard-rbi` and drafted RBI Model Inventory Card (`docs/MODEL_INVENTORY_CARD.md`). | ✅ Completed |
| **Day 2** | Synthetic Indian UPI/IMPS Simulator | Built `src/data_generator.py` generating multi-hop mule rings, shared devices, and high-velocity MSME/kirana hard negatives. | ✅ Completed |
| **Day 3** | Causal Temporal Graph Engine | Built `src/graph_engine.py` computing leakage-free sliding-window features ($\tau \le t$) and caching 2-hop ego subgraphs (`ego_subgraphs.json`). | ✅ Completed |
| **Day 4** | Hybrid Model, Ablation & Initial Calibration | Built `src/model_governance.py` with Tabular vs. Graph benchmarking, local SHAP reason codes, and symmetric split-conformal triage. | ✅ Completed |
| **Day 5** | Second-Line MRM Calibration Patch | Diagnosed `q_hat_neg = 1.0` outlier saturation (`HITL_REVIEW: 69,844`), patched asymmetric Mondrian calibration (`alpha_pos=0.02`, `alpha_neg=0.002`), and verified clean queue routing. | ✅ Completed |
| **Day 6** | Interactive Investigator Workbench | Built `app.py` (Streamlit + Plotly) with 4 tabs: Conformal Triage Queue, 2-Hop Graph & SHAP XAI, Analyst Override Log, and Kill-Switch Fallback Card. | ✅ Completed |
| **Day 7** | Benchmark Visuals & Artifact Hygiene | Consolidate `artifacts/`, generate PR-Curve & Global SHAP plots (`docs/images/`), and log final Day 5 numbers in `docs/MODEL_INVENTORY_CARD.md`. | ⏳ Next |
| **Day 8** | Concept Drift & Adversarial Red-Teaming | Build `src/drift_redteam.py` — PSI/KS drift checks, smurfing/slow-hop evasion stress tests (injecting realistic noise), and kill-switch trigger validation. | ⏳ Planned |
| **Day 9** | Automated MRM Audit Dossier | Extend `src/drift_redteam.py` to export a structured PDF/HTML MRM validation dossier mapped to RBI Dec 2026 & BAIGIF controls. | ⏳ Planned |
| **Day 10** | Cloud Deployment & Final Polish | Deploy `app.py` to Streamlit Community Cloud (zero-cost tier), verify end-to-end UX, and finalize USD MS-AAI Capstone presentation deck. | ⏳ Planned |

---

## Repository Structure

```text
mule-guard-rbi/
├── app.py                        # Streamlit Explainable Investigator Workbench (4 executive tabs)
├── docs/
│   └── MODEL_INVENTORY_CARD.md   # RBI MRM Dec 2026 Model Inventory & Governance Card
├── src/
│   ├── data_generator.py         # Synthetic Indian UPI/IMPS typology simulator
│   ├── graph_engine.py           # Causal sliding-window graph features & 2-hop ego caching
│   └── model_governance.py       # Hybrid LightGBM, asymmetric conformal triage & local SHAP
├── artifacts/                    # Pre-computed parquet/json/pkl outputs for sub-second UI load
└── README.md
```

---

## Quickstart (Local Verification)

```bash
# 1. Generate synthetic data (Days 1-30)
python src/data_generator.py

# 2. Extract causal temporal graph features & cache 2-hop subgraphs
python src/graph_engine.py

# 3. Train Hybrid LGBM, run asymmetric conformal calibration & compute SHAP
python src/model_governance.py

# 4. Launch the interactive Investigator Workbench
streamlit run app.py
```

---

## Regulatory & Governance References
* **RBI Model Risk Management (MRM) Guidance** (Dec 2026) — Risk-based tiering, chronological validation integrity, automation-bias override monitoring, and deterministic kill-switch fallbacks.
* **RBI Responsible AI (RAAI) Guidance** (Dec 2026) — Understandable by design (Sutra 6) and calibrated human-in-command oversight (Guidance II.F).
* **Banking AI Governance Implementation Framework (BAIGIF)** — Mitigating Judgement Displacement Risk (JDR) and transitioning from sandbox feasibility to demonstrable operational effectiveness.

---

*Disclaimer: This is an independent personal research project built strictly on synthetic data for educational and architectural exploration. All views, designs, and code are solely my own and do not represent or relate to my current employer or any institutional systems.*