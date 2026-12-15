# Model Inventory & Governance Card — MuleGuard-RBI (v1.0)
*Aligned with RBI Guidance on Regulatory Principles for Model Risk Management (Dec 3, 2026) & Guidance on Responsible Adoption of AI (Dec 10, 2026)*

* **Model ID / Name:** `MULE-GRAPH-LGBM-001` (MuleGuard Temporal Graph + LightGBM Fraud Engine)
* **Risk Tier Classification:** **HIGH** *(Material customer & financial impact; automated account-hold recommendations — RBI MRM Para 17–19; RAAI Guidance II.E)*
* **Three Lines of Defence Mapping:**
  * *First Line (Model Owner & Developer):* Fraud Risk Analytics Engineering (`github.com/rdgill`)
  * *Second Line (Independent Validation):* Model Risk Management & Compliance Challenge Suite (`tests/test_temporal_leakage.py` & `src/drift_redteam.py`)
  * *Third Line (Assurance):* Audit-ready JSON/PDF validation dossier export
* **Human Oversight Architecture (RAAI Guidance II.F & MRM Para 56–58):**
  * **Conformal Prediction Triage:** High-certainty alerts trigger temporary hold; ambiguous boundary cases (`alpha = 0.05`) route to **Human-in-the-Loop** investigator review with mandatory SHAP reason codes.
  * **Override & Automation Bias Telemetry:** Investigator overrides are logged and reviewed periodically to detect decision fatigue or over-reliance.
* **Resilience & Safe Fallback (RAAI Guidance IX.C & MRM Para 41):**
  * Instant kill-switch reverts scoring to deterministic rule-based velocity thresholds if Population Stability Index (PSI) exceeds `0.25` or graph pipeline latency breaches SLA.
