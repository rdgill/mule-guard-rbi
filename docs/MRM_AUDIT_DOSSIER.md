# MuleGuard-RBI: Second-Line MRM Audit Dossier (Week 5)
**Generated:** 2026-12-30 20:03:13  
**Model ID:** `MULEGUARD_HYBRID_LGBM_V1_ASYM`  
**Kill-Switch Status:** **TRIGGER FALLBACK** (Max PSI: `0.7931`)

## 1. Covariate Drift Monitoring (Train vs. Test)
| Feature | PSI | KS Stat | p-value | Status |
| :--- | ---: | ---: | ---: | :--- |
| `src_passthrough_amt_ratio` | 0.7931 | 0.2801 | 0.000000 | CRITICAL_DRIFT (Trigger Kill-Switch) |
| `src_pagerank` | 0.1771 | 0.1420 | 0.000000 | MODERATE_DRIFT (Monitor) |
| `src_fan_out_in_ratio_24h` | 0.0017 | 0.0172 | 0.000000 | STABLE |
| `amount_inr` | 0.0003 | 0.0051 | 0.111608 | STABLE |
| `src_secs_since_last_in` | 0.0003 | 0.0058 | 0.048554 | STABLE |
| `dst_smurf_cnt_1h` | 0.0000 | 0.0002 | 1.000000 | STABLE |
| `src_device_shared_accounts` | 0.0000 | 0.0006 | 1.000000 | STABLE |

## 2. Adversarial Evasion Stress Test
| Scenario | Severity | PR-AUC | Recall @ p>=0.50 | Recall @ p>=0.10 |
| :--- | ---: | ---: | ---: | ---: |
| L0: Baseline (Unperturbed) | 0.00 | 0.9318 | 60.42% | 100.00% |
| L1: Mild Timing Jitter | 0.25 | 0.9315 | 60.42% | 100.00% |
| L2: Smurfing Split + Delay | 0.50 | 0.9294 | 60.42% | 98.96% |
| L3: Device Rotation + Mimicry | 0.75 | 0.7661 | 29.17% | 65.62% |
| L4: Full Adaptive Evasion | 1.00 | 0.7264 | 29.17% | 58.33% |

## 3. Governance Conclusion (RBI Dec 2026 MRM Para 41 & 57)
- **Synthetic Separability Caveat:** Baseline PR-AUC (`1.0000`) reflects clean simulated motifs. Under L3–L4 adaptive evasion (slower dwell times, split smurfing, rotated devices), PR-AUC and recall degrade realistically—demonstrating why **Split-Conformal HITL review**, **override monitoring**, and the **deterministic Kill-Switch** are required in production.
- **Visual Artifacts:** `docs/images/drift_psi_report.png` and `docs/images/adversarial_evasion_curve.png`.