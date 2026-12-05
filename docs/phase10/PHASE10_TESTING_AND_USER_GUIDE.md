# Phase 10 — Complete Application Testing & User Guide

**Status:** Completed & Validated  
**Test Scope:** ML/Data Unit & Integrity Tests (`ml/tests/`), FastAPI Integration Tests (`backend/tests/test_api_integration.py`), End-to-End Scientific/PII/RBAC Tests (`backend/tests/test_e2e_scientific.py`), and TypeScript + Vite Production Build (`frontend/`).

---

## 1. Automated Verification Matrix

| Layer | Suite | Coverage |
|---|---|---|
| **Phase 1: Data Engineering** | `ml/tests/test_phase1_preprocessing.py`, `test_phase1_features.py` | Multi-plot & blank-ID resolution (`204` farmers, `211` plots, `0` collisions), row conservation (`45,492 + 373 = 45,865`), strict causal rolling windows, PII guard |
| **Phase 2: EDA** | `ml/tests/test_phase2_eda.py` | Farmer-weighted vs observation-weighted logic, Pearson correlation, District/Taluka/Stage/Month conservation |
| **Phase 3: Predictive ML** | `ml/tests/test_phase3_predictive.py` | Leakage guard (`Pest_name` / `target_*` / PII), chronological & farmer-grouped CV splits, `P1`–`P4` artifacts |
| **Phase 4: Causal ML** | `ml/tests/test_phase4_causal.py` | DAG GML validity, zero yield causal claims, longitudinal ordering (`W <= t0 -> T -> Y`), `C1`–`C3` artifacts & refutations |
| **Phase 5: Farmer Intel** | `ml/tests/test_phase5_farmer.py` | Equal-farmer aggregation, self-excluded peer matching, zero PII in `farmer_profiles.json` |
| **Phase 6: Crop Intel** | `ml/tests/test_phase6_crop.py` | 13 DAP bins, sharp-drop & no-satellite anomaly rules (`139` normal, `49` stress, `22` no-satellite) |
| **Phase 7: Recommendations** | `ml/tests/test_phase7_recommendations.py` | Rule isolation from ML, zero numeric dosage prescriptions, evidence layer provenance across `204` farmers |
| **Phase 8: FastAPI Backend** | `backend/tests/test_api_integration.py` | Health, dashboard, directory, predictive/causal/crop routers, live What-If simulation, JWT/RBAC (`401`/`403`/`200`), review persistence |
| **Phase 10: E2E Scientific & RBAC** | `backend/tests/test_e2e_scientific.py` | Recursive zero-PII scan across 19 GET endpoints, non-fabrication on 53 soil-missing/no-satellite farmers, full admin user creation + agronomist `MODIFIED` review workflow |
| **Phase 9: Frontend** | `cd frontend && cmd /c npm run build` | `tsc -b` strict TypeScript check + Vite production bundle |

---

## 2. Application User Guide (10 Pages)

1. **Main Dashboard (`/`)**: Population KPIs (farmers, plots, observations separated), Level 1 drill-down spotlight, monthly NDVI vs pest alerts, District breakdown, pest families, and cluster share.
2. **Predictive Intelligence (`/predictive`)**: Toggle `P3` Stress vs `P1` Pest Alert, inspect Chronological vs Farmer-Grouped CV metrics, Global SHAP drivers, District Isolation Forest anomaly rates, and Level 1 farmer local SHAP drivers.
3. **Causal Intelligence (`/causal`)**: Switch between `C1` (Irrigation $\rightarrow$ $\Delta$NDMI), `C2` (Nitrogen $\rightarrow$ $\Delta$NDVI), and `C3` (Exploratory Pest), inspect DAGs, ATE/CATE heterogeneity, refutation results, assumptions/limitations, and run the **What-If CATE Simulator**.
4. **Farmer Intelligence (`/farmer-intel`)**: Explore K-Means ($K=3$) segments, 20-Taluka practice benchmarks, and Level 1 Farmer profiles with Top-5 similar peers and telemetry curves.
5. **Crop Intelligence (`/crop-intel`)**: Track all 11 satellite indices across 13 DAP bins and growth stages, audit measurement completeness, and inspect anomalous plots.
6. **Recommendations (`/recommendations`)**: Filter the population triage queue, inspect 4-layer evidence cards, browse the separated agronomic rules catalog, and submit/persist Agronomist Sign-Offs (`APPROVED`, `MODIFIED`, `REJECTED`).
7. **Farmer Directory (`/directory`)**: Search and filter all 204 anonymized farmers with one-click drill-down.
8. **Reports & Analytics (`/reports`)**: Review Phase 1 data-conservation metrics, observation-vs-farmer weighting comparisons, and export full JSON analytics reports.
9. **Model Performance (`/model-performance`)**: Audit all MLflow-tracked predictive, causal, and clustering validation metrics in one view.
10. **Administration (`/admin`)**: Sign in (`admin` / `agronomist` / `analyst`), verify data governance guarantees, inspect system DB status, and view audit logs.
