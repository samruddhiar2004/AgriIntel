# AgriIntel — Development Progress Report

**Last Updated:** 2026-12-03  
**Current Phase:** Phase 11 — HPC Integration Interfaces (**Completed — Pending Approval for Phase 12**)

---

## Phase Status Overview

| Phase | Name | Status | Notes |
|---|---|---|---|
| **Phase 0** | Repository inspection, dataset audit & architecture design | **Completed** | Approved by user. All 10 deliverables under `docs/phase0/`. |
| **Phase 1** | Data engineering & preprocessing | **Completed** | Approved by user. Curated Parquet/CSV.GZ outputs, PII isolation, and 8 unit tests passing. |
| **Phase 2** | Exploratory data analysis (EDA) | **Completed** | Approved by user. `ml/eda/analyze.py`, `eda_summary.json`, `docs/phase2/PHASE2_EDA_REPORT.md`. |
| **Phase 3** | Predictive Intelligence (Module 01) | **Completed** | Approved by user. `ml/predictive/` (`P1`–`P4`), SHAP, MLflow, dual validation. |
| **Phase 4** | Causal Intelligence (Module 02) | **Completed** | Approved by user. `ml/causal/` (`C1`–`C3`), DAGs, cross-fitted DML & R-learner CATE, refutations. |
| **Phase 5** | Farmer Intelligence (Module 03) | **Completed** | Approved by user. `ml/farmer/pipeline.py` (K-Means $K=3$, top-5 peer similarity, regional benchmarks). |
| **Phase 6** | Crop Intelligence (Module 04) | **Completed** | Approved by user. `ml/crop/pipeline.py` (11 indices, 13 DAP bins, 49 stress-flagged plots). |
| **Phase 7** | Recommendation Intelligence (Module 05) | **Completed** | Approved by user. Separated `agronomic_rules.py` & evidence fusion across all 204 farmers. |
| **Phase 8** | FastAPI backend & PostgreSQL integration | **Completed** | Approved by user. 7 modular routers, JWT/RBAC, PostgreSQL ORM/DDL + SQLite fallback. |
| **Phase 9** | React frontend & dashboard integration | **Completed** | Approved by user. All 10 React + Vite + TS + Tailwind + Plotly pages built and verified. |
| **Phase 10** | Complete application testing & documentation | **Completed** | Approved by user. 36 pytest tests + Vite build green. |
| **Phase 11** | Prepare HPC integration interfaces | **Completed** | Implemented `ml/hpc/runner.py`, SHA-256 `artifact_manifest.json` generator, SLURM/PBS scripts, `experiment_matrix.json`, and unit tests. Awaiting approval for Phase 12 (Azure Deployment). |
| **Phase 12** | Prepare Azure deployment | Pending | Containerization, Azure Blob / PostgreSQL / App hosting IaC & deployment docs. |

---

## Phase 0 Key Findings Summary

1. **Dataset Verified (`data/raw/HUB_FARMERS_DAILY_DATA.csv`)**: `45,865` rows x `93` columns, `198` distinct non-blank `Farmer_ID`s, `490` consecutive calendar days (`2025-04-25` to `2026-08-27`), `100%` Sugarcane (`Co 86032`).
2. **Duplicate Root Cause Resolved**: `0` exact duplicate rows. The `807` repeated `(Farmer_ID, Date)` pairs (`909` extra rows) belong to **6 multi-plot farmers** (`Plot 2`, `_Plot_2`, `Plot 4`). Additionally, `1,453` rows have blank `Farmer_ID` (6 unnamed-ID plots + 1 weather station `'Satki - Hub Ws'`). True granularity is **Plot-Day**.
3. **Label & Target Audit**:
   - Both actual yield columns are `100%` empty; `Target_Yield_MT_Acre` is constant at `100`. Yield ML/causal claims are **infeasible**.
   - `Pest_Risk` (`4,588` rows) is a `100%` deterministic lookup of `Pest_name` (`SUGARCANE_YELLOW_LEAF_ALERT` -> `LOW_RISK` [252]; all other 27 alerts -> `MODERATE_RISK` [4,336]; 0 `HIGH_RISK`; 24 non-sugarcane fruit pest alerts). `Pest_name` must NEVER be used as an ML feature.
4. **Missingness Structure**:
   - `4` columns are `100%` empty; `19` columns are constant (zero variance).
   - Soil lab data (`Soil_pH`, `Available_N/P/K`) is missing cross-sectionally for `52` of `198` farmers (`0` farmers have partial soil lab records).
   - Satellite indices (`NDVI` etc.) cover `5,609` rows (`12.23%`, `112` dates) — causal outcomes must align to post-treatment pass windows rather than `t+1`.
5. **Local Environment Check**:
   - Python `3.11.9` and Node `v24.19.0` / npm `11.17.0` are installed.
   - `fastapi`, `pydantic`, `SQLAlchemy`, `psycopg2-binary`, `scikit-learn`, `xgboost`, `shap`, `scipy`, `numpy`, `pandas`, `pytest`, `alembic` are installed.
   - `dowhy`, `econml`, `catboost`, `mlflow`, `plotly` are **not yet installed** in the local Python environment.
   - `psql` CLI was not found on `PATH` (PostgreSQL installation/service must be verified before Phase 8).
   - Note: Importing `pandas` compiled C-extensions inside the restricted sandbox triggered an Application Control DLL block on `pandas._libs.tslibs.timezones`; pure Python stdlib ran cleanly, so virtual-env / App Control DLL allowance should be verified prior to Phase 1 execution.
