# Phase 0 — Predictive ML & Causal ML Feasibility Report

This document evaluates the scientific validity, leakage risks, sample sufficiency, and identification constraints of all predictive and causal tasks on `HUB_FARMERS_DAILY_DATA.csv`.

---

## 5. Predictive ML Feasibility Report

### 5.1 Disqualified / Infeasible Targets
| Candidate Target | Audit Finding | Decision |
|---|---|---|
| **Actual Yield (`Initial Year Yield`, `Final Year Yield`)** | 100% null (0/45,865 rows populated). | **INFEASIBLE** — Do not build yield regressors or fabricate labels. |
| **`Target_Yield_MT_Acre`** | Constant `100.0` (0 variance). | **DISQUALIFIED** — Explicitly prohibited; zero predictive signal. |
| **Conditional `Pest_Risk` (`MODERATE` vs `LOW`) using `Pest_name`** | Among the 4,588 populated rows, `LOW_RISK` (252) occurs **if and only if** `Pest_name == "SUGARCANE_YELLOW_LEAF_ALERT"`, and `MODERATE_RISK` (4,336) occurs for all other 27 `Pest_name` values. | **CRITICAL LEAKAGE TRAP** — Using `Pest_name` makes `Pest_Risk` a 100% trivial rule. Furthermore, there are zero `HIGH_RISK` samples. |

### 5.2 Label Quality Audit on `Pest_Risk` (4,588 Populated Rows)
1. **Unpopulated Rows (`41,277` / `90.00%`)**: Represent days with *no pest alert logged* — NOT confirmed "pest-free scouting negatives." Unreported alerts (e.g., `HUB - Bade Arun Baba` or 42 farmers with zero logged alerts) could reflect missing alert subscriptions rather than zero pest incidence.
2. **Non-Sugarcane Contaminant Labels (`24` rows)**: `Pest_name` contains alerts for **Guava** (`12` rows), **Pomegranate** (`11` rows), and **Banana** (`1` row) despite `Crop == "Sugarcane"` everywhere. These 24 rows must be flagged/filtered as label noise in Phase 1.
3. **Class Skew**: Only `MODERATE_RISK` (94.51%) and `LOW_RISK` (5.49%) exist among populated rows.

### 5.3 Valid, Scientifically Defensible Predictive Tasks (Module 01)
All supervised tasks will use **strictly lagged pre-prediction features** (no same-day `Pest_name`, no post-outcome variables, no PII) and **Farmer-Grouped + Chronological Validation** (`GroupTimeSeriesSplit` / expanding window across `Date` with zero `Farmer_ID` overlap between train and test folds where evaluating cross-farmer generalization, plus rolling forward-time validation within cohort):

| Task ID | Task Formulation | Target Definition | Valid Sample Scope | Candidate Algorithms | Primary Metrics | Caveats / Disclaimers |
|---|---|---|---|---|---|---|
| **P1** | **Pest Alert Incidence Forecasting** (Next 7 days / Next day) | Binary: `1` if a valid sugarcane pest alert occurs in `(t+1..t+7)` (or `t`), `0` otherwise | Active crop rows (`DAP >= 0`), restricted to farmers/dates within alert-system active window (`2025-09-10`–`2026-08-26`) and farmers with alert logging coverage | Logistic Regression (baseline), Random Forest, XGBoost, CatBoost | PR-AUC, ROC-AUC, Brier Score (calibration), Recall@Top-K | Predicts *alert trigger propensity*, not ground-truth scouting prevalence; requires probability calibration |
| **P2** | **Major Sugarcane Pest-Family Risk** | Multi-class or One-vs-Rest on top sugarcane alert families (`Mosaic` [1,166], `Woolly Aphid` [687], `Mite` [475], `Whitefly` [301], `Pyrilla` [286], `Borers` [686 combined]) | Populated sugarcane pest-alert rows (n=4,564 excluding 24 fruit-crop alerts), **without** `Pest_name` | Logistic Regression, Random Forest, XGBoost, CatBoost | Macro-F1, Weighted PR-AUC, per-class calibration | Conditional on alert occurrence; explains meteorological & growth-stage drivers via SHAP |
| **P3** | **Weather & Soil-Moisture Stress Risk** | Binary/ordinal risk of acute moisture deficit or heat/VPD stress in next 3–7 days (e.g., `SM_min1` dropping below stress threshold or high `VPD` + low `Rainfall_mm`) | All rows with valid IoT weather & soil moisture telemetry (~40,000+ rows) | Logistic Regression, Random Forest, XGBoost, CatBoost | PR-AUC, F1, Calibration ECE | Directly derived from physical telemetry; zero label-reporting bias |
| **P4** | **Crop & Sensor Anomaly Detection** | Unsupervised multivariate anomaly score | Two views: (a) Daily telemetry (`T_max`, `VPD`, `SM_min1/2`, `ET`), (b) Satellite pass residuals (`NDVI`, `NDMI`, `MSI` vs stage/taluka peer curve) | Isolation Forest (primary), Local Outlier Factor / Robust Z-score | Contamination stability, precision on injected/known sensor dropouts (`ST=0`, `Irrigation > 1.6M`) | Distinguishes agronomic stress anomalies from IoT sensor glitches |

---

## 6. Causal ML Feasibility Report (Module 02)

### 6.1 Causal Scope Boundaries
- **Strictly Prohibited:** Estimating causal effects on **Yield** (actual yield = 0% populated; target yield = constant `100`).
- **Valid Causal Outcomes:** Observed post-treatment satellite vegetation & moisture indices (`NDVI`, `NDMI`, `NDRE`, `EVI`, `MSI`) measured at the **next cloud-free satellite pass within a defined post-treatment horizon** (e.g., `t+7` to `t+21` days for irrigation; `t+14` to `t+30` days for nitrogen/fertilizer).
- **Why Horizon-Window Alignment Is Mandatory:** Satellite indices are only observed on `5,609` rows (`12.23%`, `112` distinct dates). Naive `t+1` lag would drop ~88% of treated events. Using a panel-event alignment (`pre-treatment pass within [t-14, t]` -> `treatment window [t, t+7]` -> `post-treatment pass within [t+7, t+28]`) preserves valid pre/post pairs without fabricating intermediate NDVI values.

### 6.2 Feasible Causal Questions & Estimands

| Experiment ID | Treatment ($T$) | Outcome ($Y$) | Key Confounders ($W$ / $X$) | Feasible Estimand & Methods | Sample & Positivity Assessment |
|---|---|---|---|---|---|
| **C1** | **High vs Moderate Irrigation Intensity** (`Irrigation_liters_per_acre` cumulative over 7-day window, winsorized/audited for extreme >1.6M outliers) | **Post-Irrigation Canopy Moisture & Greenness** ($\Delta\text{NDMI}$, $\Delta\text{NDVI}$, $\text{NDWI}_{post}$) at `t+7..t+21` | Pre-treatment `NDVI_pre`, `NDMI_pre`, `SM_min1/2`, `Rainfall_mm` (7d pre & concurrent), `ET`, `VPD`, `T_max`, `DAP`, `Crop_Growth_Stage`, `District`/`Taluka`, `Farm_Area_Acre` | ATE & CATE via **DoWhy** identification + **EconML `LinearDML` & `CausalForestDML`** | 8,567 irrigation rows across 169 farmers & 5,609 NDVI rows across 175 farmers. Overlap must be checked across `Rainfall` & `DAP` strata |
| **C2** | **Nitrogen / NPK Fertilizer Application** (Binary `N_applied > 0` or dose tier in 14-day window; `2,273` input rows across `128` farmers) | **Subsequent Canopy Chlorophyll & Greenness** ($\Delta\text{NDVI}$, $\Delta\text{NDRE}$, $\Delta\text{RECI}$) at `t+14..t+35` | Pre-treatment `NDVI_pre`, `NDRE_pre`, `DAP`, `Crop_Growth_Stage`, `Available_Nitrogen_kg_ha` (for 146-farmer soil-lab cohort), `Rainfall_mm`, `Irrigation_7d`, `GDD`, `District`/`Taluka` | ATE & CATE via **DoWhy** + **EconML `CausalForestDML` / `DML`** | Moderate sample size (128 treated farmers; 70 untreated farmers). Run both full-cohort (without lab N) and 146-farmer soil-lab sub-cohort sensitivity analysis |
| **C3 (Exploratory)** | **Irrigation / High Soil Moisture Regime** | **Subsequent Pest Alert Incidence** (`t+7..t+21`) | `T_min`, `T_max`, `H_max`, `LW_max`, `Rainfall_mm`, `DAP`, `District`, prior pest alert history | ATE via **DoWhy** + `LinearDML` | **Lower Confidence**: Flagged as exploratory because unlogged alerts cannot be separated from true absence of pests |

### 6.3 Structural Causal Model (DAG) & Mandatory Validation Suite
Every causal experiment in Module 02 must enforce:
1. **Explicit Causal DAG**: Separating pre-treatment confounders ($W$), effect modifiers ($X$ such as `Crop_Growth_Stage`, `Soil_pH`, `Farm_Area_Acre`), treatment ($T$), post-treatment mediators (excluded from adjustment set to prevent overcontrol bias), and outcome ($Y$).
2. **Positivity / Common Support Diagnostics**: Propensity score overlap plots (`0.05 <= e(x) <= 0.95` trimming sensitivity).
3. **Mandatory DoWhy Refutation Suite**:
   - *Placebo Treatment Refuter* (effect must collapse toward 0).
   - *Random Common Cause Refuter* (estimate must remain stable).
   - *Data Subset Refuter* (80% subsampling stability).
   - *Unobserved Confounder Sensitivity* (Rosenbaum / EconML sensitivity bounds).
4. **Honest Reporting**: Every causal card in the UI displays `ATE`, `95% CI`, `CATE` heterogeneity drivers, refutation p-values, sample count (`N_events`, `N_farmers`), and explicit **Assumptions & Limitations** (e.g., unobserved farmer management skill, irrigation unit outliers, satellite cloud-selection).
