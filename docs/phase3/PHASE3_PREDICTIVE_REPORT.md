# Phase 3 — Predictive Intelligence (Module 01) Report

**Status:** Completed & Validated  
**Training Entrypoint:** `python -m ml.predictive.train`  
**MLflow Experiment:** `agriintel_predictive_intelligence` (`mlflow.db` / `mlruns`)  
**Artifacts Directory:** `data/artifacts/predictive/`

---

## 1. Leakage Prevention & Validation Protocol

- **Strict Causality (`ml/predictive/dataset_builder.py`):** All features for observation date $t$ use strictly $\le t$ telemetry, backward rolling windows (`[t-6..t]`, `[t-13..t]`), and last-observed satellite indices $\le t$ with `days_since_satellite_obs` staleness.
- **Explicit Leakage & PII Guard (`assert_no_leakage_columns`):** Prohibits `Pest_name`, `Pest_Risk`, `pest_*`, `target_*`, yield placeholders, and all PII fields from feature matrices.
- **Dual Validation (`ml/predictive/validation.py`):** Every supervised model is evaluated on **both**:
  1. **Chronological Holdout** (75% earlier dates $\rightarrow$ strictly future 25% dates).
  2. **5-Fold Farmer-Grouped CV (`StratifiedGroupKFold`, `groups=farmer_id`)** (zero farmer overlap across folds).

---

## 2. Benchmark Results Across Four Predictive Tasks

### Task P1 — Next-7-Day Sugarcane Pest Alert Occurrence (`n=31,115`, `158` alert-covered farmers, pos rate `36.82%`)
*Scope restricted to active crop (`DAP >= 0`) from `2026-01-01` onward among farmers with alert-system coverage so unsubscribed farms are not mislabeled.*

| Model | Chrono ROC-AUC | Chrono PR-AUC | Chrono Brier | Group-CV ROC-AUC | Group-CV PR-AUC | Group-CV Brier | Group-CV ECE |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.6081 | **0.4899** | 0.2460 | 0.6340 | 0.5003 | 0.2207 | **0.0162** |
| **Random Forest (Selected)** | **0.6086** | 0.4607 | **0.2261** | 0.7643 | 0.6716 | 0.1926 | 0.0832 |
| XGBoost | 0.5829 | 0.4405 | 0.2557 | **0.7865** | **0.6898** | **0.1783** | 0.0332 |
| CatBoost | 0.5360 | 0.4024 | 0.2591 | 0.7775 | 0.6756 | 0.1824 | 0.0388 |

- **Scientific Interpretation:** Farmer-Grouped CV reaches `0.7865` ROC-AUC (`XGBoost`), while Chronological Holdout (`cutoff 2026-06-24`) drops to `0.6086` (`Random Forest`) because the holdout tests monsoon conditions (`late June–Aug 2026`) after training predominantly on dry winter/summer months. Top SHAP drivers (`Random Forest`): `vpd_mean_7d`, `t_min`, `et_sum_7d`, `temp_range`, `days_since_satellite_obs`.

### Task P2 — Sugarcane Pest-Family Classification (`n=4,556` alerts, `9` classes, zero `Pest_name` leakage)
*Predicts pest family conditional on a valid sugarcane alert purely from meteorological, soil, stage, and vegetation features.*

| Model | Chrono Macro-F1 | Chrono Acc | Group-CV Macro-F1 | Group-CV Weighted-F1 | Group-CV Top-2 Acc |
|---|---|---|---|---|---|
| Logistic Regression | 0.0933 | **0.1759** | 0.0974 | 0.1571 | 0.3995 |
| **Random Forest (Selected)** | **0.1197** | 0.1659 | **0.1658** | **0.1943** | 0.3745 |
| XGBoost | 0.0914 | 0.1670 | 0.1278 | 0.1888 | **0.4080** |
| CatBoost | 0.1154 | 0.1416 | 0.1546 | 0.1652 | 0.3165 |

- **Scientific Interpretation:** Top-2 accuracy (`0.4080`) outperforms a 9-class uniform baseline (`0.222`), while modest Macro-F1 (`0.1658`) confirms that fine-grained pest species cannot be separated solely by macro-weather without field scouting.

### Task P3 — Next-7-Day Weather & Soil-Moisture Stress Risk (`n=41,841`, `202` farmers, pos rate `28.00%`)
*Predicts acute heat/VPD dry spells or root-zone moisture deficit (`SM_min1 < 35%`) over `(t+1..t+7)`.*

| Model | Chrono ROC-AUC | Chrono PR-AUC | Chrono Brier | Group-CV ROC-AUC | Group-CV PR-AUC | Group-CV Brier | Group-CV ECE |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.9091 | 0.7458 | 0.0959 | 0.9129 | 0.8320 | 0.1003 | 0.0058 |
| Random Forest | 0.9376 | 0.8559 | **0.0769** | 0.9454 | 0.8937 | 0.0794 | 0.0266 |
| XGBoost | 0.9401 | 0.8575 | 0.0823 | **0.9458** | **0.8945** | **0.0785** | **0.0051** |
| **CatBoost (Selected)** | **0.9413** | **0.8592** | 0.0775 | 0.9454 | 0.8928 | 0.0789 | 0.0079 |

- **Top SHAP Drivers (`CatBoost`):** `sm_min1_clean` (`0.6987`), `sm_max1` (`0.6651`), `sm_min1_mean_7d` (`0.3545`), `et_sum_7d` (`0.2268`), `h_min` (`0.1953`), `h_max` (`0.1951`), `day_after_planting_dap` (`0.1707`), `vpd` (`0.1685`).

### Task P4 — Multivariate Crop & Sensor Anomaly Detection (Isolation Forest)
- **Evaluated Rows:** `43,142` active plot-days across `203` farmers (`12` features, `contamination=0.03`).
- **Flagged Anomalies:** `1,295` (`3.00%`), concentrated in hotter eastern districts: `Nanded` (`9.86%`), `Parbhani` (`6.43%`), `Beed` (`5.73%`), `Chhatrapati Sambhajinagar` (`5.37%`), `Dharashiv` (`5.09%`), vs `Pune` (`0.92%`).

---

## 3. Level 1 & Level 2 Risk Outputs

- **Scored Active Entities:** `210` farm plots across `203` farmers (`1` plot had pre-planting-only observations and was excluded from active scoring).
- **High-Risk Cohort Counts:** `2` farmers with `pest_alert_risk_prob_7d >= 0.60`; `16` farmers with `weather_moisture_stress_prob_7d >= 0.60`.
- **Saved Artifacts:** `predictive_summary.json`, `plot_risk_summaries.json` (with local top-5 SHAP drivers & confidence tiers), `farmer_risk_summaries.json`, and serialized `.joblib` pipelines.
