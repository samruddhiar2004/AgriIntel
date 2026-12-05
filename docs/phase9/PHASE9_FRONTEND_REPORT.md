# Phase 9 — React + Vite + TypeScript + Tailwind CSS + Plotly Frontend Report

**Frontend Root:** `frontend/`  
**Stack:** React 18, Vite 6, TypeScript, Tailwind CSS, Plotly (`plotly.js-dist-min`), React Router v6, Lucide Icons.

---

## 1. Ten Implemented Application Pages

1. **Main Dashboard (`DashboardPage.tsx`, `/`):** Level 2 All-Farmer KPIs (strictly separating farmer, plot, and observation counts), Level 1 spotlight card when a `Farmer_ID` is selected, Monthly NDVI vs Pest Alerts Plotly chart, District coverage & NDVI chart, Sugarcane pest families chart, and K-Means segment distribution.
2. **Predictive Intelligence (`PredictivePage.tsx`, `/predictive`):** Task switcher (`P3` Stress vs `P1` Pest Alert), Chronological vs 5-Fold Farmer-Grouped CV model comparison chart, Global SHAP Top-15 importances, Isolation Forest District anomaly rates, high-risk farmer table, and Level 1 local SHAP risk inspector.
3. **Causal Intelligence (`CausalPage.tsx`, `/causal`):** Experiment switcher (`C1`, `C2`, `C3`), Causal DAG node/edge visualization, Linear DML & R-Learner Forest ATE + overlap KPIs, Stage CATE heterogeneity chart, heterogeneity drivers, interactive **What-If CATE Simulator**, refutation table, and explicit assumptions/limitations.
4. **Farmer Intelligence (`FarmerIntelPage.tsx`, `/farmer-intel`):** Level 2 K-Means ($K=3$) segments, 20-Taluka practice benchmarks (with `Village` missingness note), and Level 1 Farmer profile with Top-5 similar peers and telemetry chart.
5. **Crop Intelligence (`CropIntelPage.tsx`, `/crop-intel`):** Measurement completeness audit, selectable 11-index 30-day DAP curves (`median`, `p25`, `p75`), growth-stage bar chart, anomalous stress plot table (`49` flagged plots), and plot-level observed timeseries (`connectgaps: false` for missing satellite passes).
6. **Recommendation Intelligence (`RecommendationsPage.tsx`, `/recommendations`):** Population triage queue (`HIGH` / `MEDIUM` / `LOW`), separated expert agronomic rules catalog, Level 1 four-layer evidence card (`Observed`, `Predictive ML`, `Causal ML`, `Expert Rules`), Data Quality indicator, and persistent Agronomist Sign-Off form.
7. **Farmer Directory (`FarmerDirectoryPage.tsx`, `/directory`):** Searchable, filterable, paginated registry of all `204` anonymized farmers with quarantined-ID badges and one-click Level 1 inspection.
8. **Reports & Analytics (`ReportsPage.tsx`, `/reports`):** Phase 1 data-conservation metrics, observation-weighted vs farmer-weighted comparison table, and JSON report download.
9. **Model Performance (`ModelPerformancePage.tsx`, `/model-performance`):** Consolidated leaderboards across Predictive (`P1`, `P3`), Causal (`C1`–`C3`), and K-Means clustering ($K=3..6$).
10. **Administration (`AdminPage.tsx`, `/admin`):** JWT login & role switching (`admin`, `agronomist`, `analyst`), data-governance summary, system status KPIs, and audit log viewer.
