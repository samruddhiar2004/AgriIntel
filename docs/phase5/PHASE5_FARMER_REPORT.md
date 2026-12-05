# Phase 5 — Farmer Intelligence (Module 03) Report

**Status:** Completed & Validated  
**Pipeline Entrypoint:** `python -m ml.farmer.pipeline`  
**MLflow Experiment:** `agriintel_farmer_intelligence`  
**Artifacts Directory:** `data/artifacts/farmer/`

---

## 1. Methodology & Safeguards

1. **Equal-Farmer Aggregation (`ml/farmer/pipeline.py`):** All daily plot telemetry (`45,492` rows) is first aggregated to **1 row per farmer (`N=204`)** across **`211` farm plots** so high-frequency loggers never skew population averages.
2. **Clustering Feature Audit & Missing Data Handling:** Selected `11` non-constant, non-PII agro-climatic and practice-intensity features with `>=95%` farmer completeness (`mean_sm_min1` missing for `10/204` farmers; `mean_tmax/vpd/et` missing for `1/204`; all other `8` features `100%` populated). Excluded `soil_lab` and `NDVI` from clustering inputs to avoid dropping or fabricating the `53` soil-missing / `23` satellite-missing farmers.
3. **No Fabricated Performance Rankings:** Because actual yield is `100%` unpopulated, segments represent **descriptive agro-climatic & practice archetypes**, not farmer performance rankings.
4. **PII Exclusion:** `Farmer_Name`, `Mobile_Number`, `Latitude`, and `Longitude` are excluded from `farmer_profiles.json` and `regional_benchmarks.json`.

---

## 2. Segmentation Results (`cluster_summary.json`)

Evaluated $K \in \{3, 4, 5, 6\}$ using Silhouette Score & Davies-Bouldin Index; selected **$K = 3$** (Silhouette = **`0.1815`**, Davies-Bouldin = **`1.6897`**):

| Cluster ID | Descriptive Segment Label | Farmers ($N_f$) | Plots ($N_p$) | Obs ($N_o$) | Mean Area (ac) | Mean $T_{\max}$ (°C) | Mean Rain (mm/d) | Irrig / 100d | Fert / 100d | Observed NDVI ($N_{sat}$) |
|---|---|---|---|---|---|---|---|---|---|---|
| **0** | `Cool-Humid / Standard-Irrigation` | **62** | 65 | 13,443 | 1.04 | 31.07 | 3.24 | 13.30 | 3.60 | **0.5540** (`49`) |
| **1** | `Moderate-Climate / High-Irrigation-Cadence / Larger-Holdings` | **89** | 92 | 21,787 | 2.33 | 32.92 | 2.11 | 23.36 | 7.21 | 0.4764 (`89`) |
| **2** | `Warm-Arid / High-Irrigation-Cadence` | **53** | 54 | 10,262 | 0.80 | 33.70 | 1.95 | 20.92 | 1.30 | 0.4709 (`43`) |

---

## 3. Peer Similarity & Regional Benchmarks

- **Top-5 Similar Farmers (`farmer_profiles.json`):** Every farmer (`204/204`) has 5 nearest peer matches computed in standardized 11-D agro-climatic/management space with similarity score $\frac{1}{1 + d}$ and explicit match reasons (same district, matched temperature regime, similar farm area, same segment).
- **Regional Benchmarks (`regional_benchmarks.json`):** Farmer-weighted summaries across `14` Districts, `20` Talukas, `55` Sugar Factories, plus explicit populated-only `Village` breakdown (`97.63%` missingness note).
