# Phase 2 — Exploratory Data Analysis (EDA) Report

**Status:** Completed & Validated  
**Pipeline Entrypoint:** `python -m ml.eda.analyze`  
**Machine-Readable Output:** `data/processed/eda_summary.json`  
**Scope:** `204` Farmers (`198` original `Farmer_ID` + `6` quarantined blank-ID farm plots), `211` Farm Plots, `45,492` Farm Plot-Days (`2025-04-25` to `2026-08-27`). Excludes `373` quarantined weather station rows.

---

## 1. Level 2 (Population) vs Observation-Level Aggregation Findings

Because farmers contribute between `3` and `686` daily rows, averaging raw daily rows distorts population metrics. Key comparisons from `eda_summary.json`:

| Metric | Obs Count ($N_o$) | Obs-Weighted Mean (Median) | Contributing Farmers ($N_f$) | Farmer-Weighted Mean (Median) | Implication |
|---|---|---|---|---|---|
| `T_max` (°C) | 42,757 | 32.44 (31.92) | 203 | 32.56 (32.49) | Cross-farmer spread $\sigma = 1.54^\circ\text{C}$ vs daily $\sigma = 4.21^\circ\text{C}$ |
| `Rainfall_mm` | 45,492 | 2.12 (0.00) | 204 | 2.41 (2.18) | Zero-inflated daily series (`p75 = 0.0`) |
| `NDVI` | 5,609 | 0.4982 (0.5122) | 181 | 0.4961 (0.4885) | 23 farmers have 0 satellite observations |
| `NDMI` | 5,609 | 0.1846 (0.1935) | 181 | 0.1846 (0.1820) | Canopy moisture range `-0.18` to `+0.51` |
| `Irrigation (winsorized L/ac)` | 8,566 | 487,741 (418,397) | 173 | **436,116** (379,598) | Naive daily mean overstates farmer average by **+51,625 L/ac (+11.8%)** |
| `N_applied_kg` | 2,273 | 8.60 (2.10) | 132 | 8.40 (8.59) | Highly right-skewed daily doses (max `103.26` kg) |
| `Soil_pH` | 35,346 | 8.07 (8.09) | 151 | 8.04 (8.05) | Mildly alkaline black soils (`5.69` to `8.97`) |

---

## 2. Spatial Stratification (14 Districts, 20 Talukas)

*Note: `Village` is 97.63% missing and unsuitable for population stratification; `District` and `Taluka` have 100% coverage.*

Top Districts by Farm Coverage:
- **Pune**: `69` farmers (`73` plots, `15,528` obs), farmer mean NDVI `0.5288`, `36/69` with soil lab, `787` sugarcane pest alerts.
- **Dharashiv**: `32` farmers (`32` plots, `6,964` obs), farmer mean NDVI `0.4487`, `28/32` with soil lab, `677` alerts.
- **Sangli**: `21` farmers (`23` plots, `5,394` obs), **highest farmer mean NDVI (`0.6149`)**, `21/21` with soil lab, `843` alerts across `18` farmers.
- **Kolhapur**: `15` farmers (`15` plots, `4,014` obs), farmer mean NDVI `0.4817`, `662` alerts.
- **Ahilyanagar** (`14` farmers, NDVI `0.4472`), **Satara** (`13` farmers, NDVI `0.5715`), **Hingoli** (`9` farmers, NDVI `0.4158`).
- Hotter, lower-NDVI eastern tail: **Nanded** (`4` farmers, `T_max = 34.78°C`, NDVI `0.3352`), **Parbhani** (`1` farmer, `T_max = 35.35°C`, NDVI `0.3686`), **Beed** (`6` farmers, `T_max = 34.33°C`, NDVI `0.4116`).

---

## 3. Phenological Growth Stage & Seasonal Dynamics

Observed satellite indices follow expected sugarcane Co 86032 canopy development monotonically across active stages:

| Stage | Farmers ($N_f$) | Plots ($N_p$) | Obs ($N_o$) | Sat Obs | Farmer Mean NDVI | Farmer Mean NDMI | Farmer Mean MSI | Alerts / 1k Obs |
|---|---|---|---|---|---|---|---|---|
| `Pre-Planting (DAP < 0)` | 40 | 40 | 2,350 | 93 | 0.3896 | 0.0723 | 1.5266 | 20.43 |
| `Germination` | 71 | 73 | 1,934 | 249 | **0.3176** | 0.0442 | 1.6875 | 110.13 |
| `Tillering` | 151 | 155 | 7,839 | 1,265 | **0.3946** | 0.0939 | 1.4969 | 96.57 |
| `Grand Growth` | 198 | 204 | 25,961 | 3,246 | **0.5249** | 0.2092 | 1.2652 | 102.42 |
| `Ripening & Maturity` | 86 | 87 | 7,408 | 756 | **0.6109** | 0.2896 | 1.1717 | 118.66 |

**Seasonal Timeline (`2025-04` to `2026-08`):**
- Cohort ramps from `2` active farmers (`2025-04`–`2025-07`) to `196` active farmers (`2026-06`–`2026-07`).
- Peak heat & evaporative demand occurs in **April–May 2026** (`T_max` `36.73–37.20°C`, `VPD` `1.87–1.94`), coinciding with peak irrigation activity (`1,254` events in April, `1,793` in May).
- Monsoon rainfall peaks in **July 2026** (`6.83 mm/day` mean), lifting `NDVI` to `0.6646` and reducing irrigation events to `715`.
- Valid sugarcane pest alerts surge starting **January 2026** (`338`–`672` alerts/month vs `4`–`10`/month in late 2025) — **Phase 3 temporal splits must account for this regime shift**.

---

## 4. Soil-Lab Missingness Selection Bias (Critical Finding)

Comparing the `151` farmers with soil lab records vs the `53` farmers without soil lab records reveals **non-random reporting/onboarding differences**:
- **Soil-Available Cohort (`151` farmers):** Mean `234.1` obs/farmer, **`149/151` (98.7%)** have satellite NDVI, mean **`25.75` pest alerts/farmer** (median `24`).
- **Soil-Missing Cohort (`53` farmers):** Mean `191.4` obs/farmer, only **`32/53` (60.4%)** have satellite NDVI, mean **`12.60` pest alerts/farmer** (median **`3.0`**).

*Implication:* Missing soil lab records indicate lower digital/telemetry onboarding; Phase 3 pest models must restrict negative training windows to active-alert-covered periods/cohorts or include coverage indicators rather than treating unlogged farms as pest-free.

---

## 5. Pest Families, Fertilizers & Correlation Structure

- **Valid Sugarcane Pest Families (`4,556` alerts):** `Mosaic` (`1,166`), `Woolly_Aphid` (`687`), `Borer` (`686`), `Other_Sugarcane_Disease` (`498`), `Mite` (`475`), `Whitefly` (`301`), `Pyrilla` (`286`), `Yellow_Leaf` (`252`), `Aphids` (`205`). Alert days show slightly higher mean rainfall (`2.90` vs `2.04 mm`) and `H_max` (`87.79%` vs `86.98%`).
- **Top Fertilizer Mixes (`2,273` events):** `Micronutrient Slurry; NPK 24:24:0; Urea` (`319`), `Micronutrient Slurry; Urea` (`256`), `Calcium Nitrate; 13:0:45; Boron` (`225`), `Calcium Nitrate; Boron` (`196`).
- **Collinearity & Lag Motivation:**
  - Satellite indices are highly collinear: `NDVI` vs `NDRE` ($r = 0.9813$), `NDMI` ($r = 0.9160$), `EVI` ($r = 0.9012$), `MSI` ($r = -0.7363$).
  - Weather coupling: `T_max` vs `ET` ($r = 0.8331$), `T_max` vs `VPD` ($r = 0.7847$).
  - Same-day `Rainfall_mm` vs `SM_min1` ($r = 0.0245$) and `NDMI` vs `SM_min1` ($r = -0.0239$) confirm that agronomic responses occur over **multi-day lagged windows**, validating our Phase 1 backward-rolling and post-treatment satellite-pass window design.
