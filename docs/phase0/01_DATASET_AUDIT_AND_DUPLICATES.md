# Phase 0 — Dataset Audit, Missing-Value Report, Feature Inventory & Duplicate Analysis

**Source File:** `data/raw/HUB_FARMERS_DAILY_DATA.csv` (33,291,779 bytes; read-only)  
**Audit Method:** Direct full-file scan of all 45,865 rows and 93 columns (zero modification to raw data).

---

## 1. Dataset Audit Summary

| Metric | Observed Value | Notes |
|---|---|---|
| **Total Observations (Rows)** | **45,865** | Daily plot-level agricultural & IoT records |
| **Total Columns** | **93** | Spanning 9 domain feature groups + `Date` |
| **Distinct Non-Blank `Farmer_ID`** | **198** | Anonymized/encoded farmer identifiers |
| **Blank `Farmer_ID` Rows** | **1,453** (3.17%) | 7 distinct `Farmer_Name` labels sharing `(17.5230, 74.0939)` |
| **Distinct `Date` Values** | **490** | Format `DD-MM-YYYY`, zero unparseable dates |
| **Chronological Date Span** | **2025-04-25 to 2026-08-27** | 490 consecutive calendar days (100% calendar continuity globally) |
| **Observations per `Farmer_ID`** | Min **3**, Median **220**, Mean **224.3**, Max **686** | Imbalanced longitudinal panel; max > 490 due to multi-plot farmers |
| **Crop & Variety** | `Sugarcane` / `Co 86032` | 100% constant across all 45,865 rows |
| **Geographic Scope** | **14 Districts**, **20 Talukas**, **55 Sugar Factories** | Primarily Maharashtra sugarcane belt (Lat `16.24`–`20.25`, Lon `73.83`–`77.58`) |
| **Exact Duplicate Rows** | **0** | No byte-for-byte duplicate records |
| **Actual Yield Columns** | **0 populated** | Both `Initial Year Yield` and `Final Year Yield` are 100% null |
| **Target Yield Column** | Constant **`100`** | `Target_Yield_MT_Acre` has zero variance (not usable as ML target) |

### Key Structural Finding: True Unit of Observation
The dataset is **NOT** strictly 1 row per `(Farmer_ID, Date)`. Six farmers have multiple cultivated plots (`Plot 2`, `_Plot_2`, `Plot 4`) tracked under the same `Farmer_ID`, and 1,453 rows have missing `Farmer_ID` (including one apparent weather station `"Satki - Hub Ws"` with 373 rows, zero NDVI, and zero pest alerts). Therefore, the canonical analytical grain must be **Plot-Day (`plot_id`, `Date`)**, rolled up to **Farmer (`Farmer_ID`)** for Level 1/Level 2 reporting.

---

## 2. Missing-Value Report

### 2.1 Missingness Taxonomy (Critical for Imputation & Modeling)
Missingness in this dataset falls into **five distinct structural regimes** — treating them identically would corrupt downstream ML and causal inference:

1. **Completely Empty Columns (4 columns — 100.00% null):**
   - `Initial Year Yield (Previous Year Yield)` (45,865 null)
   - `Final Year Yield (Current Year Yield)` (45,865 null)
   - `Electrical_Conductivity_dS_m` (45,865 null)
   - `Organic_Carbon_Percent` (45,865 null)
   - *Action:* Exclude from modeling; retain schema placeholders only for future ingestion.

2. **Blockwise Cross-Sectional Farmer Missingness (4 columns — 22.93% null / 10,519 rows):**
   - `Soil_pH`, `Available_Nitrogen_kg_ha`, `Available_Phosphorus_kg_ha`, `Available_Potassium_kg_ha`
   - **Audit Fact:** Among the 198 non-blank `Farmer_ID`s, **146 farmers** have 100% populated soil lab values, **52 farmers** have 100% missing soil lab values, and **0 farmers** have partial soil lab values. `Mobile_Number` exhibits the exact same 10,519-row null pattern.
   - *Action:* Do NOT forward-fill/interpolate within farmer. Use explicit missingness indicator flags (`soil_lab_available`) or restrict soil-conditioned causal/clustering models to the 146-farmer complete-soil sub-cohort (or compare both).

3. **Sparse Event Logs (Null = No Event Logged, Not Missing Sensor):**
   - **Fertilization / Input Events** (`Activity Name`, `Input Type`, `Input Name`, `Input Qty`, `N`, `P`, `K`, `S`, `Ca`, `Mg`, `Fe`): **95.04% null** (2,273 populated rows across 128 non-blank farmers and 342 dates, `2025-08-29` to `2026-08-27`).
   - **Irrigation Events** (`Irrigation_liters_per_acre`): **81.32% null** (8,567 populated rows across 169 non-blank farmers and 321 dates, `2025-08-06` to `2026-08-27`).
   - **Pest Alerts** (`Pest_name`, `Pest_Risk`): **90.00% null** (4,588 populated rows across 156 non-blank farmers and 187 dates, `2025-09-10` to `2026-08-26`).

4. **Periodic Satellite Overpass Cadence (11 columns — 87.77% null):**
   - `NDVI`, `EVI`, `NDWI`, `RECI`, `NDRE`, `NDMI`, `LSWI`, `SAVI`, `MSI`, `TGI` (5,609 populated rows; `CIG` has 5,607 populated rows) across **175 non-blank farmers** and **112 distinct dates** (`2025-09-25` to `2026-08-01`).
   - *Action:* Represents physical satellite revisit + cloud-free acquisition dates. Never impute linearly across multi-month gaps without flagging observed vs interpolated status.

5. **Sensor / Weather Telemetry Dropouts (1%–13% null) & Metadata Gaps:**
   - `ST_min`, `ST_max`: 1.07% null (490 rows).
   - `Wind_direction`: 4.19% null (1,920 rows).
   - `T_min`, `T_max`, `H_min`, `H_max`, `P_min`, `P_max`, `VPD`, `GDD`, `ET`: 5.96% null (2,735 rows).
   - `WS_min`, `WS_max`: 5.93% null (2,718 rows); `Si_min`, `Si_max`: 5.91% null (2,712 rows).
   - `SM_min1`, `SM_max1`: 6.10% null (2,798 rows); `LW_min`, `LW_max`: 6.42% null (2,943 rows); `Lux_min`, `Lux_max`: 7.04% null (3,229 rows).
   - `SM_min2`, `SM_max2`: 12.68% null (5,814 rows).
   - `Village`: **97.63% null** (only 1,085 populated rows across 3 values: `HUB` [622], `kherade Vita` [316], `NISRALE` [147]). Use `District` & `Taluka` (0% null) as primary spatial strata.
   - `Farmer_ID`: **3.17% null** (1,453 rows).

### 2.2 Constant (Zero-Variance) Columns (19 Columns)
These columns are 100% populated but take only **1 unique value** across all 45,865 rows:
- **Crop & Schedule (4):** `Crop` (`Sugarcane`), `Crop_Variety` (`Co 86032`), `Target_Yield_MT_Acre` (`100`), `Harvest_Date` (`27-12-2026`).
- **Soil Type & Micronutrients (9):** `Soil_Type` (`Medium Deep Black Soil`), `Available_Sodium_meq_100g` (`1.2`), `Free_Lime_CaCO3_Percent` (`8.5`), `Iron_ppm` (`4.2`), `Manganese_ppm` (`6.5`), `Zinc_ppm` (`0.85`), `Copper_ppm` (`1.1`), `Sulphur_ppm` (`12.5`), `Boron_ppm` (`0.45`).
- **Irrigation Specs (6):** `Irrigation_Method` (`Drip`), `Drip_Efficiency` (`90%`), `Emitter_Count` (`4000`), `Emitter_Spacing_m` (`0.6`), `Drip_Flow_Rate_LPH` (`4.0`), `Lateral_Spacing_m` (`1.5`).

*Action:* Exclude all 19 zero-variance columns from ML feature matrices and clustering (they appear to be system defaults rather than farm-specific measurements); display only as contextual metadata with an explicit "uniform/default value" badge.

---

## 3. Complete Feature Inventory (All 93 Columns)

### Group A — Farmer & Administrative Information (5 columns including `Date`)
| # | Column | Type | Non-Null | Null % | Unique | Range / Sample Values | Role & Governance |
|---|---|---|---|---|---|---|---|
| 0 | `Date` | Date (`DD-MM-YYYY`) | 45,865 | 0.00% | 490 | `2025-04-25` to `2026-08-27` | Temporal primary key |
| 85 | `Farmer_ID` | String (encoded) | 44,412 | 3.17% | 198 | `eVJ3-ZjRl-...` | Primary anonymized farmer key |
| 51 | `Farmer_Name` | String (**PII**) | 45,865 | 0.00% | 212 | `HUB - Kadam...`, `...Plot 2` | **PII — mask/RBAC; extract plot suffix only** |
| 87 | `Mobile_Number` | Numeric (**PII**) | 35,346 | 22.93% | 152 | 10-digit Indian mobile | **PII — strictly exclude from ML/public APIs** |
| 86 | `Sugar_Factory` | Categorical | 45,865 | 0.00% | 55 | `Baramati Agro Ltd...` | Catchment grouping / confounder |

### Group B — Weather & Microclimate Observations (19 columns)
| # | Column | Type | Non-Null | Null % | Unique | Min / Mean / Max | Role |
|---|---|---|---|---|---|---|---|
| 1 | `T_min` | Float (°C) | 43,130 | 5.96% | 2,410 | `2.60 / 19.35 / 41.56` | Predictor & confounder |
| 2 | `T_max` | Float (°C) | 43,130 | 5.96% | 2,211 | `9.44 / 32.44 / 49.98` | Predictor & confounder |
| 3 | `H_min` | Float (%) | 43,130 | 5.96% | 7,346 | `9.92 / 44.91 / 100.0` | Predictor & confounder |
| 4 | `H_max` | Float (%) | 43,130 | 5.96% | 4,963 | `22.12 / 87.36 / 100.0` | Predictor & confounder |
| 5 | `P_min` | Float (hPa) | 43,130 | 5.96% | 4,949 | `911.03 / 945.44 / 975.31` | Predictor |
| 6 | `P_max` | Float (hPa) | 43,130 | 5.96% | 5,042 | `914.24 / 949.77 / 979.67` | Predictor |
| 7 | `WS_min` | Float | 43,147 | 5.93% | 30 | `0.00 / 0.82 / 16.32` | Predictor |
| 8 | `WS_max` | Float | 43,147 | 5.93% | 112 | `0.00 / 15.96 / 78.72` | Predictor |
| 15 | `LW_min` | Float (0–100) | 42,922 | 6.42% | 75 | `0.00 / 0.23 / 100.0` | Leaf wetness min (pest risk) |
| 16 | `LW_max` | Float (0–100) | 42,922 | 6.42% | 99 | `0.00 / 4.87 / 100.0` | Leaf wetness max (fungal/pest) |
| 17 | `Lux_min` | Float | 42,636 | 7.04% | 178 | `0.00 / 77.00 / 120794` | Light intensity min |
| 18 | `Lux_max` | Float | 42,636 | 7.04% | 6,679 | `0.00 / 115518 / 120794` | Light intensity max (120,794 cap) |
| 19 | `Si_min` | Float (0–100) | 43,153 | 5.91% | 82 | `0.00 / 0.70 / 100.0` | Solar/signal min |
| 20 | `Si_max` | Float (0–100) | 43,153 | 5.91% | 31 | `0.00 / 97.81 / 100.0` | Solar/signal max |
| 21 | `Rainfall_mm` | Float (mm) | 45,865 | 0.00% | 316 | `0.00 / 2.11 / 170.70` | Key confounder & water balance |
| 22 | `Wind_direction` | Int/Float (1–16) | 43,945 | 4.19% | 16 | `1.0 / 9.10 / 16.0` | 16-sector wind direction |
| 23 | `VPD` | Float (kPa) | 43,130 | 5.96% | 7 | `0.0 / 1.23 / 6.0` (integer-rounded) | Vapor Pressure Deficit |
| 24 | `GDD` | Float | 43,130 | 5.96% | 32 | `0.0 / 15.90 / 32.0` (integer-rounded) | Growing Degree Days |
| 25 | `ET` | Float (mm) | 43,130 | 5.96% | 453 | `0.25 / 3.02 / 5.37` | Evapotranspiration |

### Group C — Soil Characteristics: IoT Sensors (6 columns) & Soil Lab (15 columns)
| # | Column | Type | Non-Null | Null % | Unique | Min / Mean / Max or Value | Role |
|---|---|---|---|---|---|---|---|
| 9 | `ST_min` | Float (°C) | 45,375 | 1.07% | 534 | `0.00 / 24.45 / 45.00` | IoT soil temp min (check `0.0` dropouts) |
| 10 | `ST_max` | Float (°C) | 45,375 | 1.07% | 596 | `0.00 / 26.25 / 57.10` | IoT soil temp max |
| 11 | `SM_min1` | Float (%) | 43,067 | 6.10% | 760 | `0.00 / 55.25 / 100.0` | Soil moisture depth-1 min |
| 12 | `SM_max1` | Float (%) | 43,067 | 6.10% | 780 | `0.00 / 61.43 / 100.0` | Soil moisture depth-1 max |
| 13 | `SM_min2` | Float (%) | 40,051 | 12.68% | 798 | `0.00 / 61.76 / 100.0` | Soil moisture depth-2 min |
| 14 | `SM_max2` | Float (%) | 40,051 | 12.68% | 801 | `0.00 / 66.73 / 100.0` | Soil moisture depth-2 max |
| 62 | `Soil_Type` | String | 45,865 | 0.00% | 1 | `Medium Deep Black Soil` | Constant metadata |
| 69 | `Soil_pH` | Float | 35,346 | 22.93% | 96 | `5.69 / 8.07 / 8.97` | Active soil confounder (146 farmers) |
| 70 | `Electrical_Conductivity_dS_m` | Empty | 0 | 100.00% | 0 | `—` | Empty — exclude |
| 71 | `Organic_Carbon_Percent` | Empty | 0 | 100.00% | 0 | `—` | Empty — exclude |
| 72 | `Available_Nitrogen_kg_ha` | Float | 35,346 | 22.93% | 59 | `50.18 / 145.94 / 282.20` | Active soil confounder (146 farmers) |
| 73 | `Available_Phosphorus_kg_ha` | Float | 35,346 | 22.93% | 55 | `8.78 / 32.25 / 40.00` | Active soil confounder (146 farmers) |
| 74 | `Available_Potassium_kg_ha` | Float | 35,346 | 22.93% | 128 | `232.0 / 525.85 / 700.0` | Active soil confounder (146 farmers) |
| 75–82 | `Available_Sodium_meq_100g`, `Free_Lime_CaCO3_Percent`, `Iron_ppm`, `Manganese_ppm`, `Zinc_ppm`, `Copper_ppm`, `Sulphur_ppm`, `Boron_ppm` | Float (constant) | 45,865 | 0.00% | 1 each | `1.2`, `8.5`, `4.2`, `6.5`, `0.85`, `1.1`, `12.5`, `0.45` | Constant defaults — exclude from ML |

### Group D — Irrigation Information (7 columns)
| # | Column | Type | Non-Null | Null % | Unique | Min / Mean / Max or Value | Role & Anomalies |
|---|---|---|---|---|---|---|---|
| 50 | `Irrigation_liters_per_acre` | Float | 8,567 | 81.32% | 2,874 | `4,055.2 / 496,646 / 4,218,657.6` | **Causal Treatment & monitoring**; extreme upper tail >1.6M L/ac requires audit |
| 63–68 | `Irrigation_Method`, `Drip_Efficiency`, `Emitter_Count`, `Emitter_Spacing_m`, `Drip_Flow_Rate_LPH`, `Lateral_Spacing_m` | Constant | 45,865 | 0.00% | 1 each | `Drip`, `90%`, `4000`, `0.6`, `4.0`, `1.5` | Constant specs — exclude from ML |

### Group E — Satellite Vegetation Indices (11 columns)
| # | Column | Non-Null | Null % | Unique | Min / Mean / Max | Physical Meaning |
|---|---|---|---|---|---|---|
| 26 | `NDVI` | 5,609 | 87.77% | 5,302 | `0.103 / 0.498 / 0.934` | Canopy greenness / vigor (**Primary Causal Outcome**) |
| 27 | `EVI` | 5,609 | 87.77% | 5,302 | `-0.0002 / 0.323 / 1.047` | Enhanced Vegetation Index (note slight >1.0 max) |
| 28 | `NDWI` | 5,609 | 87.77% | 5,257 | `-0.985 / -0.385 / 0.177` | Canopy/surface water index |
| 29 | `RECI` | 5,609 | 87.77% | 5,327 | `0.083 / 1.545 / 13.348` | Red-edge chlorophyll index |
| 30 | `NDRE` | 5,609 | 87.77% | 5,305 | `0.006 / 0.343 / 0.726` | Red-edge nitrogen/chlorophyll proxy |
| 31 | `NDMI` | 5,609 | 87.77% | 5,304 | `-0.180 / 0.185 / 0.510` | Canopy moisture index (**Irrigation Outcome**) |
| 32 | `LSWI` | 5,609 | 87.77% | 5,304 | `-0.268 / 0.157 / 0.498` | Land Surface Water Index |
| 33 | `SAVI` | 5,609 | 87.77% | 5,301 | `0.058 / 0.309 / 0.707` | Soil-Adjusted Vegetation Index |
| 34 | `MSI` | 5,609 | 87.77% | 5,304 | `0.322 / 1.314 / 4.172` | Moisture Stress Index (higher = drier) |
| 35 | `TGI` | 5,609 | 87.77% | 5,329 | `-5.678 / -1.381 / 1.362` | Triangular Greenness Index |
| 36 | `CIG` | 5,607 | 87.78% | 5,327 | `0.299 / 2.384 / 43.777` | Chlorophyll Index Green |

### Group F — Crop Growth, Planting & Yield (11 columns)
| # | Column | Type | Non-Null | Null % | Unique | Values / Range | Role |
|---|---|---|---|---|---|---|---|
| 52 | `Crop` | Constant | 45,865 | 0.00% | 1 | `Sugarcane` | Constant scope filter |
| 53 | `Crop_Variety` | Constant | 45,865 | 0.00% | 1 | `Co 86032` | Constant scope filter |
| 56 | `Planting_Material` | Categorical | 45,865 | 0.00% | 2 | `Single Eye Bud...` (45,718), `SUPERCANE NURSARY` (147) | Near-constant metadata |
| 58 | `Planting_Date` | Date | 45,865 | 0.00% | 91 | `30-11-2025`, `15-11-2025`, etc. | Cohort & stage reference |
| 59 | `Harvest_Date` | Constant | 45,865 | 0.00% | 1 | `27-12-2026` | Planned harvest date (constant) |
| 83 | `Day_After_Planting_DAP` | Numeric | 45,865 | 0.00% | 703 | `-251.0 / 168.57 / 451.0` | **2,485 pre-planting rows (`DAP < 0`)** |
| 84 | `Crop_Growth_Stage` | Categorical | 45,865 | 0.00% | 7 | `Grand Growth` (20,893), `Ripening & Maturity` (7,408), `Tillering` (5,231), `Grand Growth & Elongation` (5,185), `Tillering & Formative` (2,693), `Germination & Emergence` (2,641), `Germination` (1,814) | Requires synonym normalization (`Grand Growth` vs `Grand Growth & Elongation`, etc.) |
| 54 | `Initial Year Yield (Previous Year Yield)` | Empty | 0 | 100.00% | 0 | `—` | Empty — unusable |
| 55 | `Final Year Yield (Current Year Yield)` | Empty | 0 | 100.00% | 0 | `—` | Empty — unusable |
| 57 | `Target_Yield_MT_Acre` | Constant | 45,865 | 0.00% | 1 | `100.0` | Constant target — **DO NOT TRAIN ON** |

### Group G — Agricultural Input & Fertilizer Information (11 columns)
| # | Column | Type | Non-Null | Null % | Unique | Min / Mean / Max or Top Values | Role |
|---|---|---|---|---|---|---|---|
| 37 | `Activity Name` | Numeric code | 2,273 | 95.04% | 2 | `5` (mean 4.97), `1` | Event type code |
| 38 | `Input Type` | Multi-code string | 2,273 | 95.04% | 9 | `1` (1,319), `1;3` (575), `3` (138), `1;4` (101), `1;2` (68) | Semicolon-delimited codes |
| 39 | `Input Name` | Text list | 2,273 | 95.04% | 29 | `NPK 24:24:0; Humistar`, `Phosphoric Acid; Ammonium Sulphate` | Product names |
| 40 | `Input Qty` | Text list | 2,273 | 95.04% | 1,215 | `50 L; 200 gm`, `6 kg; 6 kg` | Mixed-unit strings |
| 41 | `N` | Float (kg) | 2,273 | 95.04% | 647 | `0.0 / 8.60 / 103.26` | Applied Nitrogen (**Causal Treatment**) |
| 42 | `P` | Float (kg) | 2,273 | 95.04% | 338 | `0.0 / 3.16 / 58.25` | Applied Phosphorus |
| 43 | `K` | Float (kg) | 2,273 | 95.04% | 336 | `0.0 / 4.11 / 199.69` | Applied Potassium |
| 44 | `S` | Float (kg) | 2,273 | 95.04% | 223 | `0.0 / 2.21 / 130.54` | Applied Sulphur |
| 45 | `Ca` | Float (kg) | 2,273 | 95.04% | 159 | `0.0 / 0.79 / 131.25` | Applied Calcium |
| 46 | `Mg` | Float (kg) | 2,273 | 95.04% | 81 | `0.0 / 0.10 / 6.99` | Applied Magnesium |
| 47 | `Fe` | Float (kg) | 2,273 | 95.04% | 67 | `0.0 / 0.18 / 2.33` | Applied Iron |

### Group H — Pest Information (2 columns)
| # | Column | Type | Non-Null | Null % | Unique | Distribution | Role & Critical Warning |
|---|---|---|---|---|---|---|---|
| 48 | `Pest_name` | Categorical | 4,588 | 90.00% | 28 | `SUGARCANE_MOSAIC_ALERT` (1,166), `PEST_SUGARCANE_WOOLLY_APHID_ALERT` (687), `PEST_SUGARCANE_MITE_ALERT` (475), `PEST_SUGARCANE_WHITEFLY_ALERT` (301), `PEST_SUGARCANE_PYRILLA_ALERT` (286), `SUGARCANE_YELLOW_LEAF_ALERT` (252), ..., plus **24 non-sugarcane guava/pomegranate/banana alerts** | **LEAKAGE RISK**: 1-to-1 maps to `Pest_Risk` |
| 49 | `Pest_Risk` | Categorical | 4,588 | 90.00% | 2 | `MODERATE_RISK` (4,336), `LOW_RISK` (252) | **ZERO `HIGH_RISK` rows**; 100% deterministic from `Pest_name` |

### Group I — Farm Area & Geographic Information (7 columns)
| # | Column | Type | Non-Null | Null % | Unique | Range / Top Values | Role & Governance |
|---|---|---|---|---|---|---|---|
| 60 | `Latitude` | Float (**PII**) | 45,865 | 0.00% | 199 | `16.2409` to `20.2547` | **PII — mask/jitter in UI & APIs** |
| 61 | `Longitude` | Float (**PII**) | 45,865 | 0.00% | 199 | `73.8265` to `77.5764` | **PII — mask/jitter in UI & APIs** |
| 88 | `Village` | Categorical | 1,085 | 97.63% | 3 | `HUB` (622), `kherade Vita` (316), `NISRALE` (147) | Too sparse for primary grouping |
| 89 | `Taluka` | Categorical | 45,865 | 0.00% | 20 | `Baramati` (8,011), `Pune` (7,890), `Dharashiv` (6,964), `Sangli` (4,079), `Kolhapur` (3,872) | Primary sub-district stratum |
| 90 | `District` | Categorical | 45,865 | 0.00% | 14 | `Pune` (15,901), `Dharashiv` (6,964), `Sangli` (5,394), `Kolhapur` (4,014) | Primary regional stratum |
| 91 | `Farm_Area_Acre` | Float | 45,865 | 0.00% | 78 | `0.25 / 1.57 / 7.77` | Farm/plot size confounder |
| 92 | `Elevation_m` | Float | 45,865 | 0.00% | 191 | `380.6 / 579.66 / 831.8` | Topographic confounder |

---

## 4. Duplicate & Entity Granularity Analysis

### 4.1 Exact Row Duplicates
- **Count:** `0` exact duplicate rows across all 93 columns.

### 4.2 Repeated `(Farmer_ID, Date)` Combinations (Non-Blank `Farmer_ID`)
- **Non-blank rows:** `44,412` across `198` distinct `Farmer_ID`s and `43,503` distinct `(Farmer_ID, Date)` pairs.
- **Repeated pairs:** `807` `(Farmer_ID, Date)` pairs (`705` pairs with 2 rows; `102` pairs with 3 rows), producing **`909` extra rows**.
- **Identical repeated pairs:** `0` (every repeated pair differs in substantive plot attributes).
- **Root Cause — 6 Multi-Plot Farmers:** All `807` repeated pairs belong to exactly **6 farmers** who maintain multiple distinct plots under the same `Farmer_ID`:
  1. `RmZt-dWth-OFJi-dHdG-NWpy-Nk4=` (`343` repeated dates) — `HUB - Pruthviraj Sahebrao Jachak` & `... Plot 2` (`Planting_Date` `01-09-2025` vs `14-10-2025`, `Farm_Area_Acre` `2.5` vs `3.6`, `Soil_pH` `8.65` vs `8.70`).
  2. `V3F6-Mk5z-WDI2-dUZv-OThX-eGg=` (`180` repeated dates) — `Hub - Khatmode Pandurang Chandrasen` & `... Plot 2`.
  3. `ZmE4-UlRQ-bVlI-cTlR-NXRY-MjY=` (`157` repeated dates) — `Manisha Khorate HUB` & `Manisha Khorate HUB Plot 2`.
  4. `Rnl4-V2pu-TnBi-VE5F-cUY0-Rlk=` (`102` repeated dates, up to 3 rows/day) — `HUB-Vijay Balwant Patil`, `... Plot 2`, `... Plot 4`.
  5. `ZXBL-U0Fo-c0xK-dHZw-MmZU-ZW0=` (`24` repeated dates) — `Hub- Dilip Ramchandra Salunke` & `..._Plot_2`.
  6. `TXlw-blRX-UEJR-V1BX-NjdN-clA=` (`1` repeated date) — `Hub- Vijaya Pramod Jadhav` & `..._Plot_2`.

### 4.3 Blank `Farmer_ID` Collision (`1,453` rows)
- Grouping naively by `(Farmer_ID, Date)` collapses `1,453` blank-`Farmer_ID` rows into `322` artificial `("", Date)` multi-row collisions (up to 7 rows/day).
- These `1,453` rows represent **7 distinct `Farmer_Name` entities** all sharing placeholder coordinates `17.5230, 74.0939`:
  - `Satki - Hub Ws` (`373` rows; **0 NDVI**, **0 Pest_Risk** — **likely a Hub Weather Station, NOT a farmer plot**).
  - `HUB - Babaso Balu Umaje` (`321` rows, 45 NDVI, 49 pest alerts).
  - `Hub - Babaso Raghunath Salgar` (`243` rows, 36 NDVI, 55 pest alerts).
  - `HUB - 1` (`147` rows, 16 NDVI, 23 pest alerts).
  - `RAJKUMAR HINDURAO GHORPADE` (`147` rows, 19 NDVI, 14 pest alerts).
  - `HUB - Bade Arun Baba` (`127` rows, 15 NDVI, 0 pest alerts).
  - `Hub - Bhagvat Hanumant Dubal` (`95` rows, 10 NDVI, 11 pest alerts).

### 4.4 Phase 1 Resolution Strategy
1. Construct a deterministic **`plot_id`** (e.g., `hash(Farmer_ID + normalized_plot_label)` for non-blank `Farmer_ID`, and synthetic quarantined IDs for the 6 unnamed-ID farmer plots).
2. Flag and separate `Satki - Hub Ws` (`is_weather_station = True`) so weather station records are excluded from farmer counts and clustering.
3. Enforce uniqueness on `(plot_id, Date)` in the curated PostgreSQL/Parquet analytical store.
