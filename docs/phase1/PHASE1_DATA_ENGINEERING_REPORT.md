# Phase 1 — Data Engineering & Preprocessing Report

**Status:** Completed & Validated  
**Pipeline Entrypoint:** `python -m ml.data.preprocess`  
**Raw Source (Unmodified):** `data/raw/HUB_FARMERS_DAILY_DATA.csv`

---

## 1. Executed Preprocessing Transformations

1. **Canonical Entity & Granularity Resolution (`ml/data/transforms.py`)**:
   - Constructed deterministic `plot_id` (`{farmer_id}__{plot_slug}`) using `Farmer_ID` + plot suffix parsed from `Farmer_Name`.
   - Quarantined the 1,453 blank-`Farmer_ID` rows into 6 synthetic farm plots (`SYNTH_BLANK_<hash>`) and 1 dedicated weather station (`STATION_<hash>` for `"Satki - Hub Ws"`), isolating weather station telemetry (`373` rows) from farm plot analytics (`45,492` rows).
   - Achieved **0 duplicate `(plot_id, date)` collisions** across all **45,865** raw rows.
2. **Strict PII Isolation (`ml/data/loader.py`)**:
   - Excluded `Farmer_Name`, `Mobile_Number`, `Latitude`, and `Longitude` from all analytical outputs (`curated_plot_daily`, `dim_farmers`, `dim_plots`).
   - Replaced raw coordinates with coarse `0.1°` grid coordinates (`geo_grid_lat`, `geo_grid_lon`, ~11 km resolution) and isolated raw/masked PII into `data/processed/farmer_pii_lookup.csv` (gitignored).
   - Enforced `assert_no_pii_columns()` in curated loaders.
3. **Temporal & Phenological Standardization**:
   - Parsed `Date`, `Planting_Date` (`DD-MM-YYYY` -> ISO `YYYY-MM-DD`), and `Day_After_Planting_DAP`, flagging pre-planting rows (`is_pre_planting` for `DAP < 0`).
   - Normalized 7 `Crop_Growth_Stage` variants into 4 canonical stages (`Germination`, `Tillering`, `Grand Growth`, `Ripening & Maturity`).
4. **Sensor, Irrigation, Vegetation & Pest Quality Flags (Zero Fabrication)**:
   - `sensor_st_zero_flag`: **37** rows with `ST_min == 0` or `ST_max == 0` (`st_min_clean` / `st_max_clean` set to null; raw values preserved).
   - `sensor_sm1_zero_flag`: **258** rows where `SM_min1 == 0` while `SM_max1 > 10`.
   - `irrigation_outlier_flag`: **226** rows exceeding `1,500,000` L/acre (`irrigation_liters_per_acre_winsorized` capped at threshold alongside raw observed value).
   - `vegetation_range_flag`: **1** row with `EVI > 1.0`.
   - `pest_is_non_sugarcane` / `pest_valid_sugarcane_alert`: Identified **32** non-sugarcane fruit-crop alert rows (Guava/Pomegranate/Banana) and **4,556** valid sugarcane alerts (`32 + 4,556 = 4,588`), plus normalized `pest_family`.
   - Excluded **4** empty columns and **19** zero-variance columns from ML analytical schemas (`ml/data/schema.py`).
5. **Leakage-Free Feature & Causal Alignment Primitives (`ml/data/features.py`)**:
   - Implemented strictly backward-looking rolling window features (`build_lagged_plot_features`) and satellite-pass pre/post window alignment (`align_pre_post_satellite_window`) ready for Phases 2–4.

---

## 2. Verified Curated Output Summary (`data/processed/phase1_quality_report.json`)

| Metric | Verified Value |
|---|---|
| `raw_rows_read` | **45,865** |
| `farm_plot_daily_rows` + `weather_station_rows` | **45,492** + **373** = **45,865** |
| `unique_plot_date_pairs` | **45,865** (`0` collisions) |
| `distinct_farmers_total` | **204** (**198** original IDs + **6** quarantined blank-ID farm plots) |
| `distinct_farm_plots` | **211** (**6** multi-plot farmers) |
| `date_min` to `date_max` | **2025-04-25** to **2026-08-27** |
| `soil_lab_available_farmers` / `missing` | **151** / **53** |
| `satellite_observed_rows` | **5,609** |
| `parquet_exported` | **true** (`curated_plot_daily.parquet`, `dim_farmers.parquet`, `dim_plots.parquet`, `weather_station_daily.parquet`) |
