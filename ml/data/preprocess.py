"""Phase 1: Data Engineering & Preprocessing Pipeline for AgriIntel.

Reads the immutable raw CSV (`data/raw/HUB_FARMERS_DAILY_DATA.csv`), applies
deterministic entity resolution, PII separation, temporal parsing, crop stage
normalization, sensor/irrigation outlier flagging, and writes curated outputs
without ever modifying the raw source or fabricating missing values.

Outputs written to `config.processed_dir`:
- `curated_plot_daily.csv.gz` (farm plot-days; excludes weather station)
- `weather_station_daily.csv.gz` (quarantined weather station observations)
- `dim_farmers.csv` & `dim_farmers.json` (farmer-level summary, PII-free)
- `dim_plots.csv` & `dim_plots.json` (plot-level master metadata, PII-free)
- `farmer_pii_lookup.csv` (restricted PII mapping; excluded from ML features)
- `phase1_quality_report.json` (row conservation, flags, schema metadata)
- Optional `.parquet` exports when `pandas` & `pyarrow` are permitted by OS policy.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ml.config import MLConfig
from ml.data.schema import (
    CONSTANT_COLUMNS,
    EMPTY_COLUMNS,
    NUTRIENT_INPUT_COLUMNS,
    PII_COLUMNS,
    SOIL_LAB_ACTIVE_COLUMNS,
    SOIL_SENSOR_COLUMNS,
    VEGETATION_INDEX_COLUMNS,
    WEATHER_NUMERIC_COLUMNS,
)
from ml.data.transforms import (
    classify_pest_alert,
    clean_str,
    coarse_geo,
    mask_mobile_number,
    normalize_growth_stage,
    parse_ddmmyyyy,
    parse_float,
    resolve_entity_identity,
)

# Output column order for curated_plot_daily (strictly PII-free, empty/constant excluded)
CURATED_DAILY_COLUMNS: list[str] = [
    "plot_id",
    "farmer_id",
    "plot_label",
    "date",
    "planting_date",
    "day_after_planting_dap",
    "is_pre_planting",
    "crop_growth_stage_raw",
    "canonical_growth_stage",
    "is_blank_farmer_id",
    "is_weather_station",
    "district",
    "taluka",
    "village",
    "sugar_factory",
    "farm_area_acre",
    "elevation_m",
    "geo_grid_lat",
    "geo_grid_lon",
    "planting_material",
    # Weather & Microclimate
    "t_min",
    "t_max",
    "h_min",
    "h_max",
    "p_min",
    "p_max",
    "ws_min",
    "ws_max",
    "lw_min",
    "lw_max",
    "lux_min",
    "lux_max",
    "si_min",
    "si_max",
    "rainfall_mm",
    "wind_direction",
    "vpd",
    "gdd",
    "et",
    # Soil Sensors (raw & cleaned) + Flags
    "st_min",
    "st_max",
    "st_min_clean",
    "st_max_clean",
    "sensor_st_zero_flag",
    "sm_min1",
    "sm_max1",
    "sm_min2",
    "sm_max2",
    "sensor_sm1_zero_flag",
    # Soil Lab (active only) + Flag
    "soil_lab_available",
    "soil_ph",
    "available_nitrogen_kg_ha",
    "available_phosphorus_kg_ha",
    "available_potassium_kg_ha",
    # Satellite Vegetation Indices + Flags
    "satellite_observed_flag",
    "vegetation_range_flag",
    "ndvi",
    "evi",
    "ndwi",
    "reci",
    "ndre",
    "ndmi",
    "lswi",
    "savi",
    "msi",
    "tgi",
    "cig",
    # Irrigation & Inputs
    "irrigation_event_flag",
    "irrigation_liters_per_acre",
    "irrigation_liters_per_acre_winsorized",
    "irrigation_outlier_flag",
    "fertilizer_event_flag",
    "activity_name",
    "input_type",
    "input_name",
    "input_qty",
    "n_applied_kg",
    "p_applied_kg",
    "k_applied_kg",
    "s_applied_kg",
    "ca_applied_kg",
    "mg_applied_kg",
    "fe_applied_kg",
    # Pest Alerts (raw preserved + audited flags)
    "pest_alert_logged",
    "pest_is_non_sugarcane",
    "pest_valid_sugarcane_alert",
    "pest_family",
    "pest_name_raw",
    "pest_risk_raw",
]


@dataclass
class Phase1Summary:
    raw_rows_read: int
    farm_plot_daily_rows: int
    weather_station_rows: int
    unique_plot_date_pairs: int
    duplicate_plot_date_collisions: int
    distinct_farmers_total: int
    distinct_farmers_original_id: int
    distinct_farmers_quarantined_blank_id: int
    distinct_farm_plots: int
    multi_plot_farmer_count: int
    date_min: str
    date_max: str
    sensor_st_zero_flagged: int
    sensor_sm1_zero_flagged: int
    irrigation_outlier_flagged: int
    vegetation_range_flagged: int
    non_sugarcane_pest_flagged: int
    valid_sugarcane_pest_alerts: int
    satellite_observed_rows: int
    soil_lab_available_farmers: int
    soil_lab_missing_farmers: int
    parquet_exported: bool


def _fmt_csv_val(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "1" if val else "0"
    return str(val)


def _process_raw_row(
    raw: dict[str, str],
    irrigation_outlier_threshold: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Transform a single raw CSV row into (curated_record, pii_record)."""
    identity = resolve_entity_identity(raw.get("Farmer_ID"), raw.get("Farmer_Name"))

    obs_date = parse_ddmmyyyy(raw.get("Date"))
    if obs_date is None:
        raise ValueError("Encountered row with missing Date.")
    planting_date = parse_ddmmyyyy(raw.get("Planting_Date"))
    dap = parse_float(raw.get("Day_After_Planting_DAP"), round_digits=2)
    is_pre_planting = bool(dap is not None and dap < 0)

    raw_stage = clean_str(raw.get("Crop_Growth_Stage"))
    canonical_stage = normalize_growth_stage(raw_stage)

    lat = parse_float(raw.get("Latitude"))
    lon = parse_float(raw.get("Longitude"))
    grid_lat, grid_lon = coarse_geo(lat, lon)

    # Weather & Soil sensors
    st_min = parse_float(raw.get("ST_min"), round_digits=4)
    st_max = parse_float(raw.get("ST_max"), round_digits=4)
    st_zero_flag = (st_min == 0.0) or (st_max == 0.0)
    st_min_clean = None if st_zero_flag else st_min
    st_max_clean = None if st_zero_flag else st_max

    sm_min1 = parse_float(raw.get("SM_min1"), round_digits=4)
    sm_max1 = parse_float(raw.get("SM_max1"), round_digits=4)
    sm_min2 = parse_float(raw.get("SM_min2"), round_digits=4)
    sm_max2 = parse_float(raw.get("SM_max2"), round_digits=4)
    sm1_zero_flag = bool(
        sm_min1 == 0.0 and sm_max1 is not None and sm_max1 > 10.0
    )

    # Soil lab
    soil_ph = parse_float(raw.get("Soil_pH"), round_digits=4)
    avail_n = parse_float(raw.get("Available_Nitrogen_kg_ha"), round_digits=4)
    avail_p = parse_float(raw.get("Available_Phosphorus_kg_ha"), round_digits=4)
    avail_k = parse_float(raw.get("Available_Potassium_kg_ha"), round_digits=4)
    soil_lab_available = any(
        v is not None for v in (soil_ph, avail_n, avail_p, avail_k)
    )

    # Vegetation indices
    ndvi = parse_float(raw.get("NDVI"), round_digits=6)
    evi = parse_float(raw.get("EVI"), round_digits=6)
    satellite_observed = ndvi is not None
    vegetation_range_flag = bool(
        (ndvi is not None and not (-1.0 <= ndvi <= 1.0))
        or (evi is not None and not (-1.0 <= evi <= 1.0))
    )

    # Irrigation
    irrig = parse_float(raw.get("Irrigation_liters_per_acre"), round_digits=2)
    irrig_event = irrig is not None
    irrig_outlier = bool(irrig is not None and irrig > irrigation_outlier_threshold)
    irrig_winsorized = (
        min(irrig, irrigation_outlier_threshold) if irrig is not None else None
    )

    # Nutrients
    n_app = parse_float(raw.get("N"), round_digits=4)
    p_app = parse_float(raw.get("P"), round_digits=4)
    k_app = parse_float(raw.get("K"), round_digits=4)
    s_app = parse_float(raw.get("S"), round_digits=4)
    ca_app = parse_float(raw.get("Ca"), round_digits=4)
    mg_app = parse_float(raw.get("Mg"), round_digits=4)
    fe_app = parse_float(raw.get("Fe"), round_digits=4)
    input_name = clean_str(raw.get("Input Name"))
    fert_event = any(
        v is not None for v in (n_app, p_app, k_app, s_app, ca_app, mg_app, fe_app)
    ) or (input_name is not None)

    # Pest audit
    pest_info = classify_pest_alert(raw.get("Pest_name"), raw.get("Pest_Risk"))

    curated = {
        "plot_id": identity["plot_id"],
        "farmer_id": identity["farmer_id"],
        "plot_label": identity["plot_label"],
        "date": obs_date.isoformat(),
        "planting_date": planting_date.isoformat() if planting_date else None,
        "day_after_planting_dap": dap,
        "is_pre_planting": is_pre_planting,
        "crop_growth_stage_raw": raw_stage,
        "canonical_growth_stage": canonical_stage,
        "is_blank_farmer_id": identity["is_blank_farmer_id"],
        "is_weather_station": identity["is_weather_station"],
        "district": clean_str(raw.get("District")),
        "taluka": clean_str(raw.get("Taluka")),
        "village": clean_str(raw.get("Village")),
        "sugar_factory": clean_str(raw.get("Sugar_Factory")),
        "farm_area_acre": parse_float(raw.get("Farm_Area_Acre"), round_digits=4),
        "elevation_m": parse_float(raw.get("Elevation_m"), round_digits=2),
        "geo_grid_lat": grid_lat,
        "geo_grid_lon": grid_lon,
        "planting_material": clean_str(raw.get("Planting_Material")),
        # Weather
        "t_min": parse_float(raw.get("T_min"), round_digits=4),
        "t_max": parse_float(raw.get("T_max"), round_digits=4),
        "h_min": parse_float(raw.get("H_min"), round_digits=4),
        "h_max": parse_float(raw.get("H_max"), round_digits=4),
        "p_min": parse_float(raw.get("P_min"), round_digits=4),
        "p_max": parse_float(raw.get("P_max"), round_digits=4),
        "ws_min": parse_float(raw.get("WS_min"), round_digits=4),
        "ws_max": parse_float(raw.get("WS_max"), round_digits=4),
        "lw_min": parse_float(raw.get("LW_min"), round_digits=4),
        "lw_max": parse_float(raw.get("LW_max"), round_digits=4),
        "lux_min": parse_float(raw.get("Lux_min"), round_digits=4),
        "lux_max": parse_float(raw.get("Lux_max"), round_digits=4),
        "si_min": parse_float(raw.get("Si_min"), round_digits=4),
        "si_max": parse_float(raw.get("Si_max"), round_digits=4),
        "rainfall_mm": parse_float(raw.get("Rainfall_mm"), round_digits=4),
        "wind_direction": parse_float(raw.get("Wind_direction"), round_digits=2),
        "vpd": parse_float(raw.get("VPD"), round_digits=4),
        "gdd": parse_float(raw.get("GDD"), round_digits=4),
        "et": parse_float(raw.get("ET"), round_digits=4),
        # Soil sensors
        "st_min": st_min,
        "st_max": st_max,
        "st_min_clean": st_min_clean,
        "st_max_clean": st_max_clean,
        "sensor_st_zero_flag": st_zero_flag,
        "sm_min1": sm_min1,
        "sm_max1": sm_max1,
        "sm_min2": sm_min2,
        "sm_max2": sm_max2,
        "sensor_sm1_zero_flag": sm1_zero_flag,
        # Soil lab
        "soil_lab_available": soil_lab_available,
        "soil_ph": soil_ph,
        "available_nitrogen_kg_ha": avail_n,
        "available_phosphorus_kg_ha": avail_p,
        "available_potassium_kg_ha": avail_k,
        # Vegetation
        "satellite_observed_flag": satellite_observed,
        "vegetation_range_flag": vegetation_range_flag,
        "ndvi": ndvi,
        "evi": evi,
        "ndwi": parse_float(raw.get("NDWI"), round_digits=6),
        "reci": parse_float(raw.get("RECI"), round_digits=6),
        "ndre": parse_float(raw.get("NDRE"), round_digits=6),
        "ndmi": parse_float(raw.get("NDMI"), round_digits=6),
        "lswi": parse_float(raw.get("LSWI"), round_digits=6),
        "savi": parse_float(raw.get("SAVI"), round_digits=6),
        "msi": parse_float(raw.get("MSI"), round_digits=6),
        "tgi": parse_float(raw.get("TGI"), round_digits=6),
        "cig": parse_float(raw.get("CIG"), round_digits=6),
        # Irrigation & inputs
        "irrigation_event_flag": irrig_event,
        "irrigation_liters_per_acre": irrig,
        "irrigation_liters_per_acre_winsorized": irrig_winsorized,
        "irrigation_outlier_flag": irrig_outlier,
        "fertilizer_event_flag": fert_event,
        "activity_name": clean_str(raw.get("Activity Name")),
        "input_type": clean_str(raw.get("Input Type")),
        "input_name": input_name,
        "input_qty": clean_str(raw.get("Input Qty")),
        "n_applied_kg": n_app,
        "p_applied_kg": p_app,
        "k_applied_kg": k_app,
        "s_applied_kg": s_app,
        "ca_applied_kg": ca_app,
        "mg_applied_kg": mg_app,
        "fe_applied_kg": fe_app,
        # Pest
        "pest_alert_logged": pest_info["pest_alert_logged"],
        "pest_is_non_sugarcane": pest_info["pest_is_non_sugarcane"],
        "pest_valid_sugarcane_alert": pest_info["pest_valid_sugarcane_alert"],
        "pest_family": pest_info["pest_family"],
        "pest_name_raw": clean_str(raw.get("Pest_name")),
        "pest_risk_raw": clean_str(raw.get("Pest_Risk")),
    }

    pii = {
        "plot_id": identity["plot_id"],
        "farmer_id": identity["farmer_id"],
        "plot_label": identity["plot_label"],
        "is_blank_farmer_id": identity["is_blank_farmer_id"],
        "is_weather_station": identity["is_weather_station"],
        "raw_farmer_id": clean_str(raw.get("Farmer_ID")),
        "farmer_name": clean_str(raw.get("Farmer_Name")),
        "mobile_number_masked": mask_mobile_number(raw.get("Mobile_Number")),
        "mobile_number_raw": clean_str(raw.get("Mobile_Number")),
        "latitude_raw": lat,
        "longitude_raw": lon,
    }
    return curated, pii


def _write_csv_gz(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_fmt_csv_val(row.get(c)) for c in columns])


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_fmt_csv_val(row.get(c)) for c in columns])


def _try_export_parquet(processed_dir: Path) -> bool:
    """Export Parquet mirrors when pandas+pyarrow are permitted by the runtime."""
    try:
        import pandas as pd  # type: ignore
        import pyarrow  # noqa: F401
    except (ImportError, OSError):
        return False

    for gz_name, pq_name in (
        ("curated_plot_daily.csv.gz", "curated_plot_daily.parquet"),
        ("weather_station_daily.csv.gz", "weather_station_daily.parquet"),
    ):
        src = processed_dir / gz_name
        if src.exists():
            df = pd.read_csv(src, compression="gzip", low_memory=False)
            df.to_parquet(processed_dir / pq_name, index=False)

    for csv_name, pq_name in (
        ("dim_farmers.csv", "dim_farmers.parquet"),
        ("dim_plots.csv", "dim_plots.parquet"),
    ):
        src = processed_dir / csv_name
        if src.exists():
            df = pd.read_csv(src, low_memory=False)
            df.to_parquet(processed_dir / pq_name, index=False)
    return True


def run_phase1_pipeline(config: MLConfig | None = None) -> Phase1Summary:
    """Execute full Phase 1 preprocessing pipeline and write curated artifacts."""
    cfg = config or MLConfig.from_env()
    cfg.ensure_output_dirs()

    farm_rows: list[dict[str, Any]] = []
    station_rows: list[dict[str, Any]] = []
    pii_by_plot: dict[str, dict[str, Any]] = {}
    seen_plot_dates: set[tuple[str, str]] = set()
    collisions = 0
    raw_count = 0

    with cfg.raw_csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            raw_count += 1
            curated, pii = _process_raw_row(
                raw, cfg.irrigation_outlier_threshold_l_per_acre
            )
            key = (curated["plot_id"], curated["date"])
            if key in seen_plot_dates:
                collisions += 1
            seen_plot_dates.add(key)

            if curated["plot_id"] not in pii_by_plot:
                pii_by_plot[curated["plot_id"]] = pii

            if curated["is_weather_station"]:
                station_rows.append(curated)
            else:
                farm_rows.append(curated)

    # Sort canonically by (plot_id, date)
    farm_rows.sort(key=lambda r: (r["plot_id"], r["date"]))
    station_rows.sort(key=lambda r: (r["plot_id"], r["date"]))

    # Build dim_plots & dim_farmers from farm_rows (excluding weather station)
    by_plot: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_farmer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in farm_rows:
        by_plot[r["plot_id"]].append(r)
        by_farmer[r["farmer_id"]].append(r)

    dim_plots: list[dict[str, Any]] = []
    for pid, grp in sorted(by_plot.items()):
        first = grp[0]
        ndvi_vals = [r["ndvi"] for r in grp if r["ndvi"] is not None]
        dim_plots.append({
            "plot_id": pid,
            "farmer_id": first["farmer_id"],
            "plot_label": first["plot_label"],
            "is_blank_farmer_id": first["is_blank_farmer_id"],
            "district": first["district"],
            "taluka": first["taluka"],
            "village": next((r["village"] for r in grp if r["village"]), None),
            "sugar_factory": first["sugar_factory"],
            "farm_area_acre": first["farm_area_acre"],
            "elevation_m": first["elevation_m"],
            "geo_grid_lat": first["geo_grid_lat"],
            "geo_grid_lon": first["geo_grid_lon"],
            "planting_date": first["planting_date"],
            "planting_material": first["planting_material"],
            "soil_lab_available": any(r["soil_lab_available"] for r in grp),
            "soil_ph": next((r["soil_ph"] for r in grp if r["soil_ph"] is not None), None),
            "available_nitrogen_kg_ha": next(
                (r["available_nitrogen_kg_ha"] for r in grp if r["available_nitrogen_kg_ha"] is not None),
                None,
            ),
            "available_phosphorus_kg_ha": next(
                (r["available_phosphorus_kg_ha"] for r in grp if r["available_phosphorus_kg_ha"] is not None),
                None,
            ),
            "available_potassium_kg_ha": next(
                (r["available_potassium_kg_ha"] for r in grp if r["available_potassium_kg_ha"] is not None),
                None,
            ),
            "observation_count": len(grp),
            "date_min": grp[0]["date"],
            "date_max": grp[-1]["date"],
            "satellite_obs_count": len(ndvi_vals),
            "mean_observed_ndvi": round(sum(ndvi_vals) / len(ndvi_vals), 4) if ndvi_vals else None,
            "irrigation_event_count": sum(r["irrigation_event_flag"] for r in grp),
            "fertilizer_event_count": sum(r["fertilizer_event_flag"] for r in grp),
            "valid_sugarcane_pest_alert_count": sum(r["pest_valid_sugarcane_alert"] for r in grp),
        })

    dim_farmers: list[dict[str, Any]] = []
    multi_plot_farmers = 0
    soil_avail_farmers = 0
    soil_missing_farmers = 0
    orig_id_farmers = 0
    blank_id_farmers = 0

    for fid, grp in sorted(by_farmer.items()):
        plots_for_farmer = sorted({r["plot_id"] for r in grp})
        if len(plots_for_farmer) > 1:
            multi_plot_farmers += 1
        is_blank = grp[0]["is_blank_farmer_id"]
        if is_blank:
            blank_id_farmers += 1
        else:
            orig_id_farmers += 1

        has_soil = any(r["soil_lab_available"] for r in grp)
        if has_soil:
            soil_avail_farmers += 1
        else:
            soil_missing_farmers += 1

        ndvi_vals = [r["ndvi"] for r in grp if r["ndvi"] is not None]
        # Total unique farm area across plots (latest area per plot)
        plot_areas = {}
        for r in grp:
            if r["farm_area_acre"] is not None:
                plot_areas[r["plot_id"]] = r["farm_area_acre"]

        dim_farmers.append({
            "farmer_id": fid,
            "is_blank_farmer_id": is_blank,
            "plot_count": len(plots_for_farmer),
            "district": grp[0]["district"],
            "taluka": grp[0]["taluka"],
            "sugar_factory": grp[0]["sugar_factory"],
            "total_farm_area_acre": round(sum(plot_areas.values()), 4) if plot_areas else None,
            "elevation_m": grp[0]["elevation_m"],
            "geo_grid_lat": grp[0]["geo_grid_lat"],
            "geo_grid_lon": grp[0]["geo_grid_lon"],
            "soil_lab_available": has_soil,
            "observation_count": len(grp),
            "date_min": min(r["date"] for r in grp),
            "date_max": max(r["date"] for r in grp),
            "satellite_obs_count": len(ndvi_vals),
            "mean_observed_ndvi": round(sum(ndvi_vals) / len(ndvi_vals), 4) if ndvi_vals else None,
            "irrigation_event_count": sum(r["irrigation_event_flag"] for r in grp),
            "fertilizer_event_count": sum(r["fertilizer_event_flag"] for r in grp),
            "valid_sugarcane_pest_alert_count": sum(r["pest_valid_sugarcane_alert"] for r in grp),
        })

    # Write curated files
    _write_csv_gz(cfg.processed_dir / "curated_plot_daily.csv.gz", CURATED_DAILY_COLUMNS, farm_rows)
    _write_csv_gz(cfg.processed_dir / "weather_station_daily.csv.gz", CURATED_DAILY_COLUMNS, station_rows)

    plot_cols = list(dim_plots[0].keys()) if dim_plots else []
    farmer_cols = list(dim_farmers[0].keys()) if dim_farmers else []
    _write_csv(cfg.processed_dir / "dim_plots.csv", plot_cols, dim_plots)
    _write_csv(cfg.processed_dir / "dim_farmers.csv", farmer_cols, dim_farmers)
    (cfg.processed_dir / "dim_plots.json").write_text(json.dumps(dim_plots, indent=2), encoding="utf-8")
    (cfg.processed_dir / "dim_farmers.json").write_text(json.dumps(dim_farmers, indent=2), encoding="utf-8")

    # Write isolated PII lookup
    pii_rows = sorted(pii_by_plot.values(), key=lambda r: r["plot_id"])
    pii_cols = list(pii_rows[0].keys()) if pii_rows else []
    _write_csv(cfg.processed_dir / "farmer_pii_lookup.csv", pii_cols, pii_rows)

    parquet_exported = _try_export_parquet(cfg.processed_dir)

    all_dates = [r["date"] for r in farm_rows + station_rows]
    summary = Phase1Summary(
        raw_rows_read=raw_count,
        farm_plot_daily_rows=len(farm_rows),
        weather_station_rows=len(station_rows),
        unique_plot_date_pairs=len(seen_plot_dates),
        duplicate_plot_date_collisions=collisions,
        distinct_farmers_total=len(dim_farmers),
        distinct_farmers_original_id=orig_id_farmers,
        distinct_farmers_quarantined_blank_id=blank_id_farmers,
        distinct_farm_plots=len(dim_plots),
        multi_plot_farmer_count=multi_plot_farmers,
        date_min=min(all_dates) if all_dates else "",
        date_max=max(all_dates) if all_dates else "",
        sensor_st_zero_flagged=sum(r["sensor_st_zero_flag"] for r in farm_rows),
        sensor_sm1_zero_flagged=sum(r["sensor_sm1_zero_flag"] for r in farm_rows),
        irrigation_outlier_flagged=sum(r["irrigation_outlier_flag"] for r in farm_rows),
        vegetation_range_flagged=sum(r["vegetation_range_flag"] for r in farm_rows),
        non_sugarcane_pest_flagged=sum(r["pest_is_non_sugarcane"] for r in farm_rows),
        valid_sugarcane_pest_alerts=sum(r["pest_valid_sugarcane_alert"] for r in farm_rows),
        satellite_observed_rows=sum(r["satellite_observed_flag"] for r in farm_rows),
        soil_lab_available_farmers=soil_avail_farmers,
        soil_lab_missing_farmers=soil_missing_farmers,
        parquet_exported=parquet_exported,
    )

    quality_report = {
        "summary": asdict(summary),
        "excluded_columns": {
            "empty_columns": list(EMPTY_COLUMNS),
            "constant_columns": list(CONSTANT_COLUMNS),
            "pii_columns_isolated": list(PII_COLUMNS),
        },
        "active_feature_groups": {
            "weather_numeric": list(WEATHER_NUMERIC_COLUMNS),
            "soil_sensor": list(SOIL_SENSOR_COLUMNS),
            "soil_lab_active": list(SOIL_LAB_ACTIVE_COLUMNS),
            "vegetation_indices": list(VEGETATION_INDEX_COLUMNS),
            "nutrient_inputs": list(NUTRIENT_INPUT_COLUMNS),
        },
    }
    (cfg.processed_dir / "phase1_quality_report.json").write_text(
        json.dumps(quality_report, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    result = run_phase1_pipeline()
    print(json.dumps(asdict(result), indent=2))
