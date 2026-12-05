"""Unit and data-integrity tests for Phase 1 preprocessing."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from ml.config import MLConfig
from ml.data.loader import FORBIDDEN_PII_FIELDS, assert_no_pii_columns
from ml.data.preprocess import run_phase1_pipeline
from ml.data.transforms import (
    classify_pest_alert,
    coarse_geo,
    mask_mobile_number,
    normalize_growth_stage,
    parse_ddmmyyyy,
    resolve_entity_identity,
)


def test_resolve_entity_identity_multi_plot_and_blank() -> None:
    p1 = resolve_entity_identity("ABC-123", "Manisha Khorate HUB")
    p2 = resolve_entity_identity("ABC-123", "Manisha Khorate HUB Plot 2")
    p3 = resolve_entity_identity("ABC-123", "Hub- Vijaya_Plot_4")

    assert p1["farmer_id"] == "ABC-123"
    assert p1["plot_id"] == "ABC-123__plot_1"
    assert p2["plot_id"] == "ABC-123__plot_2"
    assert p3["plot_id"] == "ABC-123__plot_4"
    assert p1["is_blank_farmer_id"] is False
    assert p1["is_weather_station"] is False

    station = resolve_entity_identity("", "Satki - Hub Ws")
    assert station["is_blank_farmer_id"] is True
    assert station["is_weather_station"] is True
    assert station["farmer_id"].startswith("STATION_")

    anon_plot = resolve_entity_identity("", "HUB - 1")
    assert anon_plot["is_blank_farmer_id"] is True
    assert anon_plot["is_weather_station"] is False
    assert anon_plot["farmer_id"].startswith("SYNTH_BLANK_")


def test_parse_ddmmyyyy_and_stage_normalization() -> None:
    d = parse_ddmmyyyy("17-01-2026")
    assert d is not None and d.isoformat() == "2026-01-17"
    assert parse_ddmmyyyy("") is None
    with pytest.raises(ValueError):
        parse_ddmmyyyy("not-a-date")

    assert normalize_growth_stage("Germination & Emergence") == "Germination"
    assert normalize_growth_stage("Tillering & Formative") == "Tillering"
    assert normalize_growth_stage("Grand Growth & Elongation") == "Grand Growth"
    assert normalize_growth_stage("Ripening & Maturity") == "Ripening & Maturity"


def test_classify_pest_alert_and_non_sugarcane_flag() -> None:
    empty = classify_pest_alert("", "")
    assert empty["pest_alert_logged"] == 0
    assert empty["pest_valid_sugarcane_alert"] == 0

    guava = classify_pest_alert("GUAVA_ANTHRACNOSE_ALERT", "MODERATE_RISK")
    assert guava["pest_alert_logged"] == 1
    assert guava["pest_is_non_sugarcane"] == 1
    assert guava["pest_valid_sugarcane_alert"] == 0

    mosaic = classify_pest_alert("SUGARCANE_MOSAIC_ALERT", "MODERATE_RISK")
    assert mosaic["pest_alert_logged"] == 1
    assert mosaic["pest_is_non_sugarcane"] == 0
    assert mosaic["pest_valid_sugarcane_alert"] == 1
    assert mosaic["pest_family"] == "Mosaic"


def test_pii_helpers_and_guard() -> None:
    assert mask_mobile_number("9876543210") == "********10"
    assert coarse_geo(18.62618, 75.20467) == (18.6, 75.2)
    with pytest.raises(ValueError):
        assert_no_pii_columns(["plot_id", "Mobile_Number"])
    assert_no_pii_columns(["plot_id", "farmer_id", "ndvi"])


def test_end_to_end_pipeline_on_synthetic_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw_csv = tmp_path / "raw.csv"
    processed = tmp_path / "processed"
    artifacts = tmp_path / "artifacts"

    headers = [
        "Date", "T_min", "T_max", "H_min", "H_max", "P_min", "P_max", "WS_min", "WS_max",
        "ST_min", "ST_max", "SM_min1", "SM_max1", "SM_min2", "SM_max2",
        "LW_min", "LW_max", "Lux_min", "Lux_max", "Si_min", "Si_max",
        "Rainfall_mm", "Wind_direction", "VPD", "GDD", "ET",
        "NDVI", "EVI", "NDWI", "RECI", "NDRE", "NDMI", "LSWI", "SAVI", "MSI", "TGI", "CIG",
        "Activity Name", "Input Type", "Input Name", "Input Qty",
        "N", "P", "K", "S", "Ca", "Mg", "Fe",
        "Pest_name", "Pest_Risk", "Irrigation_liters_per_acre",
        "Farmer_Name", "Crop", "Crop_Variety",
        "Initial Year Yield (Previous Year Yield)", "Final Year Yield (Current Year Yield)",
        "Planting_Material", "Target_Yield_MT_Acre", "Planting_Date", "Harvest_Date",
        "Latitude", "Longitude", "Soil_Type", "Irrigation_Method", "Drip_Efficiency",
        "Emitter_Count", "Emitter_Spacing_m", "Drip_Flow_Rate_LPH", "Lateral_Spacing_m",
        "Soil_pH", "Electrical_Conductivity_dS_m", "Organic_Carbon_Percent",
        "Available_Nitrogen_kg_ha", "Available_Phosphorus_kg_ha", "Available_Potassium_kg_ha",
        "Available_Sodium_meq_100g", "Free_Lime_CaCO3_Percent", "Iron_ppm", "Manganese_ppm",
        "Zinc_ppm", "Copper_ppm", "Sulphur_ppm", "Boron_ppm",
        "Day_After_Planting_DAP", "Crop_Growth_Stage", "Farmer_ID", "Sugar_Factory",
        "Mobile_Number", "Village", "Taluka", "District", "Farm_Area_Acre", "Elevation_m",
    ]
    base = {h: "" for h in headers}
    base.update({
        "Date": "17-01-2026", "T_min": "15", "T_max": "30", "Rainfall_mm": "0",
        "ST_min": "0", "ST_max": "25", "SM_min1": "0", "SM_max1": "80",
        "NDVI": "0.55", "EVI": "1.02", "Irrigation_liters_per_acre": "2000000",
        "Farmer_Name": "Test Farmer", "Crop": "Sugarcane", "Crop_Variety": "Co 86032",
        "Planting_Date": "01-12-2025", "Harvest_Date": "27-12-2026",
        "Latitude": "18.6261", "Longitude": "75.2046",
        "Soil_pH": "8.1", "Available_Nitrogen_kg_ha": "140",
        "Day_After_Planting_DAP": "47", "Crop_Growth_Stage": "Tillering & Formative",
        "Farmer_ID": "FID-1", "Sugar_Factory": "Factory A", "Mobile_Number": "9876543210",
        "Taluka": "Baramati", "District": "Pune", "Farm_Area_Acre": "2.0", "Elevation_m": "550",
        "Pest_name": "SUGARCANE_MOSAIC_ALERT", "Pest_Risk": "MODERATE_RISK",
    })
    row2 = dict(base)
    row2.update({
        "Farmer_Name": "Test Farmer Plot 2", "Farm_Area_Acre": "1.5",
        "ST_min": "22", "Irrigation_liters_per_acre": "400000",
        "Pest_name": "GUAVA_ANTHRACNOSE_ALERT", "EVI": "0.4",
    })
    row3 = dict(base)
    row3.update({
        "Farmer_ID": "", "Farmer_Name": "Satki - Hub Ws", "NDVI": "", "EVI": "",
        "Pest_name": "", "Pest_Risk": "", "Irrigation_liters_per_acre": "",
    })

    with raw_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=headers)
        w.writeheader()
        w.writerows([base, row2, row3])

    cfg = MLConfig(
        repo_root=tmp_path,
        raw_csv_path=raw_csv,
        processed_dir=processed,
        artifacts_dir=artifacts,
        mlflow_tracking_uri=f"file:///{(tmp_path / 'mlruns').as_posix()}",
        azure_storage_connection_string=None,
        azure_blob_container=None,
        irrigation_outlier_threshold_l_per_acre=1_500_000.0,
    )
    summary = run_phase1_pipeline(cfg)
    assert summary.raw_rows_read == 3
    assert summary.farm_plot_daily_rows == 2
    assert summary.weather_station_rows == 1
    assert summary.duplicate_plot_date_collisions == 0
    assert summary.sensor_st_zero_flagged == 1
    assert summary.sensor_sm1_zero_flagged == 2
    assert summary.irrigation_outlier_flagged == 1
    assert summary.vegetation_range_flagged == 1
    assert summary.non_sugarcane_pest_flagged == 1
    assert summary.valid_sugarcane_pest_alerts == 1

    # Verify curated file has zero PII fields
    with gzip.open(processed / "curated_plot_daily.csv.gz", "rt", encoding="utf-8") as f:
        r = csv.DictReader(f)
        assert r.fieldnames is not None
        assert not (set(r.fieldnames) & FORBIDDEN_PII_FIELDS)
        rows = list(r)
        assert len(rows) == 2
        assert rows[0]["irrigation_liters_per_acre_winsorized"] == "1500000.0"
        assert rows[0]["st_min_clean"] == ""

    report = json.loads((processed / "phase1_quality_report.json").read_text(encoding="utf-8"))
    assert report["summary"]["raw_rows_read"] == 3
