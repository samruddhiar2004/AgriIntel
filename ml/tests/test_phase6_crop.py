"""Unit and artifact tests for Phase 6 Crop Intelligence."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.crop.pipeline import assign_dap_bin, detect_crop_condition_anomalies


def test_assign_dap_bin_coverage() -> None:
    assert assign_dap_bin(-10) == "Pre-Planting (<0)"
    assert assign_dap_bin(0) == "0-30"
    assert assign_dap_bin(45) == "31-60"
    assert assign_dap_bin(180) == "151-180"
    assert assign_dap_bin(400) == "366+"
    assert assign_dap_bin(None) == "Unknown"


def test_detect_crop_condition_anomalies_flags_missing_and_drop() -> None:
    # Build 10 normal plots in Grand Growth plus 1 sharp-drop plot and 1 no-satellite plot
    rows = []
    for i in range(10):
        rows.append({
            "plot_id": f"N{i}",
            "farmer_id": f"F{i}",
            "district": "Pune",
            "taluka": "Baramati",
            "date": "2026-05-01",
            "day_after_planting_dap": 150.0,
            "canonical_growth_stage": "Grand Growth",
            "is_pre_planting": 0,
            "satellite_observed_flag": 1,
            "ndvi": 0.60 + i * 0.01,
            "ndmi": 0.25 + i * 0.01,
            "msi": 1.15,
            "t_max": 35.0,
            "sm_min1_clean": 55.0,
            "soil_lab_available": 1,
        })
    # Sharp NDVI drop plot
    rows.extend([
        {
            "plot_id": "DROP", "farmer_id": "FD", "district": "Beed", "taluka": "Beed",
            "date": "2026-04-20", "day_after_planting_dap": 140.0,
            "canonical_growth_stage": "Grand Growth", "is_pre_planting": 0,
            "satellite_observed_flag": 1, "ndvi": 0.62, "ndmi": 0.25, "msi": 1.2,
            "t_max": 37.0, "sm_min1_clean": 40.0, "soil_lab_available": 1,
        },
        {
            "plot_id": "DROP", "farmer_id": "FD", "district": "Beed", "taluka": "Beed",
            "date": "2026-05-01", "day_after_planting_dap": 151.0,
            "canonical_growth_stage": "Grand Growth", "is_pre_planting": 0,
            "satellite_observed_flag": 1, "ndvi": 0.45, "ndmi": 0.12, "msi": 1.8,
            "t_max": 38.0, "sm_min1_clean": 35.0, "soil_lab_available": 1,
        },
        {
            "plot_id": "NOSAT", "farmer_id": "FN", "district": "Pune", "taluka": "Pune",
            "date": "2026-05-01", "day_after_planting_dap": 150.0,
            "canonical_growth_stage": "Grand Growth", "is_pre_planting": 0,
            "satellite_observed_flag": 0, "ndvi": np.nan, "ndmi": np.nan, "msi": np.nan,
            "t_max": 34.0, "sm_min1_clean": 55.0, "soil_lab_available": 0,
        },
    ])
    df = pd.DataFrame(rows)
    res = {r["plot_id"]: r for r in detect_crop_condition_anomalies(df)}
    assert res["DROP"]["crop_condition_status"] == "ANOMALOUS_STRESS"
    assert any("SHARP_NDVI_DROP" in f for f in res["DROP"]["anomaly_flags"])
    assert res["NOSAT"]["crop_condition_status"] == "NO_SATELLITE_DATA"
    assert res["N5"]["crop_condition_status"] == "NORMAL_OBSERVED"


def test_real_crop_artifacts_if_present() -> None:
    cfg = MLConfig.from_env()
    path = cfg.artifacts_dir / "crop" / "crop_summary.json"
    if not path.exists():
        return
    s = json.loads(path.read_text(encoding="utf-8"))
    assert len(s["vegetation_indices_tracked"]) == 11
    c = s["measurement_completeness"]
    assert c["total_farm_plot_days"] == 45492
    assert c["satellite_observed_days"] == 5609
    assert c["plots_with_no_satellite_data"] + c["plots_with_anomalous_stress"] + c["plots_normal_observed"] == 210
