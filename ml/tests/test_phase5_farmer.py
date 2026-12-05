"""Unit and artifact tests for Phase 5 Farmer Intelligence."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.data.loader import FORBIDDEN_PII_FIELDS
from ml.farmer.pipeline import build_farmer_feature_table, compute_similar_farmers


def test_build_farmer_feature_table_equal_farmer_weight() -> None:
    daily = pd.DataFrame({
        "farmer_id": ["F1", "F1", "F2"],
        "plot_id": ["F1__plot_1", "F1__plot_1", "F2__plot_1"],
        "sensor_sm1_zero_flag": [0, 0, 0],
        "sm_min1": [50.0, 50.0, 70.0],
        "sm_min2": [60.0, 60.0, 75.0],
        "t_max": [32.0, 34.0, 30.0],
        "t_min": [20.0, 20.0, 18.0],
        "h_max": [85.0, 85.0, 90.0],
        "vpd": [1.5, 1.5, 1.0],
        "et": [3.0, 3.0, 2.5],
        "rainfall_mm": [0.0, 10.0, 5.0],
        "irrigation_liters_per_acre_winsorized": [200000.0, np.nan, np.nan],
        "n_applied_kg": [np.nan, 10.0, np.nan],
        "p_applied_kg": [np.nan, 5.0, np.nan],
        "k_applied_kg": [np.nan, 5.0, np.nan],
        "ndmi": [0.2, np.nan, 0.3],
        "msi": [1.2, np.nan, 1.1],
        "soil_ph": [8.0, 8.0, np.nan],
        "available_nitrogen_kg_ha": [150.0, 150.0, np.nan],
        "available_potassium_kg_ha": [500.0, 500.0, np.nan],
    })
    dims = [
        {"farmer_id": "F1", "plot_count": 1, "observation_count": 2, "irrigation_event_count": 1, "fertilizer_event_count": 1, "valid_sugarcane_pest_alert_count": 0, "total_farm_area_acre": 2.0, "elevation_m": 550.0, "district": "Pune", "taluka": "Baramati", "sugar_factory": "A", "mean_observed_ndvi": 0.5, "soil_lab_available": True},
        {"farmer_id": "F2", "plot_count": 1, "observation_count": 1, "irrigation_event_count": 0, "fertilizer_event_count": 0, "valid_sugarcane_pest_alert_count": 0, "total_farm_area_acre": 1.0, "elevation_m": 600.0, "district": "Sangli", "taluka": "Sangli", "sugar_factory": "B", "mean_observed_ndvi": 0.6, "soil_lab_available": False},
    ]
    tbl = build_farmer_feature_table(daily, dims)
    assert len(tbl) == 2
    f2_row = tbl.loc[tbl["farmer_id"] == "F2"].iloc[0]
    assert f2_row["mean_irrig_liters_per_event"] == 0.0
    assert f2_row["mean_n_per_event"] == 0.0


def test_compute_similar_farmers_excludes_self() -> None:
    X = np.array([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0]])
    df = pd.DataFrame({
        "farmer_id": ["F1", "F2", "F3"],
        "district": ["Pune", "Pune", "Beed"],
        "taluka": ["Baramati", "Baramati", "Beed"],
        "mean_tmax": [32.0, 32.1, 36.0],
        "total_farm_area_acre": [2.0, 2.1, 5.0],
        "mean_observed_ndvi": [0.5, 0.52, 0.35],
        "cluster_id": [0, 0, 1],
        "cluster_label": ["A", "A", "B"],
    })
    peers = compute_similar_farmers(X, df, top_k=2)
    assert peers["F1"][0]["peer_farmer_id"] == "F2"
    assert all(p["peer_farmer_id"] != "F1" for p in peers["F1"])


def test_real_farmer_artifacts_if_present() -> None:
    cfg = MLConfig.from_env()
    prof_path = cfg.artifacts_dir / "farmer" / "farmer_profiles.json"
    clust_path = cfg.artifacts_dir / "farmer" / "cluster_summary.json"
    if not prof_path.exists():
        return
    profiles = json.loads(prof_path.read_text(encoding="utf-8"))
    clusters = json.loads(clust_path.read_text(encoding="utf-8"))
    assert len(profiles) == 204
    assert sum(c["farmer_count"] for c in clusters["clusters"]) == 204
    assert sum(c["observation_count"] for c in clusters["clusters"]) == 45492
    # Ensure zero PII fields leaked into farmer_profiles.json
    assert not (set(profiles[0].keys()) & FORBIDDEN_PII_FIELDS)
