"""Unit, leakage-guard, and validation tests for Phase 3 Predictive Intelligence."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ml.config import MLConfig
from ml.predictive.dataset_builder import (
    BASE_MODEL_FEATURES,
    _add_plot_temporal_features,
    assert_no_leakage_columns,
)
from ml.predictive.validation import (
    compute_binary_metrics,
    make_chronological_split,
    make_farmer_group_folds,
)


def test_leakage_guard_blocks_pest_and_pii_columns() -> None:
    assert_no_leakage_columns(BASE_MODEL_FEATURES)
    with pytest.raises(ValueError):
        assert_no_leakage_columns(["t_max", "pest_name_raw"])
    with pytest.raises(ValueError):
        assert_no_leakage_columns(["t_max", "target_pest_alert_next_7d"])
    with pytest.raises(ValueError):
        assert_no_leakage_columns(["t_max", "Farmer_Name"])


def test_temporal_feature_and_target_windows_zero_leakage() -> None:
    dates = pd.date_range("2026-03-01", periods=12, freq="D")
    df = pd.DataFrame({
        "plot_id": ["P1"] * 12,
        "farmer_id": ["F1"] * 12,
        "date_dt": dates,
        "rainfall_mm": [0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "t_min": [20.0] * 12,
        "t_max": [30.0] * 6 + [40.0] * 6,
        "h_min": [40.0] * 12,
        "h_max": [80.0] * 12,
        "lw_max": [0.0] * 12,
        "vpd": [1.0] * 6 + [2.5] * 6,
        "gdd": [15.0] * 12,
        "et": [3.0] * 12,
        "st_min_clean": [24.0] * 12,
        "st_max_clean": [28.0] * 12,
        "sm_min1": [50.0] * 12,
        "sm_max1": [60.0] * 12,
        "sm_min2": [55.0] * 12,
        "sm_max2": [65.0] * 12,
        "sensor_sm1_zero_flag": [0] * 12,
        "irrigation_liters_per_acre_winsorized": [np.nan] * 12,
        "n_applied_kg": [np.nan] * 12,
        "ndvi": [0.40] + [np.nan] * 7 + [0.85] + [np.nan] * 3,
        "ndmi": [0.15] + [np.nan] * 7 + [0.35] + [np.nan] * 3,
        "msi": [1.4] + [np.nan] * 7 + [1.0] + [np.nan] * 3,
        "pest_valid_sugarcane_alert": [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    })
    out = _add_plot_temporal_features(df)

    # Row 0 (2026-03-01): pest alert at index 4 (2026-03-05) is inside t+1..t+7 -> target=1
    assert out.loc[0, "target_pest_alert_next_7d"] == 1.0
    # Row 2 (2026-03-03): last NDVI must still be 0.40 (not future 0.85)
    assert out.loc[2, "ndvi_last_observed"] == 0.40
    assert out.loc[2, "days_since_satellite_obs"] == 2.0
    # Row 4 (2026-03-05): future t_max reaches 40 and vpd=2.5 with 0 rain -> stress target=1
    assert out.loc[4, "target_stress_next_7d"] == 1.0
    # Last day (index 11) has <5 future obs -> censored (NaN)
    assert np.isnan(out.loc[11, "target_pest_alert_next_7d"])


def test_chronological_and_farmer_group_splits() -> None:
    df = pd.DataFrame({
        "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"] * 3,
        "farmer_id": ["F1"] * 4 + ["F2"] * 4 + ["F3"] * 4,
        "y": [0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 0],
    })
    split = make_chronological_split(df, test_fraction=0.25)
    assert df.iloc[split.train_idx]["date"].max() < df.iloc[split.test_idx]["date"].min()

    folds = make_farmer_group_folds(df["y"].to_numpy(), df["farmer_id"].to_numpy(), n_splits=3)
    for tr, va in folds:
        tr_farmers = set(df.iloc[tr]["farmer_id"])
        va_farmers = set(df.iloc[va]["farmer_id"])
        assert tr_farmers.isdisjoint(va_farmers)


def test_compute_binary_metrics_sanity() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_binary_metrics(y, p)
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["f1"] == 1.0


def test_real_predictive_artifacts_if_present() -> None:
    cfg = MLConfig.from_env()
    summary_path = cfg.artifacts_dir / "predictive" / "predictive_summary.json"
    if not summary_path.exists():
        return
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(s["P1_pest_alert_7d"]["leaderboard"]) == 4
    assert len(s["P2_pest_family"]["leaderboard"]) == 4
    assert len(s["P3_weather_moisture_stress_7d"]["leaderboard"]) == 4
    assert s["P4_anomaly_detection"]["anomaly_count"] > 0
    assert s["scored_farmers"] > 150
