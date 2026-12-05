"""Tests for leakage-free rolling features, satellite pass alignment, and curated artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from ml.config import MLConfig
from ml.data.features import (
    align_pre_post_satellite_window,
    build_lagged_plot_features,
)
from ml.data.loader import load_dim_farmers, load_dim_plots


def test_build_lagged_plot_features_is_strictly_causal() -> None:
    rows = [
        {"plot_id": "P1", "farmer_id": "F1", "date": "2026-01-01", "rainfall_mm": 10.0, "ndvi": 0.40, "ndmi": 0.10, "t_max": 30.0},
        {"plot_id": "P1", "farmer_id": "F1", "date": "2026-01-03", "rainfall_mm": 5.0, "ndvi": None, "t_max": 32.0},
        {"plot_id": "P1", "farmer_id": "F1", "date": "2026-01-05", "rainfall_mm": 100.0, "ndvi": 0.90, "t_max": 40.0},
    ]
    feats = build_lagged_plot_features(rows, windows=(3, 7))

    # Day 2 (2026-01-03) must NOT see Day 3's rainfall=100 or ndvi=0.90
    assert feats[1]["rain_sum_3d"] == 15.0
    assert feats[1]["rain_sum_7d"] == 15.0
    assert feats[1]["ndvi_last_observed"] == 0.40
    assert feats[1]["days_since_satellite_obs"] == 2


def test_align_pre_post_satellite_window() -> None:
    rows = [
        {"date": "2026-01-01", "ndvi": 0.40, "ndmi": 0.10},
        {"date": "2026-01-05", "ndvi": None, "ndmi": None},  # anchor
        {"date": "2026-01-08", "ndvi": 0.41, "ndmi": 0.11},  # too early (<7d)
        {"date": "2026-01-15", "ndvi": 0.48, "ndmi": 0.18},  # 10d post (valid)
    ]
    aligned = align_pre_post_satellite_window(rows, anchor_index=1, pre_lookback_days=10, post_min_days=7, post_max_days=21)
    assert aligned is not None
    assert aligned["pre_date"] == "2026-01-01"
    assert aligned["post_date"] == "2026-01-15"
    assert aligned["delta_ndvi"] == 0.08
    assert aligned["delta_ndmi"] == 0.08


def test_real_curated_artifacts_integrity() -> None:
    cfg = MLConfig.from_env()
    report_path = cfg.processed_dir / "phase1_quality_report.json"
    if not report_path.exists():
        return

    report = json.loads(report_path.read_text(encoding="utf-8"))
    s = report["summary"]
    assert s["raw_rows_read"] == 45865
    assert s["farm_plot_daily_rows"] + s["weather_station_rows"] == 45865
    assert s["duplicate_plot_date_collisions"] == 0
    assert s["distinct_farmers_original_id"] == 198
    assert s["distinct_farmers_total"] == 204
    assert s["distinct_farm_plots"] == 211

    farmers = load_dim_farmers(cfg)
    plots = load_dim_plots(cfg)
    assert len(farmers) == 204
    assert len(plots) == 211
