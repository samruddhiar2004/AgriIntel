"""Unit and scientific invariant tests for Phase 2 EDA."""

from __future__ import annotations

import json
import math

from ml.config import MLConfig
from ml.eda.analyze import compute_two_level_metric, pearson_corr, summarize_numeric


def test_summarize_numeric_handles_empty_and_exact_values() -> None:
    empty = summarize_numeric([])
    assert empty["n"] == 0
    assert empty["mean"] is None

    s = summarize_numeric([10.0, 20.0, 30.0, 40.0])
    assert s["n"] == 4
    assert s["mean"] == 25.0
    assert s["median"] == 25.0
    assert s["min"] == 10.0
    assert s["max"] == 40.0


def test_two_level_aggregation_prevents_observation_bias() -> None:
    # Farmer A has 3 observations with value 10; Farmer B has 1 observation with value 30.
    # Observation mean = 15.0; Farmer-weighted mean = (10 + 30) / 2 = 20.0.
    rows = [
        {"farmer_id": "A", "ndvi": 10.0},
        {"farmer_id": "A", "ndvi": 10.0},
        {"farmer_id": "A", "ndvi": 10.0},
        {"farmer_id": "B", "ndvi": 30.0},
        {"farmer_id": "C", "ndvi": None},  # Missing must not be fabricated as 0
    ]
    res = compute_two_level_metric(rows, "ndvi")
    assert res["observation_level"]["n"] == 4
    assert res["observation_level"]["mean"] == 15.0
    assert res["farmer_level"]["contributing_farmers"] == 2
    assert res["farmer_level"]["mean"] == 20.0


def test_pearson_corr() -> None:
    perfect = pearson_corr([(1.0, 2.0), (2.0, 4.0), (3.0, 6.0)])
    assert perfect["n"] == 3
    assert math.isclose(perfect["r"], 1.0, abs_tol=1e-6)
    too_few = pearson_corr([(1.0, 2.0)])
    assert too_few["r"] is None


def test_real_eda_summary_invariants() -> None:
    cfg = MLConfig.from_env()
    eda_path = cfg.processed_dir / "eda_summary.json"
    if not eda_path.exists():
        return

    eda = json.loads(eda_path.read_text(encoding="utf-8"))
    counts = eda["counts"]
    assert counts["farmers_total"] == 204
    assert counts["plots_total"] == 211
    assert counts["farm_plot_daily_rows"] == 45492
    assert counts["satellite_observed_rows"] == 5609
    assert counts["valid_sugarcane_pest_alerts"] == 4556

    # Verify District totals conserve all 45,492 farm plot-daily rows
    assert sum(d["observation_count"] for d in eda["spatial_by_district"]) == 45492
    assert sum(t["observation_count"] for t in eda["spatial_by_taluka"]) == 45492
    assert sum(s["observation_count"] for s in eda["by_growth_stage"]) == 45492
    assert sum(m["observation_count"] for m in eda["monthly_timeline"]) == 45492
    assert sum(eda["pest_family_counts"].values()) == 4556
