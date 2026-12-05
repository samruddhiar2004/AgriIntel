"""Unit, temporal-ordering, DAG, and artifact tests for Phase 4 Causal Intelligence."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.causal.dags import get_causal_specs
from ml.causal.dataset_builder import build_c1_irrigation_panel, build_c2_nitrogen_panel


def test_causal_dags_and_gml_validity() -> None:
    specs = get_causal_specs()
    assert set(specs.keys()) == {
        "C1_irrigation_to_ndmi",
        "C2_nitrogen_to_ndvi",
        "C3_irrigation_to_pest_exploratory",
    }
    for exp_id, spec in specs.items():
        gml = spec.to_gml_graph()
        assert "directed 1" in gml
        assert spec.treatment_col in gml
        assert spec.outcome_col in gml
        assert len(spec.assumptions) >= 2
        assert len(spec.limitations) >= 2
        # Yield must never be claimed as causal outcome
        assert "yield" not in spec.outcome_col.lower()


def test_c1_and_c2_panel_temporal_ordering() -> None:
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    df = pd.DataFrame({
        "plot_id": ["P1"] * 30,
        "farmer_id": ["F1"] * 30,
        "district": ["Pune"] * 30,
        "taluka": ["Baramati"] * 30,
        "canonical_growth_stage": ["Grand Growth"] * 30,
        "stage_ordinal": [3] * 30,
        "date": [d.strftime("%Y-%m-%d") for d in dates],
        "date_dt": dates,
        "is_pre_planting": [0] * 30,
        "day_after_planting_dap": np.arange(120, 150, dtype=float),
        "farm_area_acre": [2.0] * 30,
        "elevation_m": [550.0] * 30,
        "soil_lab_available": [1] * 30,
        "ndvi": [0.50 if i in (0, 10, 20) else np.nan for i in range(30)],
        "ndmi": [0.20 if i == 0 else (0.25 if i == 10 else (0.30 if i == 20 else np.nan)) for i in range(30)],
        "ndre": [0.30 if i == 0 else (0.34 if i == 10 else (0.38 if i == 20 else np.nan)) for i in range(30)],
        "rainfall_mm": [0.0] * 30,
        "t_max": [33.0] * 30,
        "vpd": [1.4] * 30,
        "et": [3.2] * 30,
        "sm_min1_clean": [50.0] * 30,
        "irrigation_liters_per_acre_winsorized": [300000.0 if i == 3 else np.nan for i in range(30)],
        "n_applied_kg": [15.0 if i == 5 else np.nan for i in range(30)],
    })

    c1 = build_c1_irrigation_panel(df=df)
    assert len(c1) >= 1
    assert c1.loc[0, "anchor_date"] == "2026-01-01"
    assert c1.loc[0, "post_date"] == "2026-01-11"
    assert c1.loc[0, "irrig_applied_7d"] == 1
    assert abs(c1.loc[0, "delta_ndmi"] - 0.05) < 1e-6

    c2 = build_c2_nitrogen_panel(df=df)
    assert len(c2) >= 1
    assert c2.loc[0, "anchor_date"] == "2026-01-01"
    assert c2.loc[0, "post_date"] == "2026-01-21"
    assert c2.loc[0, "n_applied_14d_binary"] == 1
    assert abs(c2.loc[0, "delta_ndre"] - 0.08) < 1e-6


def test_real_causal_artifacts_if_present() -> None:
    cfg = MLConfig.from_env()
    path = cfg.artifacts_dir / "causal" / "causal_summary.json"
    if not path.exists():
        return
    s = json.loads(path.read_text(encoding="utf-8"))
    assert len(s["experiments"]) == 3
    for exp_id, exp in s["experiments"].items():
        assert exp["n_episodes"] > 100
        assert exp["n_farmers"] > 50
        assert len(exp["refutations"]) == 3
        assert len(exp["assumptions"]) >= 2
        assert len(exp["limitations"]) >= 2
