"""Phase 6: Crop Intelligence Pipeline (Module 04).

Monitors Sugarcane (Co 86032) growth stages, 30-day Day After Planting (DAP)
vegetation curves across all 11 observed satellite indices, weather/ET/VPD
conditions, soil sensor & lab completeness, irrigation monitoring, and
peer-stage crop condition anomalies without fabricating missing measurements.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.data.loader import assert_no_pii_columns
from ml.data.schema import VEGETATION_INDEX_COLUMNS

DAP_BINS: list[tuple[int, int, str]] = [
    (-999, -1, "Pre-Planting (<0)"),
    (0, 30, "0-30"),
    (31, 60, "31-60"),
    (61, 90, "61-90"),
    (91, 120, "91-120"),
    (121, 150, "121-150"),
    (151, 180, "151-180"),
    (181, 210, "181-210"),
    (211, 240, "211-240"),
    (241, 270, "241-270"),
    (271, 300, "271-300"),
    (301, 365, "301-365"),
    (366, 999, "366+"),
]


def assign_dap_bin(dap: float | None) -> str:
    """Assign Day After Planting to canonical 30-day phenological bin."""
    if dap is None or pd.isna(dap):
        return "Unknown"
    val = float(dap)
    for lo, hi, label in DAP_BINS:
        if lo <= val <= hi:
            return label
    return "366+"


def compute_stage_and_dap_curves(df: pd.DataFrame) -> dict[str, Any]:
    """Compute observed 11-index vegetation curves across growth stages & 30d DAP bins."""
    veg_cols = [c.lower() for c in VEGETATION_INDEX_COLUMNS]

    def _summarize_group(g: pd.DataFrame, label_col: str, label_val: str) -> dict[str, Any]:
        sat = g[g["satellite_observed_flag"] == 1]
        indices = {}
        for vc in veg_cols:
            vals = sat[vc].dropna()
            if len(vals) > 0:
                indices[vc] = {
                    "n_obs": int(len(vals)),
                    "n_farmers": int(sat.loc[vals.index, "farmer_id"].nunique()),
                    "mean": round(float(vals.mean()), 4),
                    "p25": round(float(vals.quantile(0.25)), 4),
                    "median": round(float(vals.median()), 4),
                    "p75": round(float(vals.quantile(0.75)), 4),
                }
            else:
                indices[vc] = {"n_obs": 0, "n_farmers": 0, "mean": None, "p25": None, "median": None, "p75": None}

        return {
            label_col: label_val,
            "farmer_count": int(g["farmer_id"].nunique()),
            "plot_count": int(g["plot_id"].nunique()),
            "observation_count": int(len(g)),
            "satellite_obs_count": int(len(sat)),
            "satellite_coverage_pct": round(float(len(sat) / max(len(g), 1) * 100.0), 2),
            "mean_tmax": round(float(g["t_max"].mean()), 2) if g["t_max"].notna().any() else None,
            "mean_vpd": round(float(g["vpd"].mean()), 2) if g["vpd"].notna().any() else None,
            "mean_et": round(float(g["et"].mean()), 2) if g["et"].notna().any() else None,
            "mean_sm_min1": round(float(g["sm_min1_clean"].mean()), 2) if g["sm_min1_clean"].notna().any() else None,
            "indices": indices,
        }

    # Growth stage profiles
    stage_order = ["Pre-Planting", "Germination", "Tillering", "Grand Growth", "Ripening & Maturity"]
    df_st = df.copy()
    df_st["stage_group"] = np.where(
        df_st["is_pre_planting"] == 1, "Pre-Planting", df_st["canonical_growth_stage"]
    )
    by_stage = [
        _summarize_group(df_st[df_st["stage_group"] == st], "stage", st)
        for st in stage_order
        if (df_st["stage_group"] == st).any()
    ]

    # 30-day DAP curves
    df_st["dap_bin"] = df_st["day_after_planting_dap"].apply(assign_dap_bin)
    by_dap = [
        _summarize_group(df_st[df_st["dap_bin"] == label], "dap_bin", label)
        for _, _, label in DAP_BINS
        if (df_st["dap_bin"] == label).any()
    ]
    return {"by_stage": by_stage, "by_dap_bin": by_dap}


def detect_crop_condition_anomalies(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare each plot's latest observed satellite pass to its same-stage peer distribution.

    Never fabricates missing satellite indices: plots without satellite passes
    are explicitly marked `NO_SATELLITE_DATA`.
    """
    active = df[df["is_pre_planting"] == 0].copy()
    sat_active = active[active["satellite_observed_flag"] == 1].copy()

    # Stage-level peer NDVI & NDMI percentiles from actual satellite observations
    stage_refs: dict[str, dict[str, float]] = {}
    for st, grp in sat_active.groupby("canonical_growth_stage"):
        stage_refs[str(st)] = {
            "ndvi_p10": float(grp["ndvi"].quantile(0.10)),
            "ndvi_median": float(grp["ndvi"].median()),
            "ndmi_p10": float(grp["ndmi"].quantile(0.10)),
            "ndmi_median": float(grp["ndmi"].median()),
            "msi_p90": float(grp["msi"].quantile(0.90)),
        }

    plot_statuses: list[dict[str, Any]] = []
    for pid, pgrp in active.groupby("plot_id"):
        pgrp_sorted = pgrp.sort_values("date")
        latest = pgrp_sorted.iloc[-1]
        sat_p = pgrp_sorted[pgrp_sorted["satellite_observed_flag"] == 1]

        sat_count = int(len(sat_p))
        weather_pct = round(float(pgrp_sorted["t_max"].notna().mean() * 100.0), 1)
        sm_pct = round(float(pgrp_sorted["sm_min1_clean"].notna().mean() * 100.0), 1)

        if sat_count == 0:
            plot_statuses.append({
                "plot_id": pid,
                "farmer_id": str(latest["farmer_id"]),
                "district": str(latest["district"]),
                "taluka": str(latest["taluka"]),
                "latest_date": str(latest["date"]),
                "latest_dap": float(latest["day_after_planting_dap"]),
                "latest_stage": str(latest["canonical_growth_stage"]),
                "satellite_obs_count": 0,
                "last_satellite_date": None,
                "latest_ndvi": None,
                "latest_ndmi": None,
                "latest_msi": None,
                "stage_median_ndvi": stage_refs.get(str(latest["canonical_growth_stage"]), {}).get("ndvi_median"),
                "weather_coverage_pct": weather_pct,
                "soil_moisture_coverage_pct": sm_pct,
                "soil_lab_available": bool(latest["soil_lab_available"]),
                "crop_condition_status": "NO_SATELLITE_DATA",
                "anomaly_flags": ["NO_SATELLITE_PASS_OBSERVED"],
            })
            continue

        last_sat = sat_p.iloc[-1]
        st_sat = str(last_sat["canonical_growth_stage"])
        ref = stage_refs.get(st_sat, {})
        ndvi_val = float(last_sat["ndvi"])
        ndmi_val = float(last_sat["ndmi"])
        msi_val = float(last_sat["msi"])

        flags: list[str] = []
        if ref and ndvi_val < ref["ndvi_p10"]:
            flags.append(f"LOW_NDVI_BELOW_STAGE_P10 ({ndvi_val:.3f} < {ref['ndvi_p10']:.3f})")
        if ref and ndmi_val < ref["ndmi_p10"]:
            flags.append(f"LOW_CANOPY_MOISTURE_NDMI ({ndmi_val:.3f} < {ref['ndmi_p10']:.3f})")
        if ref and msi_val > ref["msi_p90"]:
            flags.append(f"HIGH_MOISTURE_STRESS_MSI ({msi_val:.3f} > {ref['msi_p90']:.3f})")

        # Check sharp recent NDVI drop >= 0.12 between last two passes
        if len(sat_p) >= 2:
            prev_ndvi = float(sat_p.iloc[-2]["ndvi"])
            if (ndvi_val - prev_ndvi) <= -0.12:
                flags.append(f"SHARP_NDVI_DROP ({prev_ndvi:.3f} -> {ndvi_val:.3f})")

        status = "ANOMALOUS_STRESS" if flags else "NORMAL_OBSERVED"
        plot_statuses.append({
            "plot_id": pid,
            "farmer_id": str(latest["farmer_id"]),
            "district": str(latest["district"]),
            "taluka": str(latest["taluka"]),
            "latest_date": str(latest["date"]),
            "latest_dap": float(latest["day_after_planting_dap"]),
            "latest_stage": str(latest["canonical_growth_stage"]),
            "satellite_obs_count": sat_count,
            "last_satellite_date": str(last_sat["date"]),
            "latest_ndvi": round(ndvi_val, 4),
            "latest_ndmi": round(ndmi_val, 4),
            "latest_msi": round(msi_val, 4),
            "stage_median_ndvi": round(ref["ndvi_median"], 4) if "ndvi_median" in ref else None,
            "weather_coverage_pct": weather_pct,
            "soil_moisture_coverage_pct": sm_pct,
            "soil_lab_available": bool(latest["soil_lab_available"]),
            "crop_condition_status": status,
            "anomaly_flags": flags,
        })

    return plot_statuses


def run_phase6_crop_pipeline(config: MLConfig | None = None) -> dict[str, Any]:
    """Execute Module 04 Crop Intelligence pipeline."""
    cfg = config or MLConfig.from_env()
    crop_dir = cfg.artifacts_dir / "crop"
    crop_dir.mkdir(parents=True, exist_ok=True)

    pq_path = cfg.processed_dir / "curated_plot_daily.parquet"
    if pq_path.exists():
        df = pd.read_parquet(pq_path)
    else:
        df = pd.read_csv(
            cfg.processed_dir / "curated_plot_daily.csv.gz",
            compression="gzip",
            low_memory=False,
        )

    assert_no_pii_columns(df.columns)
    sm1_flag = df["sensor_sm1_zero_flag"].fillna(0).astype(int) == 1
    df["sm_min1_clean"] = np.where(sm1_flag, np.nan, df["sm_min1"])

    curves = compute_stage_and_dap_curves(df)
    plot_conditions = detect_crop_condition_anomalies(df)

    # Measurement completeness audit (explicit missingness transparency)
    completeness = {
        "total_farm_plot_days": int(len(df)),
        "satellite_observed_days": int((df["satellite_observed_flag"] == 1).sum()),
        "satellite_missing_days": int((df["satellite_observed_flag"] == 0).sum()),
        "weather_observed_days": int(df["t_max"].notna().sum()),
        "soil_moisture_1_valid_days": int(df["sm_min1_clean"].notna().sum()),
        "soil_moisture_2_observed_days": int(df["sm_min2"].notna().sum()),
        "soil_lab_populated_days": int((df["soil_lab_available"] == 1).sum()),
        "irrigation_event_days": int((df["irrigation_event_flag"] == 1).sum()),
        "plots_with_no_satellite_data": sum(
            1 for p in plot_conditions if p["crop_condition_status"] == "NO_SATELLITE_DATA"
        ),
        "plots_with_anomalous_stress": sum(
            1 for p in plot_conditions if p["crop_condition_status"] == "ANOMALOUS_STRESS"
        ),
        "plots_normal_observed": sum(
            1 for p in plot_conditions if p["crop_condition_status"] == "NORMAL_OBSERVED"
        ),
    }

    (crop_dir / "plot_crop_conditions.json").write_text(
        json.dumps(plot_conditions, indent=2), encoding="utf-8"
    )

    summary = {
        "crop": "Sugarcane",
        "variety": "Co 86032",
        "vegetation_indices_tracked": [c.lower() for c in VEGETATION_INDEX_COLUMNS],
        "measurement_completeness": completeness,
        "by_stage": curves["by_stage"],
        "by_dap_bin": curves["by_dap_bin"],
    }
    (crop_dir / "crop_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_phase6_crop_pipeline()
    print(json.dumps({
        "completeness": out["measurement_completeness"],
        "stages": [
            {
                "stage": s["stage"],
                "farmers": s["farmer_count"],
                "sat_obs": s["satellite_obs_count"],
                "ndvi_mean": s["indices"]["ndvi"]["mean"],
            }
            for s in out["by_stage"]
        ],
        "dap_bins_count": len(out["by_dap_bin"]),
    }, indent=2))
