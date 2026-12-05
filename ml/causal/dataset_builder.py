"""Satellite-pass-anchored causal panel dataset builder (zero fabrication).

Enforces strict longitudinal temporal ordering:
    Confounders W (<= t0) -> Treatment T ((t0, t0 + dT]) -> Outcome Y ((t0 + dT, t0 + dY])
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.data.loader import assert_no_pii_columns
from ml.predictive.dataset_builder import STAGE_ORDINAL_MAP


def _prepare_daily_panel(config: MLConfig | None = None) -> pd.DataFrame:
    cfg = config or MLConfig.from_env()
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
    df["date_dt"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    df["stage_ordinal"] = (
        df["canonical_growth_stage"].map(STAGE_ORDINAL_MAP).fillna(0).astype(int)
    )
    df["soil_lab_available"] = df["soil_lab_available"].astype(int)
    df["is_pre_planting"] = df["is_pre_planting"].astype(int)
    sm1_flag = df["sensor_sm1_zero_flag"].fillna(0).astype(int) == 1
    df["sm_min1_clean"] = np.where(sm1_flag, np.nan, df["sm_min1"])
    return df.sort_values(["plot_id", "date_dt"]).reset_index(drop=True)


def build_c1_irrigation_panel(
    df: pd.DataFrame | None = None,
    config: MLConfig | None = None,
    min_episode_spacing_days: int = 14,
) -> pd.DataFrame:
    """Build C1 panel: Irrigation in [t0+1..t0+7] -> ΔNDMI / ΔNDVI at pass in [t0+8..t0+22]."""
    raw = df if df is not None else _prepare_daily_panel(config)
    active = raw[raw["is_pre_planting"] == 0]
    episodes: list[dict] = []

    for pid, grp in active.groupby("plot_id", sort=False):
        g = grp.sort_values("date_dt").reset_index(drop=True)
        dates = g["date_dt"].to_numpy()
        sat_indices = np.where(g["ndvi"].notna() & g["ndmi"].notna())[0]
        last_anchor_dt = None

        for idx in sat_indices:
            t0 = dates[idx]
            if last_anchor_dt is not None and (t0 - last_anchor_dt) < np.timedelta64(min_episode_spacing_days, "D"):
                continue

            # Pre-treatment window [t0 - 6, t0]
            pre_mask = (dates >= t0 - np.timedelta64(6, "D")) & (dates <= t0)
            # Treatment window [t0 + 1, t0 + 7]
            trt_mask = (dates >= t0 + np.timedelta64(1, "D")) & (dates <= t0 + np.timedelta64(7, "D"))
            # Post-treatment satellite pass window [t0 + 8, t0 + 22]
            post_mask = (
                (dates >= t0 + np.timedelta64(8, "D"))
                & (dates <= t0 + np.timedelta64(22, "D"))
                & g["ndvi"].notna().to_numpy()
                & g["ndmi"].notna().to_numpy()
            )

            if np.sum(trt_mask) < 5 or not np.any(post_mask):
                continue

            post_idx = int(np.where(post_mask)[0][0])
            pre_g = g.iloc[pre_mask]
            trt_g = g.iloc[trt_mask]
            row0 = g.iloc[idx]
            row_post = g.iloc[post_idx]

            irrig_7d = float(trt_g["irrigation_liters_per_acre_winsorized"].fillna(0.0).sum())
            ndmi_pre = float(row0["ndmi"])
            ndvi_pre = float(row0["ndvi"])
            ndmi_post = float(row_post["ndmi"])
            ndvi_post = float(row_post["ndvi"])

            episodes.append({
                "plot_id": pid,
                "farmer_id": row0["farmer_id"],
                "district": row0["district"],
                "taluka": row0["taluka"],
                "canonical_growth_stage": row0["canonical_growth_stage"],
                "anchor_date": str(row0["date"]),
                "post_date": str(row_post["date"]),
                "irrig_applied_7d": int(irrig_7d > 0.0),
                "irrig_sum_7d_liters": round(irrig_7d, 2),
                "delta_ndmi": round(ndmi_post - ndmi_pre, 6),
                "delta_ndvi": round(ndvi_post - ndvi_pre, 6),
                "ndmi_pre": ndmi_pre,
                "ndvi_pre": ndvi_pre,
                "rain_sum_pre7d": float(pre_g["rainfall_mm"].fillna(0.0).sum()),
                "tmax_mean_pre7d": float(pre_g["t_max"].mean()) if pre_g["t_max"].notna().any() else np.nan,
                "vpd_mean_pre7d": float(pre_g["vpd"].mean()) if pre_g["vpd"].notna().any() else np.nan,
                "et_sum_pre7d": float(pre_g["et"].sum()) if pre_g["et"].notna().any() else np.nan,
                "sm_min1_pre": float(pre_g["sm_min1_clean"].mean()) if pre_g["sm_min1_clean"].notna().any() else np.nan,
                "day_after_planting_dap": float(row0["day_after_planting_dap"]),
                "stage_ordinal": int(row0["stage_ordinal"]),
                "farm_area_acre": float(row0["farm_area_acre"]),
                "elevation_m": float(row0["elevation_m"]),
                "soil_lab_available": int(row0["soil_lab_available"]),
            })
            last_anchor_dt = t0

    return pd.DataFrame(episodes)


def build_c2_nitrogen_panel(
    df: pd.DataFrame | None = None,
    config: MLConfig | None = None,
    min_episode_spacing_days: int = 21,
) -> pd.DataFrame:
    """Build C2 panel: N applied in [t0+1..t0+14] -> ΔNDVI / ΔNDRE at pass in [t0+15..t0+35]."""
    raw = df if df is not None else _prepare_daily_panel(config)
    active = raw[raw["is_pre_planting"] == 0]
    episodes: list[dict] = []

    for pid, grp in active.groupby("plot_id", sort=False):
        g = grp.sort_values("date_dt").reset_index(drop=True)
        dates = g["date_dt"].to_numpy()
        sat_indices = np.where(g["ndvi"].notna() & g["ndre"].notna())[0]
        last_anchor_dt = None

        for idx in sat_indices:
            t0 = dates[idx]
            if last_anchor_dt is not None and (t0 - last_anchor_dt) < np.timedelta64(min_episode_spacing_days, "D"):
                continue

            pre_mask = (dates >= t0 - np.timedelta64(13, "D")) & (dates <= t0)
            trt_mask = (dates >= t0 + np.timedelta64(1, "D")) & (dates <= t0 + np.timedelta64(14, "D"))
            post_mask = (
                (dates >= t0 + np.timedelta64(15, "D"))
                & (dates <= t0 + np.timedelta64(35, "D"))
                & g["ndvi"].notna().to_numpy()
                & g["ndre"].notna().to_numpy()
            )
            if np.sum(trt_mask) < 10 or not np.any(post_mask):
                continue

            post_idx = int(np.where(post_mask)[0][0])
            pre_g = g.iloc[pre_mask]
            trt_g = g.iloc[trt_mask]
            row0 = g.iloc[idx]
            row_post = g.iloc[post_idx]

            n_14d = float(trt_g["n_applied_kg"].fillna(0.0).sum())
            ndvi_pre = float(row0["ndvi"])
            ndre_pre = float(row0["ndre"])
            ndvi_post = float(row_post["ndvi"])
            ndre_post = float(row_post["ndre"])

            episodes.append({
                "plot_id": pid,
                "farmer_id": row0["farmer_id"],
                "district": row0["district"],
                "taluka": row0["taluka"],
                "canonical_growth_stage": row0["canonical_growth_stage"],
                "anchor_date": str(row0["date"]),
                "post_date": str(row_post["date"]),
                "n_applied_14d_binary": int(n_14d > 0.0),
                "n_applied_14d_kg": round(n_14d, 3),
                "delta_ndvi": round(ndvi_post - ndvi_pre, 6),
                "delta_ndre": round(ndre_post - ndre_pre, 6),
                "ndvi_pre": ndvi_pre,
                "ndre_pre": ndre_pre,
                "rain_sum_pre14d": float(pre_g["rainfall_mm"].fillna(0.0).sum()),
                "irrigation_sum_pre14d": float(pre_g["irrigation_liters_per_acre_winsorized"].fillna(0.0).sum()),
                "tmax_mean_pre14d": float(pre_g["t_max"].mean()) if pre_g["t_max"].notna().any() else np.nan,
                "vpd_mean_pre14d": float(pre_g["vpd"].mean()) if pre_g["vpd"].notna().any() else np.nan,
                "day_after_planting_dap": float(row0["day_after_planting_dap"]),
                "stage_ordinal": int(row0["stage_ordinal"]),
                "farm_area_acre": float(row0["farm_area_acre"]),
                "elevation_m": float(row0["elevation_m"]),
                "soil_lab_available": int(row0["soil_lab_available"]),
            })
            last_anchor_dt = t0

    return pd.DataFrame(episodes)


def build_c3_pest_exploratory_panel(
    df: pd.DataFrame | None = None,
    config: MLConfig | None = None,
    step_days: int = 14,
) -> pd.DataFrame:
    """Build C3 exploratory panel: Irrigation in [t0+1..t0+7] -> Pest alert in [t0+8..t0+21]."""
    raw = df if df is not None else _prepare_daily_panel(config)
    active = raw[(raw["is_pre_planting"] == 0) & (raw["date"] >= "2026-01-01")]
    alert_farmers = set(
        active.loc[active["pest_valid_sugarcane_alert"] == 1, "farmer_id"].unique()
    )
    active = active[active["farmer_id"].isin(alert_farmers)]
    episodes: list[dict] = []

    for pid, grp in active.groupby("plot_id", sort=False):
        g = grp.sort_values("date_dt").reset_index(drop=True)
        dates = g["date_dt"].to_numpy()
        last_anchor_dt = None

        for idx in range(len(g)):
            t0 = dates[idx]
            if last_anchor_dt is not None and (t0 - last_anchor_dt) < np.timedelta64(step_days, "D"):
                continue

            pre_mask = (dates >= t0 - np.timedelta64(6, "D")) & (dates <= t0)
            trt_mask = (dates >= t0 + np.timedelta64(1, "D")) & (dates <= t0 + np.timedelta64(7, "D"))
            out_mask = (dates >= t0 + np.timedelta64(8, "D")) & (dates <= t0 + np.timedelta64(21, "D"))
            if np.sum(trt_mask) < 5 or np.sum(out_mask) < 10:
                continue

            pre_g = g.iloc[pre_mask]
            trt_g = g.iloc[trt_mask]
            out_g = g.iloc[out_mask]
            row0 = g.iloc[idx]

            irrig_7d = float(trt_g["irrigation_liters_per_acre_winsorized"].fillna(0.0).sum())
            pest_out = int(out_g["pest_valid_sugarcane_alert"].fillna(0).sum() > 0)

            episodes.append({
                "plot_id": pid,
                "farmer_id": row0["farmer_id"],
                "district": row0["district"],
                "taluka": row0["taluka"],
                "canonical_growth_stage": row0["canonical_growth_stage"],
                "anchor_date": str(row0["date"]),
                "irrig_applied_7d": int(irrig_7d > 0.0),
                "pest_alert_next_8_21d": pest_out,
                "t_max_pre": float(pre_g["t_max"].mean()) if pre_g["t_max"].notna().any() else np.nan,
                "h_max_pre": float(pre_g["h_max"].mean()) if pre_g["h_max"].notna().any() else np.nan,
                "lw_max_pre": float(pre_g["lw_max"].mean()) if pre_g["lw_max"].notna().any() else np.nan,
                "vpd_pre": float(pre_g["vpd"].mean()) if pre_g["vpd"].notna().any() else np.nan,
                "rain_sum_pre7d": float(pre_g["rainfall_mm"].fillna(0.0).sum()),
                "sm_min1_pre": float(pre_g["sm_min1_clean"].mean()) if pre_g["sm_min1_clean"].notna().any() else np.nan,
                "day_after_planting_dap": float(row0["day_after_planting_dap"]),
                "stage_ordinal": int(row0["stage_ordinal"]),
                "elevation_m": float(row0["elevation_m"]),
            })
            last_anchor_dt = t0

    return pd.DataFrame(episodes)
