"""Leakage-free feature matrix and target construction for Predictive Intelligence.

Tasks supported:
- P1: Next-7-day sugarcane pest alert occurrence (`target_pest_alert_next_7d`)
- P2: Sugarcane pest-family classification conditional on alert (`target_pest_family`)
- P3: Next-7-day acute weather / soil-moisture stress risk (`target_stress_next_7d`)
- P4: Unsupervised multivariate crop & sensor anomaly features
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ml.config import MLConfig
from ml.data.loader import assert_no_pii_columns

# Columns strictly prohibited in Predictive ML feature matrices (leakage or PII)
FORBIDDEN_LEAKAGE_SUBSTRINGS: tuple[str, ...] = (
    "pest_",
    "Pest_",
    "target_",
    "Target_Yield",
    "Initial Year Yield",
    "Final Year Yield",
)

STAGE_ORDINAL_MAP: dict[str, int] = {
    "Germination": 1,
    "Tillering": 2,
    "Grand Growth": 3,
    "Ripening & Maturity": 4,
}

BASE_MODEL_FEATURES: list[str] = [
    # Crop & plot context
    "day_after_planting_dap",
    "stage_ordinal",
    "farm_area_acre",
    "elevation_m",
    # Current-day weather & soil sensors (<= t)
    "t_min",
    "t_max",
    "temp_range",
    "h_min",
    "h_max",
    "lw_max",
    "vpd",
    "gdd",
    "et",
    "rainfall_mm",
    "st_min_clean",
    "st_max_clean",
    "sm_min1_clean",
    "sm_max1",
    "sm_min2",
    "sm_max2",
    # Strictly backward rolling weather/moisture/management windows [t-6..t], [t-13..t]
    "rain_sum_7d",
    "rain_sum_14d",
    "tmax_mean_7d",
    "vpd_mean_7d",
    "hmax_mean_7d",
    "lwmax_mean_7d",
    "et_sum_7d",
    "sm_min1_mean_7d",
    "sm_min1_delta_7d",
    "irrigation_sum_7d",
    "irrigation_sum_14d",
    "n_applied_sum_14d",
    # Strictly backward/same-day last observed satellite vegetation (no future lookahead)
    "ndvi_last_observed",
    "ndmi_last_observed",
    "msi_last_observed",
    "days_since_satellite_obs",
    # Soil lab properties (missingness explicitly flagged; imputed per-fold only)
    "soil_lab_available",
    "soil_ph",
    "available_nitrogen_kg_ha",
    "available_phosphorus_kg_ha",
    "available_potassium_kg_ha",
]

ANOMALY_FEATURES: list[str] = [
    "t_max",
    "t_min",
    "h_max",
    "vpd",
    "et",
    "rainfall_mm",
    "sm_min1_clean",
    "sm_min2",
    "ndvi_last_observed",
    "ndmi_last_observed",
    "msi_last_observed",
    "day_after_planting_dap",
]


def assert_no_leakage_columns(feature_cols: Iterable[str]) -> None:
    """Raise ValueError if any PII or post-outcome/pest leakage column is present."""
    cols = list(feature_cols)
    assert_no_pii_columns(cols)
    bad = [
        c
        for c in cols
        if any(sub in c for sub in FORBIDDEN_LEAKAGE_SUBSTRINGS)
    ]
    if bad:
        raise ValueError(f"Potential target/label leakage columns detected: {bad}")


def _add_plot_temporal_features(grp: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking features & strictly future 7d targets per plot."""
    g = grp.sort_values("date_dt").copy()
    # Reindex to daily calendar per plot so rolling(7D) & forward 7D windows are exact calendar days
    full_idx = pd.date_range(g["date_dt"].min(), g["date_dt"].max(), freq="D")
    g = g.set_index("date_dt").reindex(full_idx)
    g.index.name = "date_dt"

    # Keep mask of actual observed rows
    observed_mask = g["plot_id"].notna()

    # Clean SM_min1 (mask corrupted zero sensor glitches)
    sm1_flag = g["sensor_sm1_zero_flag"].fillna(0).astype(int) == 1
    g["sm_min1_clean"] = np.where(sm1_flag, np.nan, g["sm_min1"])
    g["temp_range"] = g["t_max"] - g["t_min"]

    # Strictly backward rolling features (closed="both" includes <= t only)
    g["rain_sum_7d"] = g["rainfall_mm"].rolling(7, min_periods=1).sum()
    g["rain_sum_14d"] = g["rainfall_mm"].rolling(14, min_periods=1).sum()
    g["tmax_mean_7d"] = g["t_max"].rolling(7, min_periods=2).mean()
    g["vpd_mean_7d"] = g["vpd"].rolling(7, min_periods=2).mean()
    g["hmax_mean_7d"] = g["h_max"].rolling(7, min_periods=2).mean()
    g["lwmax_mean_7d"] = g["lw_max"].rolling(7, min_periods=2).mean()
    g["et_sum_7d"] = g["et"].rolling(7, min_periods=2).sum()
    g["sm_min1_mean_7d"] = g["sm_min1_clean"].rolling(7, min_periods=2).mean()
    g["sm_min1_delta_7d"] = g["sm_min1_clean"] - g["sm_min1_clean"].shift(7)

    irrig_filled = g["irrigation_liters_per_acre_winsorized"].fillna(0.0)
    g["irrigation_sum_7d"] = irrig_filled.rolling(7, min_periods=1).sum()
    g["irrigation_sum_14d"] = irrig_filled.rolling(14, min_periods=1).sum()
    n_filled = g["n_applied_kg"].fillna(0.0)
    g["n_applied_sum_14d"] = n_filled.rolling(14, min_periods=1).sum()

    # Strictly causal forward-fill of LAST observed satellite values (<= t only)
    g["ndvi_last_observed"] = g["ndvi"].ffill()
    g["ndmi_last_observed"] = g["ndmi"].ffill()
    g["msi_last_observed"] = g["msi"].ffill()

    sat_obs_date = pd.Series(
        np.where(g["ndvi"].notna(), g.index, pd.NaT), index=g.index
    ).ffill()
    g["days_since_satellite_obs"] = (
        (g.index - sat_obs_date).dt.days.astype(float)
    )

    # Strictly FUTURE targets on (t+1 .. t+7)
    valid_alert = g["pest_valid_sugarcane_alert"].fillna(0.0)
    # Sum over [t+1 .. t+7] via reversed rolling on shifted series
    future_alert_sum = (
        valid_alert.shift(-1).iloc[::-1].rolling(7, min_periods=1).sum().iloc[::-1]
    )
    # Count how many observed days exist in t+1..t+7 to avoid right-censored edge bias
    obs_int = observed_mask.astype(float)
    future_obs_count = (
        obs_int.shift(-1).iloc[::-1].rolling(7, min_periods=1).sum().iloc[::-1]
    )
    g["future_7d_obs_count"] = future_obs_count
    g["target_pest_alert_next_7d"] = np.where(
        future_obs_count >= 5, (future_alert_sum > 0).astype(float), np.nan
    )

    # Physical weather / moisture stress in (t+1 .. t+7):
    # Acute heat+VPD dry spell OR root-zone moisture deficit (< 35%)
    future_tmax_max = (
        g["t_max"].shift(-1).iloc[::-1].rolling(7, min_periods=3).max().iloc[::-1]
    )
    future_vpd_mean = (
        g["vpd"].shift(-1).iloc[::-1].rolling(7, min_periods=3).mean().iloc[::-1]
    )
    future_rain_sum = (
        g["rainfall_mm"].shift(-1).iloc[::-1].rolling(7, min_periods=3).sum().iloc[::-1]
    )
    future_sm1_min = (
        g["sm_min1_clean"].shift(-1).iloc[::-1].rolling(7, min_periods=3).min().iloc[::-1]
    )

    heat_vpd_stress = (future_tmax_max >= 38.0) & (future_vpd_mean >= 2.0) & (future_rain_sum < 5.0)
    moisture_deficit = future_sm1_min < 35.0
    has_future_telemetry = future_tmax_max.notna() | future_sm1_min.notna()
    g["target_stress_next_7d"] = np.where(
        (future_obs_count >= 5) & has_future_telemetry,
        (heat_vpd_stress | moisture_deficit).astype(float),
        np.nan,
    )

    out = g[observed_mask].reset_index()
    return out


def build_predictive_feature_frame(config: MLConfig | None = None) -> pd.DataFrame:
    """Load curated Phase 1 Parquet and return leakage-verified modeling DataFrame."""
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
    df["stage_ordinal"] = df["canonical_growth_stage"].map(STAGE_ORDINAL_MAP).fillna(0).astype(int)
    df["soil_lab_available"] = df["soil_lab_available"].astype(int)
    df["is_pre_planting"] = df["is_pre_planting"].astype(int)

    parts = [_add_plot_temporal_features(grp) for _, grp in df.groupby("plot_id", sort=False)]
    feat_df = pd.concat(parts, ignore_index=True)
    feat_df["date"] = feat_df["date_dt"].dt.strftime("%Y-%m-%d")
    assert_no_leakage_columns(BASE_MODEL_FEATURES)
    return feat_df
