"""Leakage-free temporal feature builders and satellite-pass window alignment.

All functions operate strictly on causal (t and t-k) observations so that
Phase 3 (Predictive) and Phase 4 (Causal) pipelines share one verified,
zero-leakage feature engineering layer.
"""

from __future__ import annotations

from datetime import date
from typing import Any


def build_lagged_plot_features(
    plot_rows_sorted: list[dict[str, Any]],
    windows: tuple[int, ...] = (3, 7, 14),
) -> list[dict[str, Any]]:
    """Compute strictly backward-looking rolling features for one sorted plot timeline.

    Expects `plot_rows_sorted` ordered chronologically by `date` (ISO YYYY-MM-DD).
    Uses only observations at index j <= i (never future j > i) and handles missing
    values cleanly without fabrication.
    """
    if not plot_rows_sorted:
        return []

    dates = [date.fromisoformat(r["date"]) for r in plot_rows_sorted]
    enriched: list[dict[str, Any]] = []

    for i, row in enumerate(plot_rows_sorted):
        cur_d = dates[i]
        feat: dict[str, Any] = {
            "plot_id": row["plot_id"],
            "farmer_id": row["farmer_id"],
            "date": row["date"],
            "day_after_planting_dap": row.get("day_after_planting_dap"),
            "canonical_growth_stage": row.get("canonical_growth_stage"),
            "is_pre_planting": row.get("is_pre_planting"),
        }

        # Last observed NDVI prior to or on day t (strictly <= i, with staleness days)
        last_ndvi: float | None = None
        last_ndmi: float | None = None
        last_sat_age: int | None = None
        for j in range(i, -1, -1):
            if plot_rows_sorted[j].get("ndvi") is not None:
                last_ndvi = float(plot_rows_sorted[j]["ndvi"])
                ndmi_v = plot_rows_sorted[j].get("ndmi")
                last_ndmi = float(ndmi_v) if ndmi_v is not None else None
                last_sat_age = (cur_d - dates[j]).days
                break

        feat["ndvi_last_observed"] = last_ndvi
        feat["ndmi_last_observed"] = last_ndmi
        feat["days_since_satellite_obs"] = last_sat_age

        # Backward calendar-day rolling windows [t - (w-1), t]
        for w in windows:
            rain_vals: list[float] = []
            irrig_vals: list[float] = []
            tmax_vals: list[float] = []
            vpd_vals: list[float] = []
            sm1_vals: list[float] = []
            n_vals: list[float] = []

            for j in range(i, -1, -1):
                delta = (cur_d - dates[j]).days
                if delta >= w:
                    break
                r = plot_rows_sorted[j]
                if r.get("rainfall_mm") is not None:
                    rain_vals.append(float(r["rainfall_mm"]))
                if r.get("irrigation_liters_per_acre_winsorized") is not None:
                    irrig_vals.append(float(r["irrigation_liters_per_acre_winsorized"]))
                if r.get("t_max") is not None:
                    tmax_vals.append(float(r["t_max"]))
                if r.get("vpd") is not None:
                    vpd_vals.append(float(r["vpd"]))
                if r.get("sm_min1") is not None and not r.get("sensor_sm1_zero_flag"):
                    sm1_vals.append(float(r["sm_min1"]))
                if r.get("n_applied_kg") is not None:
                    n_vals.append(float(r["n_applied_kg"]))

            feat[f"rain_sum_{w}d"] = round(sum(rain_vals), 3) if rain_vals else None
            feat[f"irrigation_sum_{w}d"] = round(sum(irrig_vals), 2) if irrig_vals else 0.0
            feat[f"n_applied_sum_{w}d"] = round(sum(n_vals), 3) if n_vals else 0.0
            feat[f"tmax_mean_{w}d"] = (
                round(sum(tmax_vals) / len(tmax_vals), 3) if tmax_vals else None
            )
            feat[f"vpd_mean_{w}d"] = (
                round(sum(vpd_vals) / len(vpd_vals), 3) if vpd_vals else None
            )
            feat[f"sm_min1_mean_{w}d"] = (
                round(sum(sm1_vals) / len(sm1_vals), 3) if sm1_vals else None
            )

        enriched.append(feat)
    return enriched


def align_pre_post_satellite_window(
    plot_rows_sorted: list[dict[str, Any]],
    anchor_index: int,
    pre_lookback_days: int = 14,
    post_min_days: int = 7,
    post_max_days: int = 21,
) -> dict[str, Any] | None:
    """Find closest observed pre-anchor and post-anchor satellite passes.

    Used by Module 02 (Causal Intelligence) to align sparse satellite outcomes
    without fabricating intermediate NDVI/NDMI values.
    """
    if anchor_index < 0 or anchor_index >= len(plot_rows_sorted):
        return None

    dates = [date.fromisoformat(r["date"]) for r in plot_rows_sorted]
    t0 = dates[anchor_index]

    pre_row = None
    pre_lag = None
    for j in range(anchor_index, -1, -1):
        lag = (t0 - dates[j]).days
        if lag > pre_lookback_days:
            break
        if plot_rows_sorted[j].get("ndvi") is not None:
            pre_row = plot_rows_sorted[j]
            pre_lag = lag
            break

    post_row = None
    post_lead = None
    for j in range(anchor_index + 1, len(plot_rows_sorted)):
        lead = (dates[j] - t0).days
        if lead > post_max_days:
            break
        if lead >= post_min_days and plot_rows_sorted[j].get("ndvi") is not None:
            post_row = plot_rows_sorted[j]
            post_lead = lead
            break

    if pre_row is None or post_row is None:
        return None

    ndvi_pre = float(pre_row["ndvi"])
    ndvi_post = float(post_row["ndvi"])
    ndmi_pre = float(pre_row["ndmi"]) if pre_row.get("ndmi") is not None else None
    ndmi_post = float(post_row["ndmi"]) if post_row.get("ndmi") is not None else None

    return {
        "anchor_date": t0.isoformat(),
        "pre_date": pre_row["date"],
        "post_date": post_row["date"],
        "pre_lag_days": pre_lag,
        "post_lead_days": post_lead,
        "ndvi_pre": ndvi_pre,
        "ndvi_post": ndvi_post,
        "delta_ndvi": round(ndvi_post - ndvi_pre, 6),
        "ndmi_pre": ndmi_pre,
        "ndmi_post": ndmi_post,
        "delta_ndmi": (
            round(ndmi_post - ndmi_pre, 6)
            if (ndmi_pre is not None and ndmi_post is not None)
            else None
        ),
    }
