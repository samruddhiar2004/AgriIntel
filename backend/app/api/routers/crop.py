"""Module 04 (Crop Intelligence) APIs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from backend.app.api.deps import get_store
from backend.app.core.exceptions import ResourceNotFoundError
from backend.app.services.data_store import AgriDataStore

router = APIRouter(prefix="/api/v1/crop", tags=["Crop Intelligence"])


@router.get("/overview")
def get_crop_overview(store: AgriDataStore = Depends(get_store)) -> dict[str, Any]:
    return {
        "summary": store.crop_summary,
        "anomalous_plots": [
            p for p in store.plot_crop_conditions if p["crop_condition_status"] == "ANOMALOUS_STRESS"
        ],
        "no_satellite_plots_count": sum(
            1 for p in store.plot_crop_conditions if p["crop_condition_status"] == "NO_SATELLITE_DATA"
        ),
    }


@router.get("/farmers/{farmer_id}")
def get_farmer_crop_status(
    farmer_id: str,
    store: AgriDataStore = Depends(get_store),
) -> dict[str, Any]:
    if farmer_id not in store.profiles_by_id:
        raise ResourceNotFoundError("Farmer", farmer_id)
    plots = [p for p in store.plot_crop_conditions if p["farmer_id"] == farmer_id]
    return {
        "farmer_id": farmer_id,
        "plots": plots,
        "vegetation_indices_tracked": store.crop_summary.get("vegetation_indices_tracked", []),
    }


@router.get("/plots/{plot_id}/timeseries")
def get_plot_timeseries(
    plot_id: str,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = Query(default=365, ge=1, le=1000),
    store: AgriDataStore = Depends(get_store),
) -> dict[str, Any]:
    if plot_id not in store.plots_by_id:
        raise ResourceNotFoundError("Plot", plot_id)

    df = store.filter_daily(plot_id=plot_id, date_from=date_from, date_to=date_to).sort_values("date")
    cols = [
        "date", "day_after_planting_dap", "canonical_growth_stage", "is_pre_planting",
        "t_min", "t_max", "h_max", "vpd", "gdd", "et", "rainfall_mm",
        "sm_min1", "sm_max1", "sm_min2", "sm_max2", "sensor_sm1_zero_flag",
        "satellite_observed_flag", "ndvi", "evi", "ndwi", "reci", "ndre", "ndmi",
        "lswi", "savi", "msi", "tgi", "cig",
        "irrigation_event_flag", "irrigation_liters_per_acre_winsorized",
        "fertilizer_event_flag", "n_applied_kg", "pest_valid_sugarcane_alert", "pest_family",
    ]
    sub = df[cols].tail(limit)
    return {
        "plot_id": plot_id,
        "plot_metadata": store.plots_by_id[plot_id],
        "crop_condition": store.crop_by_plot.get(plot_id),
        "total_rows": int(len(df)),
        "missing_satellite_note": "Null satellite index values indicate days with no cloud-free overpass (never interpolated).",
        "timeseries": store.df_records_safe(sub),
    }
