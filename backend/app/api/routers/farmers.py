"""Farmer Directory & Module 03 (Farmer Intelligence) APIs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from backend.app.api.deps import get_store
from backend.app.core.exceptions import ResourceNotFoundError
from backend.app.schemas.common import PaginatedFarmersResponse
from backend.app.services.data_store import AgriDataStore

router = APIRouter(prefix="/api/v1/farmers", tags=["Farmers & Farmer Intelligence"])


@router.get("/filters")
def get_filter_options(store: AgriDataStore = Depends(get_store)) -> dict[str, Any]:
    return store.filter_options


@router.get("/benchmarks")
def get_farmer_benchmarks(store: AgriDataStore = Depends(get_store)) -> dict[str, Any]:
    return {
        "cluster_summary": store.cluster_summary,
        "regional_benchmarks": store.regional_benchmarks,
    }


@router.get("", response_model=PaginatedFarmersResponse)
def list_farmers(
    district: str | None = None,
    taluka: str | None = None,
    sugar_factory: str | None = None,
    cluster_id: int | None = None,
    soil_lab_available: bool | None = None,
    priority: str | None = None,
    q: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=250),
    store: AgriDataStore = Depends(get_store),
) -> PaginatedFarmersResponse:
    items = []
    q_low = q.lower().strip() if q else None

    for f in store.farmer_profiles:
        if district and f.get("district") != district:
            continue
        if taluka and f.get("taluka") != taluka:
            continue
        if sugar_factory and f.get("sugar_factory") != sugar_factory:
            continue
        if cluster_id is not None and f.get("cluster_id") != cluster_id:
            continue
        if soil_lab_available is not None and f.get("soil_lab_available") != soil_lab_available:
            continue

        fid = f["farmer_id"]
        rec = store.rec_by_farmer.get(fid, {})
        risk = store.farmer_risk_by_id.get(fid, {})
        f_priority = rec.get("overall_priority", "LOW")
        if priority and f_priority != priority:
            continue

        if q_low:
            hay = " ".join(
                str(v or "") for v in (fid, f.get("district"), f.get("taluka"), f.get("sugar_factory"), f.get("cluster_label"))
            ).lower()
            if q_low not in hay:
                continue

        items.append({
            "farmer_id": fid,
            "is_blank_farmer_id": f["is_blank_farmer_id"],
            "plot_count": f["plot_count"],
            "district": f["district"],
            "taluka": f["taluka"],
            "sugar_factory": f["sugar_factory"],
            "total_farm_area_acre": f["total_farm_area_acre"],
            "soil_lab_available": f["soil_lab_available"],
            "observation_count": f["observation_count"],
            "satellite_obs_count": f["satellite_obs_count"],
            "mean_observed_ndvi": f["mean_observed_ndvi"],
            "irrigation_event_count": f["irrigation_event_count"],
            "fertilizer_event_count": f["fertilizer_event_count"],
            "valid_sugarcane_pest_alert_count": f["valid_sugarcane_pest_alert_count"],
            "cluster_id": f["cluster_id"],
            "cluster_label": f["cluster_label"],
            "overall_priority": f_priority,
            "max_pest_risk_prob_7d": risk.get("max_pest_risk_prob_7d"),
            "max_stress_risk_prob_7d": risk.get("max_stress_risk_prob_7d"),
        })

    total_farmers = len(items)
    total_plots = sum(int(i["plot_count"]) for i in items)
    total_obs = sum(int(i["observation_count"]) for i in items)
    start = (page - 1) * page_size
    end = start + page_size

    return PaginatedFarmersResponse(
        total_farmers=total_farmers,
        total_plots_in_filter=total_plots,
        total_observations_in_filter=total_obs,
        page=page,
        page_size=page_size,
        items=items[start:end],
    )


@router.get("/{farmer_id}")
def get_farmer_profile(
    farmer_id: str,
    store: AgriDataStore = Depends(get_store),
) -> dict[str, Any]:
    profile = store.profiles_by_id.get(farmer_id)
    if not profile:
        raise ResourceNotFoundError("Farmer", farmer_id)

    return {
        "profile": profile,
        "risk_summary": store.farmer_risk_by_id.get(farmer_id),
        "plot_risks": [
            store.plot_risk_by_id[p["plot_id"]]
            for p in profile.get("plots", [])
            if p["plot_id"] in store.plot_risk_by_id
        ],
        "causal_cate": store.cate_by_farmer.get(farmer_id),
        "crop_conditions": [
            store.crop_by_plot[p["plot_id"]]
            for p in profile.get("plots", [])
            if p["plot_id"] in store.crop_by_plot
        ],
    }


@router.get("/{farmer_id}/history")
def get_farmer_history(
    farmer_id: str,
    plot_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = Query(default=200, ge=1, le=1000),
    store: AgriDataStore = Depends(get_store),
) -> dict[str, Any]:
    if farmer_id not in store.profiles_by_id:
        raise ResourceNotFoundError("Farmer", farmer_id)

    df = store.filter_daily(
        farmer_id=farmer_id,
        plot_id=plot_id,
        date_from=date_from,
        date_to=date_to,
    ).sort_values(["date", "plot_id"])

    cols = [
        "plot_id", "date", "day_after_planting_dap", "canonical_growth_stage",
        "t_min", "t_max", "h_max", "vpd", "et", "rainfall_mm",
        "sm_min1", "sm_max1", "ndvi", "evi", "ndmi", "ndre", "msi",
        "irrigation_liters_per_acre_winsorized", "irrigation_outlier_flag",
        "input_name", "n_applied_kg", "p_applied_kg", "k_applied_kg",
        "pest_valid_sugarcane_alert", "pest_family", "pest_risk_raw",
    ]
    sub = df[cols].tail(limit)
    return {
        "farmer_id": farmer_id,
        "total_matching_rows": int(len(df)),
        "returned_rows": int(len(sub)),
        "records": store.df_records_safe(sub),
    }
