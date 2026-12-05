"""Reporting, Main Dashboard, Model Performance & Administration APIs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from backend.app.api.deps import get_repo, get_store, require_roles
from backend.app.db.repository import OperationalRepository
from backend.app.services.data_store import AgriDataStore

router = APIRouter(prefix="/api/v1", tags=["Reports, Model Performance & Admin"])


@router.get("/reports/dashboard")
def get_main_dashboard(
    district: str | None = None,
    taluka: str | None = None,
    store: AgriDataStore = Depends(get_store),
    repo: OperationalRepository = Depends(get_repo),
) -> dict[str, Any]:
    """Level 2 All-Farmer Main Dashboard payload with global spatial filtering."""
    filtered_profiles = [
        f
        for f in store.farmer_profiles
        if (not district or f.get("district") == district)
        and (not taluka or f.get("taluka") == taluka)
    ]
    fids = {f["farmer_id"] for f in filtered_profiles}

    ndvi_vals = [f["mean_observed_ndvi"] for f in filtered_profiles if f.get("mean_observed_ndvi") is not None]
    risk_rows = [r for r in store.farmer_risks if r["farmer_id"] in fids]
    crop_rows = [c for c in store.plot_crop_conditions if c["farmer_id"] in fids]
    recs = [r for r in store.farmer_recommendations if r["farmer_id"] in fids]
    db_reviews = repo.get_all_reviews()

    high_prio = sum(1 for r in recs if r["overall_priority"] == "HIGH")
    reviewed = sum(1 for fid in fids if fid in db_reviews and db_reviews[fid]["review_status"] in ("APPROVED", "MODIFIED", "REJECTED"))

    return {
        "scope": {
            "district": district or "ALL",
            "taluka": taluka or "ALL",
            "farmer_count": len(filtered_profiles),
            "plot_count": sum(int(f["plot_count"]) for f in filtered_profiles),
            "observation_count": sum(int(f["observation_count"]) for f in filtered_profiles),
        },
        "kpis": {
            "farmer_mean_ndvi": round(sum(ndvi_vals) / len(ndvi_vals), 4) if ndvi_vals else None,
            "ndvi_contributing_farmers": len(ndvi_vals),
            "soil_lab_available_farmers": sum(1 for f in filtered_profiles if f.get("soil_lab_available")),
            "high_pest_risk_farmers": sum(1 for r in risk_rows if (r.get("max_pest_risk_prob_7d") or 0) >= 0.60),
            "high_stress_risk_farmers": sum(1 for r in risk_rows if (r.get("max_stress_risk_prob_7d") or 0) >= 0.60),
            "anomalous_crop_plots": sum(1 for c in crop_rows if c.get("crop_condition_status") == "ANOMALOUS_STRESS"),
            "high_priority_recommendations": high_prio,
            "agronomist_reviewed_count": reviewed,
        },
        "monthly_timeline": store.eda_summary.get("monthly_timeline", []),
        "spatial_by_district": store.eda_summary.get("spatial_by_district", []),
        "pest_family_counts": store.eda_summary.get("pest_family_counts", {}),
        "cluster_distribution": [
            {
                "cluster_id": c["cluster_id"],
                "cluster_label": c["cluster_label"],
                "farmer_count": c["farmer_count"],
            }
            for c in store.cluster_summary.get("clusters", [])
        ],
        "triage_summary": store.population_triage,
        "filter_options": store.filter_options,
    }


@router.get("/reports/analytics")
def get_analytics_report(store: AgriDataStore = Depends(get_store)) -> dict[str, Any]:
    return {
        "data_quality": store.quality_report,
        "eda": store.eda_summary,
        "regional_benchmarks": store.regional_benchmarks,
        "triage": store.population_triage,
    }


@router.get("/reports/model-performance")
def get_model_performance(store: AgriDataStore = Depends(get_store)) -> dict[str, Any]:
    return {
        "predictive_models": store.predictive_summary,
        "causal_experiments": store.causal_summary,
        "farmer_clustering": store.cluster_summary,
    }


@router.get("/admin/system-status")
def get_admin_system_status(
    _: dict[str, Any] = Depends(require_roles("admin")),
    store: AgriDataStore = Depends(get_store),
    repo: OperationalRepository = Depends(get_repo),
) -> dict[str, Any]:
    return {
        "api_version": store.settings.app_version,
        "operational_db_backend": repo.backend_kind,
        "curated_rows_loaded": int(len(store.daily_df)),
        "farmers_loaded": len(store.farmer_profiles),
        "plots_loaded": len(store.dim_plots),
        "pii_protection_active": True,
        "raw_csv_immutable": True,
        "audit_logs": repo.list_audit_logs(limit=40),
    }
