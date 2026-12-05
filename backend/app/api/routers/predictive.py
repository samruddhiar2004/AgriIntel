"""Module 01 (Predictive Intelligence) APIs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from backend.app.api.deps import get_store
from backend.app.core.exceptions import ResourceNotFoundError
from backend.app.services.data_store import AgriDataStore

router = APIRouter(prefix="/api/v1/predictive", tags=["Predictive Intelligence"])


@router.get("/overview")
def get_predictive_overview(store: AgriDataStore = Depends(get_store)) -> dict[str, Any]:
    return store.predictive_summary


@router.get("/high-risk")
def get_high_risk_farmers(
    risk_type: str = Query(default="stress", pattern="^(pest|stress|anomaly)$"),
    district: str | None = None,
    limit: int = Query(default=25, ge=1, le=250),
    store: AgriDataStore = Depends(get_store),
) -> dict[str, Any]:
    rows = store.farmer_risks
    if district:
        rows = [r for r in rows if r.get("district") == district]

    key_map = {
        "pest": "max_pest_risk_prob_7d",
        "stress": "max_stress_risk_prob_7d",
        "anomaly": "total_anomaly_days",
    }
    sort_key = key_map[risk_type]
    ranked = sorted(rows, key=lambda r: float(r.get(sort_key) or 0.0), reverse=True)
    return {
        "risk_type": risk_type,
        "total_farmers_in_scope": len(rows),
        "items": ranked[:limit],
    }


@router.get("/farmers/{farmer_id}")
def get_farmer_predictive_risk(
    farmer_id: str,
    store: AgriDataStore = Depends(get_store),
) -> dict[str, Any]:
    if farmer_id not in store.profiles_by_id:
        raise ResourceNotFoundError("Farmer", farmer_id)
    plots = [p for p in store.plot_risks if p["farmer_id"] == farmer_id]
    return {
        "farmer_id": farmer_id,
        "farmer_summary": store.farmer_risk_by_id.get(farmer_id),
        "plot_predictions": plots,
        "caveat": (
            "Pest alert probabilities reflect 7-day alert-trigger propensity among "
            "alert-covered farms; stress risk reflects physical weather/soil-moisture thresholds."
        ),
    }
