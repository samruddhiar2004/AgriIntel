"""Module 02 (Causal Intelligence) APIs."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np
from fastapi import APIRouter, Depends

from backend.app.api.deps import get_store
from backend.app.core.exceptions import ResourceNotFoundError
from backend.app.schemas.common import WhatIfRequest
from backend.app.services.data_store import AgriDataStore
from ml.predictive.dataset_builder import STAGE_ORDINAL_MAP

router = APIRouter(prefix="/api/v1/causal", tags=["Causal Intelligence"])

_STAGE_DEFAULT_DAP: dict[str, float] = {
    "Germination": 20.0,
    "Tillering": 75.0,
    "Grand Growth": 180.0,
    "Ripening & Maturity": 300.0,
}


@router.get("/experiments")
def get_causal_experiments(store: AgriDataStore = Depends(get_store)) -> dict[str, Any]:
    return store.causal_summary


@router.get("/farmers/{farmer_id}")
def get_farmer_causal_profile(
    farmer_id: str,
    store: AgriDataStore = Depends(get_store),
) -> dict[str, Any]:
    if farmer_id not in store.profiles_by_id:
        raise ResourceNotFoundError("Farmer", farmer_id)
    return {
        "farmer_id": farmer_id,
        "cate_summary": store.cate_by_farmer.get(farmer_id),
        "yield_claim_status": "NOT_AVAILABLE (actual yield columns are 100% empty)",
    }


@router.post("/what-if")
def run_what_if_simulation(
    payload: WhatIfRequest,
    store: AgriDataStore = Depends(get_store),
) -> dict[str, Any]:
    """Estimate individualized CATE response for user-specified field conditions."""
    exp = store.causal_summary.get("experiments", {}).get(payload.experiment_id)
    if not exp:
        raise ResourceNotFoundError("CausalExperiment", payload.experiment_id)

    dap = _STAGE_DEFAULT_DAP.get(payload.growth_stage, 180.0)
    farm_area = 1.5
    vpd = 1.3
    rain_14d = 10.0
    irrig_14d = 300000.0
    tmax = 32.5
    hmax = 86.0

    if payload.farmer_id:
        prof = store.profiles_by_id.get(payload.farmer_id)
        if not prof:
            raise ResourceNotFoundError("Farmer", payload.farmer_id)
        farm_area = float(prof.get("total_farm_area_acre") or farm_area)
        vpd = float(prof.get("mean_vpd") or vpd)
        tmax = float(prof.get("mean_tmax") or tmax)

    model_path = store.settings.artifacts_dir / "causal" / f"{payload.experiment_id}_model.joblib"
    estimated_cate: float | None = None
    if model_path.exists():
        bundle = joblib.load(model_path)
        est = bundle["estimator"]
        if payload.experiment_id == "C1_irrigation_to_ndmi":
            x_vec = np.array([[dap, vpd, payload.baseline_sm_min1, payload.baseline_ndmi, farm_area]])
        elif payload.experiment_id == "C2_nitrogen_to_ndvi":
            x_vec = np.array([[dap, payload.baseline_ndvi, rain_14d, irrig_14d, farm_area]])
        else:
            x_vec = np.array([[tmax, hmax, dap, payload.baseline_sm_min1]])

        if hasattr(est, "effect"):
            estimated_cate = float(np.asarray(est.effect(x_vec)).ravel()[0])
        else:
            estimated_cate = float(np.asarray(est.predict(x_vec)).ravel()[0])
    else:
        # Fallback to precomputed stage mean CATE when .joblib model isn't trained locally yet
        stage_match = next(
            (s for s in exp.get("heterogeneity_by_stage", []) if s.get("stage") == payload.growth_stage),
            None,
        )
        if stage_match:
            estimated_cate = float(stage_match["mean_cate"])

    pop_ate = exp["estimates"]["causal_forest_rlearner"]["ate"]
    pop_ci = exp["estimates"]["causal_forest_rlearner"]["ci_95"]

    return {
        "experiment_id": payload.experiment_id,
        "farmer_id": payload.farmer_id,
        "inputs": payload.model_dump(),
        "estimated_cate": round(estimated_cate, 6) if estimated_cate is not None else None,
        "population_ate": pop_ate,
        "population_ci_95": pop_ci,
        "confidence_level": exp["confidence_level"],
        "disclaimer": (
            "Observational CATE simulation conditioned on pre-treatment covariates. "
            "Population 95% CI spans zero; interpret as directional stage/moisture sensitivity, "
            "not a guaranteed yield effect."
        ),
    }
