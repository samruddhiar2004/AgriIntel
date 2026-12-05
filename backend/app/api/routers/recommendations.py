"""Module 05 (Recommendation Intelligence & Agronomist Review) APIs."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Query

from backend.app.api.deps import get_repo, get_store, require_roles
from backend.app.core.exceptions import ResourceNotFoundError
from backend.app.db.repository import OperationalRepository
from backend.app.schemas.common import AgronomistReviewRequest, AgronomistReviewResponse
from backend.app.services.data_store import AgriDataStore

router = APIRouter(prefix="/api/v1/recommendations", tags=["Recommendation Intelligence"])


def _merge_review_state(
    rec: dict[str, Any], db_reviews: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    merged = dict(rec)
    fid = rec["farmer_id"]
    if fid in db_reviews:
        rv = db_reviews[fid]
        merged["agronomist_review"] = {
            **rec["agronomist_review"],
            "review_status": rv["review_status"],
            "agronomist_notes": rv["agronomist_notes"],
            "modified_action": rv["modified_action"],
            "reviewed_by": rv["reviewed_by"],
            "reviewed_at": rv["reviewed_at"],
        }
    return merged


@router.get("/triage")
def get_recommendation_triage(
    priority: str | None = None,
    district: str | None = None,
    review_status: str | None = None,
    limit: int = Query(default=50, ge=1, le=250),
    store: AgriDataStore = Depends(get_store),
    repo: OperationalRepository = Depends(get_repo),
) -> dict[str, Any]:
    db_reviews = repo.get_all_reviews()
    items = []
    status_counts: dict[str, int] = {}

    for rec in store.farmer_recommendations:
        merged = _merge_review_state(rec, db_reviews)
        st = merged["agronomist_review"]["review_status"]
        status_counts[st] = status_counts.get(st, 0) + 1

        if priority and merged["overall_priority"] != priority:
            continue
        if district and merged["district"] != district:
            continue
        if review_status and st != review_status:
            continue

        items.append({
            "farmer_id": merged["farmer_id"],
            "district": merged["district"],
            "taluka": merged["taluka"],
            "cluster_label": merged["cluster_label"],
            "overall_priority": merged["overall_priority"],
            "data_quality": merged["data_quality"],
            "top_rule": merged["recommendations"][0] if merged["recommendations"] else None,
            "rule_count": len(merged["recommendations"]),
            "agronomist_review": merged["agronomist_review"],
        })

    prio_rank = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    items.sort(key=lambda x: (prio_rank.get(x["overall_priority"], 9), x["farmer_id"]))
    return {
        "population_triage": store.population_triage,
        "live_review_status_counts": status_counts,
        "total_matching": len(items),
        "items": items[:limit],
    }


@router.get("/rules")
def get_agronomic_rules_catalog(store: AgriDataStore = Depends(get_store)) -> dict[str, Any]:
    return store.agronomic_rules


@router.get("/farmers/{farmer_id}")
def get_farmer_recommendations(
    farmer_id: str,
    store: AgriDataStore = Depends(get_store),
    repo: OperationalRepository = Depends(get_repo),
) -> dict[str, Any]:
    rec = store.rec_by_farmer.get(farmer_id)
    if not rec:
        raise ResourceNotFoundError("Farmer", farmer_id)
    db_reviews = repo.get_all_reviews()
    return _merge_review_state(rec, db_reviews)


@router.post("/farmers/{farmer_id}/review", response_model=AgronomistReviewResponse)
def submit_agronomist_review(
    farmer_id: str,
    payload: AgronomistReviewRequest,
    user: dict[str, Any] = Depends(require_roles("agronomist", "admin")),
    store: AgriDataStore = Depends(get_store),
    repo: OperationalRepository = Depends(get_repo),
) -> AgronomistReviewResponse:
    if farmer_id not in store.rec_by_farmer:
        raise ResourceNotFoundError("Farmer", farmer_id)

    saved = repo.upsert_review(
        farmer_id=farmer_id,
        review_status=payload.review_status,
        agronomist_notes=payload.agronomist_notes,
        modified_action=payload.modified_action,
        reviewed_by=user["username"],
    )
    repo.add_audit_log(
        actor_username=user["username"],
        actor_role=user["role"],
        action="SUBMIT_AGRONOMIST_REVIEW",
        target_resource=f"farmer:{farmer_id}",
        details=f"status={payload.review_status}",
    )
    return AgronomistReviewResponse(**saved)
