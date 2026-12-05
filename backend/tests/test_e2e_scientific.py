"""Phase 10: End-to-End Scientific, Non-Fabrication, PII & RBAC Validation Tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.deps import get_repo
from backend.app.core.config import Settings, settings
from backend.app.db.repository import OperationalRepository
from backend.app.main import create_app

PII_KEYS = {
    "Farmer_Name",
    "farmer_name",
    "Mobile_Number",
    "mobile_number",
    "mobile_number_raw",
    "Latitude",
    "Longitude",
    "latitude_raw",
    "longitude_raw",
}


def _contains_forbidden_keys(obj) -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in PII_KEYS:
                found.append(k)
            found.extend(_contains_forbidden_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_contains_forbidden_keys(item))
    return found


@pytest.fixture()
def client(tmp_path: Path):
    test_settings = Settings(
        app_name=settings.app_name,
        app_version=settings.app_version,
        repo_root=settings.repo_root,
        processed_dir=settings.processed_dir,
        artifacts_dir=settings.artifacts_dir,
        database_url="sqlite:///local_e2e",
        sqlite_fallback_path=tmp_path / "e2e_app.db",
        jwt_secret_key="e2e-test-secret",
        jwt_algorithm="HS256",
        jwt_expire_minutes=30,
        cors_origins=("http://localhost:5173",),
    )
    repo = OperationalRepository(test_settings)
    app = create_app()
    app.dependency_overrides[get_repo] = lambda: repo
    with TestClient(app) as tc:
        yield tc


def test_zero_pii_across_all_public_analytical_endpoints(client: TestClient) -> None:
    sample_fid = client.get("/api/v1/farmers?page=1&page_size=1").json()["items"][0]["farmer_id"]
    profile_resp = client.get(f"/api/v1/farmers/{sample_fid}").json()
    sample_pid = profile_resp["profile"]["plots"][0]["plot_id"]

    endpoints = [
        "/api/v1/reports/dashboard",
        "/api/v1/reports/dashboard?district=Pune",
        "/api/v1/reports/analytics",
        "/api/v1/reports/model-performance",
        "/api/v1/farmers?page=1&page_size=25",
        "/api/v1/farmers/benchmarks",
        f"/api/v1/farmers/{sample_fid}",
        f"/api/v1/farmers/{sample_fid}/history?limit=10",
        "/api/v1/predictive/overview",
        "/api/v1/predictive/high-risk?risk_type=pest&limit=10",
        f"/api/v1/predictive/farmers/{sample_fid}",
        "/api/v1/causal/experiments",
        f"/api/v1/causal/farmers/{sample_fid}",
        "/api/v1/crop/overview",
        f"/api/v1/crop/farmers/{sample_fid}",
        f"/api/v1/crop/plots/{sample_pid}/timeseries?limit=20",
        "/api/v1/recommendations/triage?limit=20",
        "/api/v1/recommendations/rules",
        f"/api/v1/recommendations/farmers/{sample_fid}",
    ]
    for ep in endpoints:
        r = client.get(ep)
        assert r.status_code == 200, f"Endpoint failed: {ep}"
        leaked = _contains_forbidden_keys(r.json())
        assert not leaked, f"PII keys {leaked} found in {ep}"


def test_non_fabrication_for_no_satellite_and_soil_missing_farmers(client: TestClient) -> None:
    # Find a farmer with soil_lab_available=false and 0 satellite obs
    res = client.get("/api/v1/farmers?soil_lab_available=false&page=1&page_size=60").json()
    assert res["total_farmers"] == 53
    no_sat = next((f for f in res["items"] if f["satellite_obs_count"] == 0), None)
    assert no_sat is not None
    assert no_sat["mean_observed_ndvi"] is None

    crop = client.get(f"/api/v1/crop/farmers/{no_sat['farmer_id']}").json()
    assert crop["plots"][0]["crop_condition_status"] == "NO_SATELLITE_DATA"
    assert crop["plots"][0]["latest_ndvi"] is None

    rec = client.get(f"/api/v1/recommendations/farmers/{no_sat['farmer_id']}").json()
    rule_ids = {r["rule_id"] for r in rec["recommendations"]}
    assert "RULE_SOIL_LAB_TESTING_GAP" in rule_ids
    assert "RULE_SATELLITE_COVERAGE_GAP" in rule_ids


def test_full_admin_user_creation_and_agronomist_review_lifecycle(client: TestClient) -> None:
    admin_tok = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "AgriAdmin#2026"},
    ).json()["access_token"]
    admin_h = {"Authorization": f"Bearer {admin_tok}"}

    # Admin creates a second agronomist account
    new_u = client.post(
        "/api/v1/auth/users",
        headers=admin_h,
        json={
            "username": "agro_field_1",
            "full_name": "Field Agronomist One",
            "role": "agronomist",
            "password": "FieldPass#2026",
        },
    )
    assert new_u.status_code == 201

    # New agronomist logs in and modifies a recommendation
    agro_tok = client.post(
        "/api/v1/auth/login",
        json={"username": "agro_field_1", "password": "FieldPass#2026"},
    ).json()["access_token"]
    agro_h = {"Authorization": f"Bearer {agro_tok}"}

    fid = client.get("/api/v1/farmers?page=1&page_size=1").json()["items"][0]["farmer_id"]
    mod = client.post(
        f"/api/v1/recommendations/farmers/{fid}/review",
        headers=agro_h,
        json={
            "review_status": "MODIFIED",
            "modified_action": "Flush drip laterals and re-check soil probe at 15 cm.",
            "agronomist_notes": "Confirmed emitter clogging in plot corner.",
        },
    )
    assert mod.status_code == 200
    assert mod.json()["review_status"] == "MODIFIED"
    assert mod.json()["reviewed_by"] == "agro_field_1"

    triage = client.get("/api/v1/recommendations/triage?review_status=MODIFIED").json()
    assert triage["live_review_status_counts"].get("MODIFIED") == 1
    assert triage["items"][0]["farmer_id"] == fid
