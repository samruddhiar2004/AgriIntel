"""FastAPI unit and API integration tests across all 7 modular routers."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.api.deps import get_repo
from backend.app.core.config import Settings, settings
from backend.app.db.repository import OperationalRepository
from backend.app.main import create_app


@pytest.fixture()
def client(tmp_path: Path):
    test_settings = Settings(
        app_name=settings.app_name,
        app_version=settings.app_version,
        repo_root=settings.repo_root,
        processed_dir=settings.processed_dir,
        artifacts_dir=settings.artifacts_dir,
        database_url="sqlite:///local_test",
        sqlite_fallback_path=tmp_path / "test_app.db",
        jwt_secret_key="test-secret-key",
        jwt_algorithm="HS256",
        jwt_expire_minutes=30,
        cors_origins=("http://localhost:5173",),
    )
    test_repo = OperationalRepository(test_settings)
    app = create_app()
    app.dependency_overrides[get_repo] = lambda: test_repo
    with TestClient(app) as tc:
        yield tc


def _login(client: TestClient, username: str, password: str) -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_and_dashboard_endpoints(client: TestClient) -> None:
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    dash = client.get("/api/v1/reports/dashboard")
    assert dash.status_code == 200
    body = dash.json()
    assert body["scope"]["farmer_count"] == 204
    assert body["scope"]["plot_count"] == 211
    assert body["scope"]["observation_count"] == 45492


def test_farmers_directory_profile_and_history_zero_pii(client: TestClient) -> None:
    res = client.get("/api/v1/farmers?page=1&page_size=10")
    assert res.status_code == 200
    data = res.json()
    assert data["total_farmers"] == 204
    assert len(data["items"]) == 10
    first_fid = data["items"][0]["farmer_id"]
    assert "Farmer_Name" not in data["items"][0]
    assert "Mobile_Number" not in data["items"][0]

    prof = client.get(f"/api/v1/farmers/{first_fid}")
    assert prof.status_code == 200
    assert prof.json()["profile"]["farmer_id"] == first_fid

    hist = client.get(f"/api/v1/farmers/{first_fid}/history?limit=15")
    assert hist.status_code == 200
    assert hist.json()["returned_rows"] <= 15

    missing = client.get("/api/v1/farmers/NON_EXISTENT_ID")
    assert missing.status_code == 404


def test_predictive_causal_and_crop_apis(client: TestClient) -> None:
    pred = client.get("/api/v1/predictive/overview")
    assert pred.status_code == 200
    assert "P3_weather_moisture_stress_7d" in pred.json()

    high = client.get("/api/v1/predictive/high-risk?risk_type=stress&limit=5")
    assert high.status_code == 200
    assert len(high.json()["items"]) == 5

    causal = client.get("/api/v1/causal/experiments")
    assert causal.status_code == 200
    assert "C1_irrigation_to_ndmi" in causal.json()["experiments"]

    wif = client.post(
        "/api/v1/causal/what-if",
        json={"experiment_id": "C1_irrigation_to_ndmi", "growth_stage": "Germination", "baseline_sm_min1": 40.0},
    )
    assert wif.status_code == 200
    assert wif.json()["estimated_cate"] is not None

    crop = client.get("/api/v1/crop/overview")
    assert crop.status_code == 200
    assert crop.json()["summary"]["measurement_completeness"]["total_farm_plot_days"] == 45492


def test_auth_rbac_and_agronomist_review_workflow(client: TestClient) -> None:
    # Unauthenticated review must be rejected
    fid = client.get("/api/v1/farmers?page=1&page_size=1").json()["items"][0]["farmer_id"]
    unauth = client.post(
        f"/api/v1/recommendations/farmers/{fid}/review",
        json={"review_status": "APPROVED", "agronomist_notes": "Checked"},
    )
    assert unauth.status_code == 401

    # Analyst cannot approve recommendations (403)
    analyst_hdrs = _login(client, "analyst", "AgriAnalyst#2026")
    forbidden = client.post(
        f"/api/v1/recommendations/farmers/{fid}/review",
        headers=analyst_hdrs,
        json={"review_status": "APPROVED", "agronomist_notes": "Checked"},
    )
    assert forbidden.status_code == 403

    # Agronomist CAN approve recommendations and persist state
    agro_hdrs = _login(client, "agronomist", "AgriAgro#2026")
    ok = client.post(
        f"/api/v1/recommendations/farmers/{fid}/review",
        headers=agro_hdrs,
        json={"review_status": "APPROVED", "agronomist_notes": "Verified drip uniformity"},
    )
    assert ok.status_code == 200
    assert ok.json()["review_status"] == "APPROVED"
    assert ok.json()["reviewed_by"] == "agronomist"

    rec = client.get(f"/api/v1/recommendations/farmers/{fid}")
    assert rec.status_code == 200
    assert rec.json()["agronomist_review"]["review_status"] == "APPROVED"

    # Admin system status & audit log
    admin_hdrs = _login(client, "admin", "AgriAdmin#2026")
    sys_resp = client.get("/api/v1/admin/system-status", headers=admin_hdrs)
    assert sys_resp.status_code == 200
    assert sys_resp.json()["farmers_loaded"] == 204
    assert len(sys_resp.json()["audit_logs"]) >= 1
