# Phase 8 — FastAPI Backend & PostgreSQL Integration Report

**Status:** Completed & Validated  
**App Entrypoint:** `uvicorn backend.app.main:app --reload`  
**Database Strategy:** SQLAlchemy 2.0 PostgreSQL ORM (`backend/app/db/models.py` + `postgres_ddl.sql`) with automatic local SQLite operational fallback (`data/agriintel_app.db`) when PostgreSQL is unavailable or Windows Application Control restricts SQLAlchemy Cython extensions locally.

---

## 1. Seven Modular FastAPI Routers Implemented

1. **`auth.py` (`/api/v1/auth`)**: JWT login (`PBKDF2-HMAC-SHA256`), `/me`, and `admin`-only user listing/creation (`admin`, `agronomist`, `analyst` RBAC roles).
2. **`farmers.py` (`/api/v1/farmers`)**: Global filter metadata (`/filters`), cluster & regional benchmarks (`/benchmarks`), paginated/searchable directory (`""`), Level 1 farmer profile (`/{farmer_id}`), and observation history (`/{farmer_id}/history`) with zero PII exposure.
3. **`predictive.py` (`/api/v1/predictive`)**: Model leaderboards, SHAP importances, Isolation Forest anomalies (`/overview`), population high-risk rankings (`/high-risk`), and Level 1 farmer/plot predictions + local SHAP (`/farmers/{farmer_id}`).
4. **`causal.py` (`/api/v1/causal`)**: Causal DAGs, ATE/CATE, overlap & refutations (`/experiments`), Level 1 CATE profile (`/farmers/{farmer_id}`), and live model-backed What-If simulation (`/what-if`).
5. **`crop.py` (`/api/v1/crop`)**: Completeness audit, stage & 30-day DAP curves (`/overview`), farmer crop status (`/farmers/{farmer_id}`), and plot-level telemetry/11-index timeseries (`/plots/{plot_id}/timeseries`) preserving nulls for missing satellite passes.
6. **`recommendations.py` (`/api/v1/recommendations`)**: Level 2 population triage (`/triage`), separated agronomic rules catalog (`/rules`), Level 1 evidence bundle (`/farmers/{farmer_id}`), and JWT/role-gated agronomist review persistence (`POST /farmers/{farmer_id}/review`).
7. **`reports.py` (`/api/v1/reports`, `/api/v1/admin`)**: Level 2 Main Dashboard (`/reports/dashboard`), Analytics Export (`/reports/analytics`), Model Performance (`/reports/model-performance`), and Admin System Status + Audit Logs (`/admin/system-status`).
