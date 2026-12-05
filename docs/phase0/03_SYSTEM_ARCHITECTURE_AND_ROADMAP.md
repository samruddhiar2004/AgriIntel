# Phase 0 — System Architecture, Folder Structure, Development Roadmap & Checklist

---

## 7. Proposed Five-Module & Two-Level Architecture

AgriIntel separates **offline/HPC-compatible ML pipelines**, **PostgreSQL operational & analytical storage**, **FastAPI modular APIs**, and a **React + TypeScript + Plotly UI**.

```mermaid
flowchart TB
    RAW["data/raw/HUB_FARMERS_DAILY_DATA.csv (Read-Only)"] --> ETL["Phase 1: Data Engineering (ml/data/)"]
    ETL --> CUR["Curated Parquet / Feature Store (data/processed/)"]
    CUR --> DB[("PostgreSQL (App + Curated Summaries + Predictions + Reviews)")]

    CUR --> M1["Module 01: Predictive Intelligence (Sklearn/XGB/CatBoost/IF + SHAP)"]
    CUR --> M2["Module 02: Causal Intelligence (DoWhy + EconML DML / Causal Forest)"]
    CUR --> M3["Module 03: Farmer Intelligence (Clustering + Similarity + Benchmarks)"]
    CUR --> M4["Module 04: Crop Intelligence (DAP + Satellite + Weather + Soil)"]

    M1 & M2 & M3 & M4 --> MLF["MLflow Tracking & Model Registry (mlruns/ -> Azure Blob)"]
    M1 & M2 & M3 & M4 --> M5["Module 05: Recommendation Intelligence + Expert Agronomic Rules"]
    M5 --> DB

    DB --> API["FastAPI Backend (7 Modular Routers + Pydantic + RBAC/PII Masking)"]
    MLF --> API
    API --> UI["React + Vite + TypeScript + Tailwind + Plotly (10 Pages)"]
```

### 7.1 Two-Level Analytical Contract (Enforced Across All 5 Modules)
Every API and UI view distinguishes **Farmer Count ($N_f$)**, **Plot Count ($N_p$)**, and **Observation Count ($N_o$)**, and supports global filters (`farmer_id`, `district`, `taluka`, `sugar_factory`, `date_from`, `date_to`, `crop_growth_stage`):
- **Level 1 — Individual Farmer / Plot**: Driven by `Farmer_ID` (+ `plot_id` selector for the 6 multi-plot farmers), showing chronological telemetry, missing-data gaps explicitly marked, calibrated farmer-specific risk predictions, SHAP local explanations, individual CATE what-if estimates, peer matches, and agronomist-reviewed recommendations.
- **Level 2 — All-Farmer Population**: Population KPIs (aggregated **per farmer/plot first** before cross-farmer averaging so high-frequency farmers do not bias means), Taluka/District comparisons, cluster distributions, population ATE/CATE heterogeneity, and high-attention cohort triage.

### 7.2 Five Intelligence Modules Summary
1. **Module 01 — Predictive Intelligence**: Pest alert incidence (`P1`), pest-family risk (`P2`), weather/soil-moisture stress (`P3`), Isolation Forest anomaly detection (`P4`), model leaderboard, calibration curves, global & local SHAP.
2. **Module 02 — Causal Intelligence**: Interactive causal DAG viewer, treatment/outcome definitions (`C1`, `C2`, `C3`), DoWhy identification summary, EconML ATE & CATE distributions, what-if intervention simulator, and refutation test results.
3. **Module 03 — Farmer Intelligence**: Anonymized Farmer Directory, multi-plot profiles, K-Means/hierarchical segmentation on farmer-aggregated complete-case features (with soil-missing cohort handled transparently), cosine/Mahalanobis peer similarity, Taluka/District/Factory comparisons.
4. **Module 04 — Crop Intelligence**: DAP timeline (`-251` to `+451`, clearly separating pre-planting from active crop), 11 satellite vegetation indices (highlighting observed vs cloud-gap dates), weather/VPD/ET/GDD trends, soil moisture depth 1 & 2, and crop condition anomalies.
5. **Module 05 — Recommendation Intelligence**: Strictly separates **(a) Observed Conditions**, **(b) ML Risk Predictions**, **(c) Validated Causal Estimates**, and **(d) Expert-Approved Agronomic Rules**. Includes confidence/data-quality badges and an Agronomist Review (`Pending / Approved / Modified / Rejected`) audit trail.

### 7.3 PII & Governance Layer
- `Farmer_Name`, `Mobile_Number`, raw `Latitude`, and raw `Longitude` are **never** passed to ML training matrices and **never** returned unmasked in public/analytics endpoints.
- Role-based access (`admin`, `agronomist`, `analyst`) controls masked vs authorized operational views; coordinates are rounded/aggregated to Taluka/District centroids in analytics views.

---

## 8. Backend, ML & Frontend Folder Structure

```text
iot-module/
├── README.md
├── DEVELOPMENT_PROGRESS.md
├── requirements.txt
├── .env.example                          # Created in Phase 1/8 (no secrets committed)
├── data/
│   ├── raw/
│   │   └── HUB_FARMERS_DAILY_DATA.csv    # Read-only source dataset
│   ├── processed/                        # Phase 1 curated Parquet & schema reports
│   └── artifacts/                        # Local model/SHAP/causal artifacts (Azure Blob compatible)
├── docs/
│   ├── phase0/                           # Phase 0 deliverables (current)
│   └── ...                               # Phase 1–12 design & validation docs
├── ml/                                   # Standalone, HPC-compatible Python ML package (no FastAPI/DB coupling)
│   ├── __init__.py
│   ├── config.py                         # Env-based paths, Azure Blob / MLflow URI abstractions
│   ├── data/
│   │   ├── audit.py
│   │   ├── preprocess.py                 # Canonical plot_id, date parsing, outlier/leakage guards
│   │   └── features.py                   # Lagged weather/soil/vegetation feature builders
│   ├── predictive/                       # Module 01 training & evaluation scripts
│   ├── causal/                           # Module 02 DoWhy + EconML pipelines
│   ├── farmer/                           # Module 03 segmentation & similarity engine
│   ├── crop/                             # Module 04 vegetation & anomaly analytics
│   ├── recommendations/                  # Module 05 rule engine + evidence fusion
│   └── hpc/                              # Phase 11 CLI runners & job specs
├── backend/                              # FastAPI application (Phase 8)
│   ├── app/
│   │   ├── main.py
│   │   ├── core/                         # Config, security/JWT, PII masking, exceptions
│   │   ├── db/                           # SQLAlchemy engine, models, Alembic migrations
│   │   ├── schemas/                      # Pydantic v2 request/response contracts
│   │   ├── services/                     # Business logic + artifact inference loaders
│   │   └── api/
│   │       └── routers/
│   │           ├── auth.py               # Authentication APIs
│   │           ├── farmers.py            # Farmer Directory & Farmer Intelligence APIs
│   │           ├── predictive.py         # Predictive ML APIs
│   │           ├── causal.py             # Causal ML APIs
│   │           ├── crop.py               # Crop Analytics APIs
│   │           ├── recommendations.py    # Recommendation & Agronomist Review APIs
│   │           └── reports.py            # Reporting, Model Performance & Admin APIs
│   └── tests/                            # Unit & FastAPI integration tests
└── frontend/                             # React + Vite + TypeScript + Tailwind + Plotly (Phase 9)
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    └── src/
        ├── api/                          # Typed API client
        ├── components/                   # Shared Sidebar, GlobalFilters, LevelToggle, PlotlyWrapper, StatusBadges
        ├── context/                      # Global filter & auth state
        └── pages/
            ├── DashboardPage.tsx         # 1. Main Dashboard (All-Farmer + Drill-Down)
            ├── PredictivePage.tsx        # 2. Predictive Intelligence
            ├── CausalPage.tsx            # 3. Causal Intelligence
            ├── FarmerIntelPage.tsx       # 4. Farmer Intelligence
            ├── CropIntelPage.tsx         # 5. Crop Intelligence
            ├── RecommendationsPage.tsx   # 6. Recommendation Intelligence
            ├── FarmerDirectoryPage.tsx   # 7. Farmer Directory
            ├── ReportsPage.tsx           # 8. Reports and Analytics
            ├── ModelPerformancePage.tsx  # 9. Model Performance
            └── AdminPage.tsx             # 10. Administration
```

---

## 9. Twelve-Phase Development Roadmap

| Phase | Scope & Key Deliverables | Validation Gate |
|---|---|---|
| **0** | Repo inspection, dataset audit, missing/duplicate/feature reports, ML & causal feasibility, architecture | **Current Phase** — User review & approval |
| **1** | Data engineering (`ml/data/`): date parsing, `plot_id` generation, `Satki - Hub Ws` quarantine, stage normalization, irrigation outlier flags, PII separation, curated Parquet | Unit tests on row conservation (`45,865` accounted), zero leakage, schema invariants |
| **2** | Exploratory Data Analysis: farmer vs observation distributions, seasonal weather/NDVI curves, missingness & correlation diagnostics | Reproducible EDA report & charts verified against raw counts |
| **3** | Predictive Intelligence (`ml/predictive/`): `P1`–`P4` pipelines, LogReg/RF/XGBoost/CatBoost, Isolation Forest, SHAP, MLflow | Farmer-grouped & chronological CV metrics; zero leakage check |
| **4** | Causal Intelligence (`ml/causal/`): DAGs, DoWhy + EconML DML/Causal Forest (`C1`–`C3`), what-if curves, refutation tests | All refutation checks logged; limitations documented |
| **5** | Farmer Intelligence (`ml/farmer/`): farmer-aggregated features, K-Means segmentation, peer similarity, Taluka/District benchmarks | Silhouette/stability checks; no fabricated rankings |
| **6** | Crop Intelligence (`ml/crop/`): DAP growth curves, 11-index monitoring, environmental & anomaly summaries | Accurate missing-pass indicators |
| **7** | Recommendation Intelligence (`ml/recommendations/`): expert rule library + evidence fusion + review schema | Rules isolated from ML; zero unsupported prescriptions |
| **8** | FastAPI Backend + PostgreSQL: 7 routers, SQLAlchemy models, Alembic, JWT auth, PII masking | Pytest unit + API integration tests passing |
| **9** | React + Vite + TS + Tailwind + Plotly Frontend: 10 pages, sidebar, global filters, Level 1 & Level 2 views | Type-check, build, and API integration verified |
| **10** | End-to-End Testing & Documentation: scientific consistency, UI/API E2E, full docs | Full test suite green |
| **11** | HPC Integration Interfaces: standalone CLI runners, parallel sweep configs, portable artifact manifests | Dry-run reproducibility check |
| **12** | Azure Deployment Prep: Dockerfiles, Azure Blob/PostgreSQL/App config & deployment guide | Container build & healthcheck verified |

---

## 10. Phase 0 Completion Checklist

- [x] Inspected workspace (`c:\Sam's Work\iot-module`) and confirmed clean starting state (`data/raw/HUB_FARMERS_DAILY_DATA.csv` only).
- [x] Audited Python (`3.11.9`) & Node (`v24.19.0`) toolchain and identified missing Phase 3/4 packages (`dowhy`, `econml`, `catboost`, `mlflow`, `plotly`) and PostgreSQL CLI check needed before Phase 8.
- [x] Completed full 45,865-row × 93-column dataset audit without modifying raw CSV.
- [x] Produced Missing-Value Report distinguishing empty, constant, farmer-blockwise, event-sparse, satellite-cadence, and sensor dropouts.
- [x] Produced 93-column Feature Inventory mapped across Feature Groups A–I + `Date` with PII classifications.
- [x] Resolved `(Farmer_ID, Date)` duplicate root cause (6 multi-plot farmers + 1,453 blank-`Farmer_ID` rows including 1 weather station).
- [x] Evaluated Predictive ML feasibility & uncovered deterministic `Pest_name` -> `Pest_Risk` leakage + non-sugarcane alert noise + constant/empty yield targets.
- [x] Evaluated Causal ML feasibility & defined satellite-pass-aligned causal formulations (`C1`–`C3`) with DoWhy/EconML refutation requirements.
- [x] Designed Five-Module, Two-Level (Individual Farmer + All-Farmer) architecture, folder layout, 12-phase roadmap, `README.md`, `DEVELOPMENT_PROGRESS.md`, and `requirements.txt`.
- [ ] **Approval Gate:** Awaiting user sign-off to proceed to **Phase 1 (Data Engineering & Preprocessing)**.
