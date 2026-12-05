# Phase 6 — Crop Intelligence (Module 04) Report

**Status:** Completed & Validated  
**Pipeline Entrypoint:** `python -m ml.crop.pipeline`  
**Artifacts Directory:** `data/artifacts/crop/`  
**Scope:** Sugarcane (`Co 86032`), `210` active plots (`45,492` farm plot-days), `11` satellite vegetation indices (`NDVI`, `EVI`, `NDWI`, `RECI`, `NDRE`, `NDMI`, `LSWI`, `SAVI`, `MSI`, `TGI`, `CIG`).

---

## 1. Measurement Completeness & Non-Fabrication Audit (`crop_summary.json`)

| Measurement Domain | Observed / Valid Days | Missing / Unlogged Days | Transparency Rule |
|---|---|---|---|
| **Satellite Indices (11 bands)** | **5,609** (`12.33%`) | **39,883** (`87.67%`) | `22` active plots have `0` satellite passes and are flagged `NO_SATELLITE_DATA` (never interpolated) |
| **Weather Telemetry (`T_max`, `VPD`, `ET`)** | **42,757** (`93.99%`) | **2,735** (`6.01%`) | Per-plot weather coverage % surfaced in UI/API |
| **Root-Zone Soil Moisture (`SM_min1_clean`)** | **42,436** (`93.28%`) | **3,056** (`6.72%`) | `258` sensor-zero glitches masked cleanly |
| **Soil Lab Properties** | **35,346** (`77.70%`) | **10,146** (`22.30%`) | `151` farmers populated vs `53` missing |
| **Irrigation Events** | **8,566** (`18.83%`) | `36,926` (no event logged) | Event-log cadence, not sensor dropout |

---

## 2. Growth-Stage & 30-Day DAP Vegetation Curves

- Computed full mean, median, p25, and p75 statistics across all `11` indices for all `5` phenological stages (`Pre-Planting`, `Germination`, `Tillering`, `Grand Growth`, `Ripening & Maturity`) and **`13` DAP bins** (`Pre-Planting (<0)` through `366+`).
- Observed stage progression (`NDVI` mean / `NDMI` mean / `MSI` mean):
  - `Germination` (`249` sat obs, `46` farmers): `0.3109` / `0.0350` / `1.7198`
  - `Tillering` (`1,265` sat obs, `121` farmers): `0.3897` / `0.0931` / `1.4955`
  - `Grand Growth` (`3,246` sat obs, `180` farmers): `0.5286` / `0.2079` / `1.2652`
  - `Ripening & Maturity` (`756` sat obs, `67` farmers): `0.6189` / `0.2896` / `1.1717`

---

## 3. Plot-Level Crop Condition Anomalies (`plot_crop_conditions.json`)

Comparing each active plot's latest observed satellite pass against its **same-stage peer distribution** (`NDVI < p10`, `NDMI < p10`, `MSI > p90`, or sharp pass-to-pass `ΔNDVI <= -0.12`):
- **`139`** plots: `NORMAL_OBSERVED`
- **`49`** plots: `ANOMALOUS_STRESS` (with specific diagnostic flags and exact observed values)
- **`22`** plots: `NO_SATELLITE_DATA` (explicitly marked `NO_SATELLITE_PASS_OBSERVED`)
