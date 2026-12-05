# Phase 7 — Recommendation Intelligence (Module 05) Report

**Status:** Completed & Validated  
**Pipeline Entrypoint:** `python -m ml.recommendations.pipeline`  
**Ruleset Version:** `agronomic-rules-v1.0` (`ml/recommendations/agronomic_rules.py`)  
**Artifacts Directory:** `data/artifacts/recommendations/`

---

## 1. Architecture & Scientific Safeguards

1. **Strict Separation of Rules & ML:** Expert agronomic rules (`AGRONOMIC_RULES_CATALOG`) live in `ml/recommendations/agronomic_rules.py` independently of ML training weights.
2. **Evidence Provenance Separation:** Every farmer recommendation record separates:
   - `observed_summary` (Module 04 telemetry, satellite status, anomaly flags)
   - `predictive_ml_summary` (Module 01 calibrated risk probabilities + SHAP drivers + explicit caveat)
   - `causal_ml_comparison` (Module 02 population ATE/95% CI + individualized CATE + `yield_causal_claim = NOT_AVAILABLE`)
   - `similar_peer_farmers` (Module 03 top-3 matched peer profiles)
   - `recommendations` (triggered deterministic rules)
3. **Zero Unsupported Prescriptions:** Rules trigger field scouting, moisture/drip inspections, soil lab sampling, and peer comparisons — never invented fertilizer kg/ha or irrigation liter/acre prescriptions.
4. **Agronomist Review Mechanism:** High/Medium agronomic action rules default to `PENDING_REVIEW` (`114` farmers requiring sign-off), ready for Phase 8 PostgreSQL persistence.

---

## 2. Population Triage Summary (`population_triage.json`, $N_f = 204$)

| Priority Tier | Farmer Count | Notes |
|---|---|---|
| **HIGH** | **93** | Acute moisture/heat stress or elevated pest scouting alert |
| **MEDIUM** | **57** | Canopy vigor lag vs same-stage peers or baseline soil-lab testing gap |
| **LOW** | **54** | Routine monitoring or ground-scouting satellite gap |
| **Pending Agronomist Review** | **114** | Actionable advisories awaiting agronomist approval/modification |

**Rule Trigger Breakdown:**
- `RULE_PEST_SCOUTING_ALERT`: `76` farmers
- `RULE_SOIL_LAB_TESTING_GAP`: `53` farmers
- `RULE_ROUTINE_MONITORING`: `53` farmers
- `RULE_CANOPY_VIGOR_LAG_AUDIT`: `46` farmers
- `RULE_ACUTE_MOISTURE_HEAT_CHECK`: `25` farmers
- `RULE_SATELLITE_COVERAGE_GAP`: `22` farmers
