"""Unit and governance tests for Phase 7 Recommendation Intelligence."""

from __future__ import annotations

import json

from ml.config import MLConfig
from ml.recommendations.agronomic_rules import (
    AGRONOMIC_RULES_CATALOG,
    evaluate_agronomic_rules,
)


def test_agronomic_rules_trigger_without_dosage_prescriptions() -> None:
    facts = {
        "weather_moisture_stress_prob_7d": 0.72,
        "pest_alert_risk_prob_7d": 0.61,
        "valid_sugarcane_pest_alert_count": 10,
        "crop_anomaly_flags": ["LOW_NDVI_BELOW_STAGE_P10 (0.25 < 0.35)"],
        "crop_condition_status": "ANOMALOUS_STRESS",
        "soil_lab_available": False,
    }
    rules = evaluate_agronomic_rules(facts)
    ids = {r["rule_id"] for r in rules}
    assert "RULE_ACUTE_MOISTURE_HEAT_CHECK" in ids
    assert "RULE_PEST_SCOUTING_ALERT" in ids
    assert "RULE_CANOPY_VIGOR_LAG_AUDIT" in ids
    assert "RULE_SOIL_LAB_TESTING_GAP" in ids

    # Ensure no unsupported numeric fertilizer/irrigation prescription text appears
    for r in rules:
        text = r["recommended_action"].lower()
        assert "kg/ha" not in text
        assert "liters/acre" not in text


def test_routine_rule_when_no_risk_or_gap() -> None:
    rules = evaluate_agronomic_rules({
        "weather_moisture_stress_prob_7d": 0.12,
        "pest_alert_risk_prob_7d": 0.20,
        "valid_sugarcane_pest_alert_count": 2,
        "crop_anomaly_flags": [],
        "crop_condition_status": "NORMAL_OBSERVED",
        "soil_lab_available": True,
    })
    assert [r["rule_id"] for r in rules] == ["RULE_ROUTINE_MONITORING"]


def test_real_recommendation_artifacts_if_present() -> None:
    cfg = MLConfig.from_env()
    rec_path = cfg.artifacts_dir / "recommendations" / "farmer_recommendations.json"
    triage_path = cfg.artifacts_dir / "recommendations" / "population_triage.json"
    if not rec_path.exists():
        return

    recs = json.loads(rec_path.read_text(encoding="utf-8"))
    triage = json.loads(triage_path.read_text(encoding="utf-8"))
    assert len(recs) == 204
    assert triage["total_farmers"] == 204
    assert sum(triage["priority_counts"].values()) == 204
    # Verify evidence provenance separation
    sample = recs[0]
    assert set(sample["evidence_layers"].keys()) == {
        "observed_summary",
        "predictive_ml_summary",
        "causal_ml_comparison",
        "similar_peer_farmers",
    }
    assert sample["evidence_layers"]["causal_ml_comparison"]["yield_causal_claim"].startswith("NOT_AVAILABLE")
    assert set(AGRONOMIC_RULES_CATALOG.keys()) == set(triage["rule_trigger_counts"].keys())
