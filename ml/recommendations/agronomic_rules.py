"""Expert-Approved Agronomic Rules Library (Strictly Separate from ML Models).

All rules are deterministic, versioned, and auditable. They never generate
unsupported fertilizer or irrigation dosage prescriptions; instead, they trigger
targeted scouting, sensor/soil verification, or agronomist review actions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

RULESET_VERSION = "agronomic-rules-v1.0"


@dataclass(frozen=True)
class AgronomicRule:
    rule_id: str
    category: str
    priority: str
    title: str
    trigger_description: str
    recommended_action: str
    requires_agronomist_signoff: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


AGRONOMIC_RULES_CATALOG: dict[str, AgronomicRule] = {
    "RULE_ACUTE_MOISTURE_HEAT_CHECK": AgronomicRule(
        rule_id="RULE_ACUTE_MOISTURE_HEAT_CHECK",
        category="IRRIGATION_AND_HEAT_STRESS",
        priority="HIGH",
        title="Schedule Root-Zone Moisture & Drip Check",
        trigger_description=(
            "Observed canopy moisture stress (NDMI/MSI anomaly) OR high 7-day "
            "weather/moisture stress risk (>= 0.60) in active sugarcane stage."
        ),
        recommended_action=(
            "Inspect soil moisture probes and drip emitter uniformity in the field; "
            "evaluate irrigation scheduling with the agronomist without exceeding "
            "site-specific drip capacity."
        ),
        requires_agronomist_signoff=True,
    ),
    "RULE_PEST_SCOUTING_ALERT": AgronomicRule(
        rule_id="RULE_PEST_SCOUTING_ALERT",
        category="PEST_SURVEILLANCE",
        priority="HIGH",
        title="Targeted Field Pest Scouting Recommended",
        trigger_description=(
            "Elevated 7-day pest alert propensity (>= 0.55) or high recent valid "
            "sugarcane pest alert density (>= 30 logged alerts)."
        ),
        recommended_action=(
            "Conduct physical field scouting for dominant regional sugarcane pests "
            "(Mosaic, Woolly Aphid, Borers, Mites) before selecting any crop protection action."
        ),
        requires_agronomist_signoff=True,
    ),
    "RULE_CANOPY_VIGOR_LAG_AUDIT": AgronomicRule(
        rule_id="RULE_CANOPY_VIGOR_LAG_AUDIT",
        category="CROP_NUTRITION_AND_VIGOR",
        priority="MEDIUM",
        title="Investigate Canopy Vigor Lag vs Same-Stage Peers",
        trigger_description=(
            "Observed NDVI falls below same-stage 10th percentile or declined >= 0.12 "
            "between consecutive satellite passes."
        ),
        recommended_action=(
            "Verify soil fertility records, root health, and water distribution against "
            "matched peer farms; consult agronomist before any nutrient intervention."
        ),
        requires_agronomist_signoff=True,
    ),
    "RULE_SOIL_LAB_TESTING_GAP": AgronomicRule(
        rule_id="RULE_SOIL_LAB_TESTING_GAP",
        category="DATA_QUALITY_AND_DIAGNOSTICS",
        priority="MEDIUM",
        title="Collect Baseline Soil Lab Sample",
        trigger_description="Farmer plot has 0 soil laboratory measurements (pH, N, P, K missing).",
        recommended_action=(
            "Collect soil lab test (pH, EC, Organic Carbon, Available N/P/K) before "
            "formulating nutrient management adjustments."
        ),
        requires_agronomist_signoff=False,
    ),
    "RULE_SATELLITE_COVERAGE_GAP": AgronomicRule(
        rule_id="RULE_SATELLITE_COVERAGE_GAP",
        category="DATA_QUALITY_AND_MONITORING",
        priority="LOW",
        title="Rely on Ground Scouting (No Satellite Passes Observed)",
        trigger_description="Plot has 0 valid cloud-free satellite observations.",
        recommended_action=(
            "Perform periodic visual canopy inspection; avoid remote-sensing-based "
            "adjustments until valid satellite passes are acquired."
        ),
        requires_agronomist_signoff=False,
    ),
    "RULE_ROUTINE_MONITORING": AgronomicRule(
        rule_id="RULE_ROUTINE_MONITORING",
        category="ROUTINE_ADVISORY",
        priority="LOW",
        title="Maintain Current Drip & Scouting Cadence",
        trigger_description="No acute stress, pest propensity spike, or canopy anomaly detected.",
        recommended_action=(
            "Continue routine telemetry logging, weekly field walk, and stage-appropriate "
            "crop monitoring."
        ),
        requires_agronomist_signoff=False,
    ),
}


def evaluate_agronomic_rules(facts: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate deterministic agronomic rules on verified plot/farmer facts."""
    triggered: list[dict[str, Any]] = []

    def _add(rule_id: str, trigger_evidence: str) -> None:
        rule = AGRONOMIC_RULES_CATALOG[rule_id].to_dict()
        rule["ruleset_version"] = RULESET_VERSION
        rule["trigger_evidence"] = trigger_evidence
        triggered.append(rule)

    stress_prob = facts.get("weather_moisture_stress_prob_7d")
    crop_flags = facts.get("crop_anomaly_flags") or []
    has_moisture_flag = any(
        "NDMI" in f or "MSI" in f for f in crop_flags
    )
    if (stress_prob is not None and stress_prob >= 0.60) or has_moisture_flag:
        _add(
            "RULE_ACUTE_MOISTURE_HEAT_CHECK",
            f"stress_prob_7d={stress_prob}, crop_moisture_flags={has_moisture_flag}",
        )

    pest_prob = facts.get("pest_alert_risk_prob_7d")
    alert_count = int(facts.get("valid_sugarcane_pest_alert_count") or 0)
    if (pest_prob is not None and pest_prob >= 0.55) or alert_count >= 30:
        _add(
            "RULE_PEST_SCOUTING_ALERT",
            f"pest_prob_7d={pest_prob}, historical_valid_alerts={alert_count}",
        )

    has_ndvi_lag = any(
        "LOW_NDVI" in f or "SHARP_NDVI_DROP" in f for f in crop_flags
    )
    if has_ndvi_lag:
        _add(
            "RULE_CANOPY_VIGOR_LAG_AUDIT",
            f"crop_flags={[f for f in crop_flags if 'NDVI' in f]}",
        )

    if not facts.get("soil_lab_available", True):
        _add("RULE_SOIL_LAB_TESTING_GAP", "soil_lab_available=False")

    if facts.get("crop_condition_status") == "NO_SATELLITE_DATA":
        _add("RULE_SATELLITE_COVERAGE_GAP", "satellite_obs_count=0")

    if not triggered:
        _add("RULE_ROUTINE_MONITORING", "All monitored thresholds within normal range")

    return triggered
