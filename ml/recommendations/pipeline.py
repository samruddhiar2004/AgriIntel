"""Phase 7: Recommendation Intelligence Evidence-Fusion Pipeline (Module 05).

Fuses outputs from Modules 01-04 with separated expert agronomic rules
(`ml/recommendations/agronomic_rules.py`), explicitly distinguishing:
- Observed Measurements (Module 04)
- Predictive ML Outputs (Module 01)
- Causal ML Estimates + Caveats (Module 02)
- Peer Context (Module 03)
- Expert Agronomic Rules & Agronomist Review Status
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.config import MLConfig
from ml.recommendations.agronomic_rules import (
    AGRONOMIC_RULES_CATALOG,
    RULESET_VERSION,
    evaluate_agronomic_rules,
)


def _compute_data_quality_indicator(
    farmer: dict[str, Any],
    crop_plot: dict[str, Any] | None,
) -> dict[str, Any]:
    """Quantify observation completeness transparently without fabricating values."""
    score = 0.0
    notes: list[str] = []

    if farmer.get("soil_lab_available"):
        score += 0.30
    else:
        notes.append("Soil lab profile missing (53-farmer cohort)")

    sat_cnt = int(farmer.get("satellite_obs_count") or 0)
    if sat_cnt >= 10:
        score += 0.35
    elif sat_cnt > 0:
        score += 0.18
        notes.append(f"Limited satellite passes ({sat_cnt})")
    else:
        notes.append("Zero satellite passes observed")

    weather_pct = float(crop_plot.get("weather_coverage_pct") or 0.0) if crop_plot else 0.0
    sm_pct = float(crop_plot.get("soil_moisture_coverage_pct") or 0.0) if crop_plot else 0.0
    if weather_pct >= 85.0 and sm_pct >= 80.0:
        score += 0.35
    elif weather_pct >= 50.0:
        score += 0.20
        notes.append(f"Partial sensor coverage (weather {weather_pct}%, soil moisture {sm_pct}%)")
    else:
        notes.append(f"Low sensor coverage (weather {weather_pct}%, soil moisture {sm_pct}%)")

    tier = "HIGH" if score >= 0.80 else ("MODERATE" if score >= 0.50 else "LOW")
    return {
        "data_quality_score": round(score, 2),
        "data_quality_tier": tier,
        "missingness_notes": notes,
    }


def _build_intervention_comparison(
    farmer_id: str,
    cate_row: dict[str, Any] | None,
    causal_summary: dict[str, Any],
) -> dict[str, Any]:
    """Summarize causal intervention comparison with strict scientific caveats."""
    exps = causal_summary.get("experiments", {})
    c1_ate = exps.get("C1_irrigation_to_ndmi", {}).get("estimates", {}).get("causal_forest_rlearner", {})
    c2_ate = exps.get("C2_nitrogen_to_ndvi", {}).get("estimates", {}).get("causal_forest_rlearner", {})

    return {
        "irrigation_intervention": {
            "population_ate_delta_ndmi": c1_ate.get("ate"),
            "population_ci_95": c1_ate.get("ci_95"),
            "farmer_estimated_cate_delta_ndmi": cate_row.get("c1_mean_cate_ndmi") if cate_row else None,
            "interpretation": (
                "Population ATE spans zero (no uniform effect across all drip-managed farms); "
                "individualized CATE reflects heterogeneous stage/moisture responsiveness."
            ),
        },
        "nitrogen_intervention": {
            "population_ate_delta_ndvi": c2_ate.get("ate"),
            "population_ci_95": c2_ate.get("ci_95"),
            "farmer_estimated_cate_delta_ndvi": cate_row.get("c2_mean_cate_ndvi") if cate_row else None,
            "interpretation": (
                "Population ATE is statistically null; fertilizer guidance relies on soil lab "
                "testing and agronomist review rather than an unsupported N dosage prescription."
            ),
        },
        "yield_causal_claim": "NOT_AVAILABLE (actual yield columns are 100% empty)",
    }


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def run_phase7_recommendation_pipeline(config: MLConfig | None = None) -> dict[str, Any]:
    """Fuse Modules 01-04 and Agronomic Rules into farmer & population recommendations."""
    cfg = config or MLConfig.from_env()
    rec_dir = cfg.artifacts_dir / "recommendations"
    rec_dir.mkdir(parents=True, exist_ok=True)

    farmer_profiles = _load_json(cfg.artifacts_dir / "farmer" / "farmer_profiles.json")
    plot_risks = _load_json(cfg.artifacts_dir / "predictive" / "plot_risk_summaries.json")
    plot_crops = _load_json(cfg.artifacts_dir / "crop" / "plot_crop_conditions.json")
    causal_summary = _load_json(cfg.artifacts_dir / "causal" / "causal_summary.json")
    farmer_cates = _load_json(cfg.artifacts_dir / "causal" / "farmer_cate_summaries.json")

    risk_by_plot = {r["plot_id"]: r for r in plot_risks}
    crop_by_plot = {c["plot_id"]: c for c in plot_crops}
    cate_by_farmer = {c["farmer_id"]: c for c in farmer_cates}

    farmer_recommendations: list[dict[str, Any]] = []
    rule_trigger_counts: dict[str, int] = {k: 0 for k in AGRONOMIC_RULES_CATALOG}

    for farmer in farmer_profiles:
        fid = farmer["farmer_id"]
        plots = farmer.get("plots", [])
        # Select primary or highest-risk active plot for headline summary, preserving all plots
        plot_details = []
        best_risk_row = None
        best_crop_row = None
        max_combined_risk = -1.0

        for p in plots:
            pid = p["plot_id"]
            r_row = risk_by_plot.get(pid)
            c_row = crop_by_plot.get(pid)
            combined = 0.0
            if r_row:
                combined = max(
                    float(r_row.get("pest_alert_risk_prob_7d") or 0.0),
                    float(r_row.get("weather_moisture_stress_prob_7d") or 0.0),
                )
            if combined >= max_combined_risk:
                max_combined_risk = combined
                best_risk_row = r_row
                best_crop_row = c_row
            plot_details.append({
                "plot_id": pid,
                "plot_label": p.get("plot_label"),
                "predictive_risk": r_row,
                "crop_condition": c_row,
            })

        facts = {
            "weather_moisture_stress_prob_7d": (
                best_risk_row.get("weather_moisture_stress_prob_7d") if best_risk_row else None
            ),
            "pest_alert_risk_prob_7d": (
                best_risk_row.get("pest_alert_risk_prob_7d") if best_risk_row else None
            ),
            "valid_sugarcane_pest_alert_count": farmer.get("valid_sugarcane_pest_alert_count", 0),
            "crop_anomaly_flags": (
                best_crop_row.get("anomaly_flags", []) if best_crop_row else []
            ),
            "crop_condition_status": (
                best_crop_row.get("crop_condition_status") if best_crop_row else "PRE_PLANTING_ONLY"
            ),
            "soil_lab_available": farmer.get("soil_lab_available", False),
        }

        triggered_rules = evaluate_agronomic_rules(facts)
        for tr in triggered_rules:
            rule_trigger_counts[tr["rule_id"]] = rule_trigger_counts.get(tr["rule_id"], 0) + 1

        dq = _compute_data_quality_indicator(farmer, best_crop_row)
        cate_row = cate_by_farmer.get(fid)
        interventions = _build_intervention_comparison(fid, cate_row, causal_summary)

        priorities = [r["priority"] for r in triggered_rules]
        overall_priority = "HIGH" if "HIGH" in priorities else ("MEDIUM" if "MEDIUM" in priorities else "LOW")
        needs_review = any(r["requires_agronomist_signoff"] for r in triggered_rules)

        farmer_recommendations.append({
            "farmer_id": fid,
            "district": farmer["district"],
            "taluka": farmer["taluka"],
            "cluster_label": farmer["cluster_label"],
            "overall_priority": overall_priority,
            "data_quality": dq,
            "evidence_layers": {
                "observed_summary": {
                    "observation_count": farmer["observation_count"],
                    "satellite_obs_count": farmer["satellite_obs_count"],
                    "mean_observed_ndvi": farmer["mean_observed_ndvi"],
                    "irrigation_events_per_100d": farmer["irrigation_events_per_100d"],
                    "fertilizer_events_per_100d": farmer["fertilizer_events_per_100d"],
                    "latest_crop_status": facts["crop_condition_status"],
                    "crop_anomaly_flags": facts["crop_anomaly_flags"],
                },
                "predictive_ml_summary": {
                    "pest_alert_risk_prob_7d": facts["pest_alert_risk_prob_7d"],
                    "weather_moisture_stress_prob_7d": facts["weather_moisture_stress_prob_7d"],
                    "top_pest_shap_drivers": best_risk_row.get("top_pest_risk_drivers", []) if best_risk_row else [],
                    "top_stress_shap_drivers": best_risk_row.get("top_stress_risk_drivers", []) if best_risk_row else [],
                    "caveat": "Pest risk reflects alert-trigger propensity; stress risk reflects physical weather/moisture thresholds.",
                },
                "causal_ml_comparison": interventions,
                "similar_peer_farmers": farmer.get("similar_farmers", [])[:3],
            },
            "recommendations": triggered_rules,
            "plot_breakdown": plot_details,
            "agronomist_review": {
                "requires_review": needs_review,
                "review_status": "PENDING_REVIEW" if needs_review else "AUTO_ROUTINE",
                "reviewed_by": None,
                "reviewed_at": None,
                "agronomist_notes": None,
            },
        })

    # Level 2 Population Triage Summary
    high_priority = [r for r in farmer_recommendations if r["overall_priority"] == "HIGH"]
    med_priority = [r for r in farmer_recommendations if r["overall_priority"] == "MEDIUM"]
    low_priority = [r for r in farmer_recommendations if r["overall_priority"] == "LOW"]

    triage_by_district: dict[str, dict[str, int]] = {}
    for rec in farmer_recommendations:
        d = rec["district"]
        triage_by_district.setdefault(d, {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "total_farmers": 0})
        triage_by_district[d][rec["overall_priority"]] += 1
        triage_by_district[d]["total_farmers"] += 1

    population_triage = {
        "ruleset_version": RULESET_VERSION,
        "total_farmers": len(farmer_recommendations),
        "priority_counts": {
            "HIGH": len(high_priority),
            "MEDIUM": len(med_priority),
            "LOW": len(low_priority),
        },
        "pending_agronomist_review_count": sum(
            1 for r in farmer_recommendations if r["agronomist_review"]["review_status"] == "PENDING_REVIEW"
        ),
        "rule_trigger_counts": rule_trigger_counts,
        "by_district": [
            {"district": k, **v}
            for k, v in sorted(triage_by_district.items(), key=lambda x: (-x[1]["HIGH"], -x[1]["total_farmers"]))
        ],
    }

    (rec_dir / "farmer_recommendations.json").write_text(
        json.dumps(farmer_recommendations, indent=2), encoding="utf-8"
    )
    (rec_dir / "population_triage.json").write_text(
        json.dumps(population_triage, indent=2), encoding="utf-8"
    )
    (rec_dir / "agronomic_rules_catalog.json").write_text(
        json.dumps({k: v.to_dict() for k, v in AGRONOMIC_RULES_CATALOG.items()}, indent=2),
        encoding="utf-8",
    )
    return population_triage


if __name__ == "__main__":
    out = run_phase7_recommendation_pipeline()
    print(json.dumps(out, indent=2))
