"""Explicit Causal DAG definitions, assumptions, and limitations for Module 02."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CausalExperimentSpec:
    experiment_id: str
    title: str
    treatment_col: str
    treatment_label: str
    outcome_col: str
    outcome_label: str
    confounders: list[str]
    effect_modifiers: list[str]
    confidence_level: str
    assumptions: list[str]
    limitations: list[str]
    nodes: list[dict[str, str]]
    edges: list[dict[str, str]]

    def to_gml_graph(self) -> str:
        lines = ["graph [", "  directed 1"]
        all_nodes = [self.treatment_col, self.outcome_col] + self.confounders
        # Preserve order & uniqueness
        seen = set()
        ordered = []
        for n in all_nodes:
            if n not in seen:
                seen.add(n)
                ordered.append(n)
        for n in ordered:
            lines.append(f'  node [ id "{n}" label "{n}" ]')
        # Confounders -> Treatment and Outcome
        for w in self.confounders:
            lines.append(f'  edge [ source "{w}" target "{self.treatment_col}" ]')
            lines.append(f'  edge [ source "{w}" target "{self.outcome_col}" ]')
        # Treatment -> Outcome
        lines.append(
            f'  edge [ source "{self.treatment_col}" target "{self.outcome_col}" ]'
        )
        lines.append("]")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)


def get_causal_specs() -> dict[str, CausalExperimentSpec]:
    """Return the three validated/exploratory causal specifications for AgriIntel."""
    c1_confounders = [
        "ndmi_pre",
        "ndvi_pre",
        "rain_sum_pre7d",
        "tmax_mean_pre7d",
        "vpd_mean_pre7d",
        "et_sum_pre7d",
        "sm_min1_pre",
        "day_after_planting_dap",
        "stage_ordinal",
        "farm_area_acre",
        "elevation_m",
        "soil_lab_available",
    ]
    c1 = CausalExperimentSpec(
        experiment_id="C1_irrigation_to_ndmi",
        title="Irrigation Intervention -> Subsequent Canopy Moisture (ΔNDMI)",
        treatment_col="irrig_applied_7d",
        treatment_label="Irrigation Applied in [t+1..t+7] (Binary > 0 L/ac)",
        outcome_col="delta_ndmi",
        outcome_label="Subsequent Canopy Moisture Change (NDMI_post - NDMI_pre at t+8..t+22)",
        confounders=c1_confounders,
        effect_modifiers=[
            "day_after_planting_dap",
            "vpd_mean_pre7d",
            "sm_min1_pre",
            "ndmi_pre",
            "farm_area_acre",
        ],
        confidence_level="VALIDATED_OBSERVATIONAL",
        assumptions=[
            "Strict temporal ordering: confounders <= t0, treatment in (t0, t0+7], outcome at next observed satellite pass in [t0+8, t0+22].",
            "Conditional ignorability (unconfoundedness) given observed pre-treatment weather, soil moisture, canopy baseline, DAP, and topography.",
            "SUTVA: one plot's irrigation does not alter neighboring plots' satellite pixel reflectance.",
            "Positivity: both irrigated and non-irrigated episodes occur across weather and DAP strata.",
        ],
        limitations=[
            "Does NOT estimate yield effects (actual yield columns are 100% unpopulated).",
            "Unobserved farmer management skill, irrigation timing within the 7-day window, and pump pressure may leave residual confounding.",
            "Restricted to episodes with cloud-free satellite passes both at baseline t0 and within [t0+8, t0+22].",
            "Extreme raw irrigation values (>1.5M L/ac) were winsorized in continuous dose checks.",
        ],
        nodes=[
            {"id": "weather_pre", "label": "Pre-Treatment Weather (Rain, Tmax, VPD, ET)", "role": "confounder"},
            {"id": "soil_pre", "label": "Pre-Treatment Soil Moisture & Lab Flag", "role": "confounder"},
            {"id": "crop_pre", "label": "Baseline Canopy (NDVI_pre, NDMI_pre, DAP, Stage)", "role": "confounder"},
            {"id": "irrig_applied_7d", "label": "Irrigation Intervention (t+1..t+7)", "role": "treatment"},
            {"id": "delta_ndmi", "label": "Subsequent ΔNDMI (t+8..t+22)", "role": "outcome"},
        ],
        edges=[
            {"source": "weather_pre", "target": "irrig_applied_7d"},
            {"source": "weather_pre", "target": "delta_ndmi"},
            {"source": "soil_pre", "target": "irrig_applied_7d"},
            {"source": "soil_pre", "target": "delta_ndmi"},
            {"source": "crop_pre", "target": "irrig_applied_7d"},
            {"source": "crop_pre", "target": "delta_ndmi"},
            {"source": "irrig_applied_7d", "target": "delta_ndmi"},
        ],
    )

    c2_confounders = [
        "ndvi_pre",
        "ndre_pre",
        "rain_sum_pre14d",
        "irrigation_sum_pre14d",
        "tmax_mean_pre14d",
        "vpd_mean_pre14d",
        "day_after_planting_dap",
        "stage_ordinal",
        "farm_area_acre",
        "elevation_m",
        "soil_lab_available",
    ]
    c2 = CausalExperimentSpec(
        experiment_id="C2_nitrogen_to_ndvi",
        title="Nitrogen/Fertilizer Application -> Subsequent Canopy Vigor (ΔNDVI)",
        treatment_col="n_applied_14d_binary",
        treatment_label="Nitrogen Fertilizer Applied in [t+1..t+14] (Binary N > 0 kg)",
        outcome_col="delta_ndvi",
        outcome_label="Subsequent Vegetation Vigor Change (NDVI_post - NDVI_pre at t+15..t+35)",
        confounders=c2_confounders,
        effect_modifiers=[
            "day_after_planting_dap",
            "ndvi_pre",
            "rain_sum_pre14d",
            "irrigation_sum_pre14d",
            "farm_area_acre",
        ],
        confidence_level="VALIDATED_OBSERVATIONAL",
        assumptions=[
            "Strict temporal ordering: confounders <= t0, fertilizer event in (t0, t0+14], outcome at next observed pass in [t0+15, t0+35].",
            "Conditional ignorability given prior NDVI/NDRE, 14-day rainfall/irrigation/weather, DAP, stage, and farm size.",
            "Positivity across growth stages and rainfall regimes.",
        ],
        limitations=[
            "Does NOT estimate yield effects (no actual yield observations).",
            "Fertilizer records cover 132 of 204 farmers; unreported applications in non-logging farms may attenuate contrast.",
            "Soil lab Nitrogen is missing for 53 farmers; soil_lab_available is adjusted for rather than dropping missing farmers.",
        ],
        nodes=[
            {"id": "climate_water_pre", "label": "Pre-Treatment Rain, Irrigation, Tmax, VPD", "role": "confounder"},
            {"id": "crop_pre", "label": "Baseline Canopy (NDVI_pre, NDRE_pre, DAP, Stage)", "role": "confounder"},
            {"id": "farm_context", "label": "Farm Area, Elevation, Soil Lab Flag", "role": "confounder"},
            {"id": "n_applied_14d_binary", "label": "Nitrogen Application (t+1..t+14)", "role": "treatment"},
            {"id": "delta_ndvi", "label": "Subsequent ΔNDVI (t+15..t+35)", "role": "outcome"},
        ],
        edges=[
            {"source": "climate_water_pre", "target": "n_applied_14d_binary"},
            {"source": "climate_water_pre", "target": "delta_ndvi"},
            {"source": "crop_pre", "target": "n_applied_14d_binary"},
            {"source": "crop_pre", "target": "delta_ndvi"},
            {"source": "farm_context", "target": "n_applied_14d_binary"},
            {"source": "farm_context", "target": "delta_ndvi"},
            {"source": "n_applied_14d_binary", "target": "delta_ndvi"},
        ],
    )

    c3_confounders = [
        "t_max_pre",
        "h_max_pre",
        "lw_max_pre",
        "vpd_pre",
        "rain_sum_pre7d",
        "sm_min1_pre",
        "day_after_planting_dap",
        "stage_ordinal",
        "elevation_m",
    ]
    c3 = CausalExperimentSpec(
        experiment_id="C3_irrigation_to_pest_exploratory",
        title="[Exploratory] Irrigation Intervention -> Subsequent Pest Alert Incidence",
        treatment_col="irrig_applied_7d",
        treatment_label="Irrigation Applied in [t+1..t+7] (Binary > 0 L/ac)",
        outcome_col="pest_alert_next_8_21d",
        outcome_label="Subsequent Sugarcane Pest Alert Logged in [t+8..t+21]",
        confounders=c3_confounders,
        effect_modifiers=[
            "t_max_pre",
            "h_max_pre",
            "day_after_planting_dap",
            "sm_min1_pre",
        ],
        confidence_level="EXPLORATORY",
        assumptions=[
            "Restricted to active crop rows from 2026-01-01 onward among farmers with pest-alert system coverage.",
            "Temporal ordering: weather & moisture <= t0, irrigation in (t0, t0+7], pest alert outcome in [t0+8, t0+21].",
        ],
        limitations=[
            "EXPLORATORY ONLY: Outcome reflects pest-alert triggers, not verified entomological scouting.",
            "Farmers who irrigate more frequently may also have higher digital engagement/alert reporting.",
        ],
        nodes=[
            {"id": "microclimate_pre", "label": "Pre-Treatment Tmax, Humidity, Leaf Wetness, VPD, Rain", "role": "confounder"},
            {"id": "soil_crop_pre", "label": "Soil Moisture, DAP, Stage, Elevation", "role": "confounder"},
            {"id": "irrig_applied_7d", "label": "Irrigation Intervention (t+1..t+7)", "role": "treatment"},
            {"id": "pest_alert_next_8_21d", "label": "Subsequent Pest Alert (t+8..t+21)", "role": "outcome"},
        ],
        edges=[
            {"source": "microclimate_pre", "target": "irrig_applied_7d"},
            {"source": "microclimate_pre", "target": "pest_alert_next_8_21d"},
            {"source": "soil_crop_pre", "target": "irrig_applied_7d"},
            {"source": "soil_crop_pre", "target": "pest_alert_next_8_21d"},
            {"source": "irrig_applied_7d", "target": "pest_alert_next_8_21d"},
        ],
    )

    return {
        c1.experiment_id: c1,
        c2.experiment_id: c2,
        c3.experiment_id: c3,
    }
