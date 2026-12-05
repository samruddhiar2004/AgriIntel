"""Phase 2: Reproducible Two-Level Exploratory Data Analysis for AgriIntel.

Computes population-level (Level 2) and farmer/plot-level (Level 1) descriptive
statistics strictly from Phase 1 curated outputs without modifying raw data or
fabricating missing values. Always distinguishes farmer counts, plot counts,
and daily observation counts.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ml.config import MLConfig
from ml.data.loader import assert_no_pii_columns, load_dim_farmers, load_dim_plots


def _f(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return num if math.isfinite(num) else None
    except ValueError:
        return None


def _b(val: str | None) -> bool:
    return val == "1" or (val is not None and val.lower() == "true")


def summarize_numeric(values: list[float]) -> dict[str, Any]:
    """Return non-fabricated summary statistics for a list of observed floats."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "p25": None, "median": None, "p75": None, "p95": None, "max": None}
    s = sorted(values)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / n
    def q(p: float) -> float:
        idx = p * (n - 1)
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        if lo == hi:
            return s[lo]
        return s[lo] + (idx - lo) * (s[hi] - s[lo])

    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
        "min": round(s[0], 4),
        "p25": round(q(0.25), 4),
        "median": round(q(0.50), 4),
        "p75": round(q(0.75), 4),
        "p95": round(q(0.95), 4),
        "max": round(s[-1], 4),
    }


def pearson_corr(pairs: list[tuple[float, float]]) -> dict[str, Any]:
    """Compute Pearson correlation over complete pairs only."""
    n = len(pairs)
    if n < 3:
        return {"n": n, "r": None}
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in pairs)
    den_x = math.sqrt(sum((x - mx) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - my) ** 2 for y in ys))
    if den_x == 0 or den_y == 0:
        return {"n": n, "r": None}
    return {"n": n, "r": round(num / (den_x * den_y), 4)}


def compute_two_level_metric(
    rows: list[dict[str, Any]],
    field: str,
    entity_key: str = "farmer_id",
) -> dict[str, Any]:
    """Compare observation-weighted vs entity(farmer)-weighted summary statistics."""
    obs_vals: list[float] = []
    by_entity: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = r.get(field)
        if v is not None:
            obs_vals.append(v)
            by_entity[r[entity_key]].append(v)

    entity_means = [sum(vs) / len(vs) for vs in by_entity.values() if vs]
    return {
        "observation_level": summarize_numeric(obs_vals),
        "farmer_level": {
            "contributing_farmers": len(entity_means),
            **summarize_numeric(entity_means),
        },
    }


def _load_curated_parsed(processed_dir: Path) -> list[dict[str, Any]]:
    path = processed_dir / "curated_plot_daily.csv.gz"
    parsed: list[dict[str, Any]] = []
    numeric_fields = (
        "day_after_planting_dap",
        "farm_area_acre",
        "elevation_m",
        "t_min",
        "t_max",
        "h_min",
        "h_max",
        "lw_max",
        "rainfall_mm",
        "vpd",
        "gdd",
        "et",
        "st_min_clean",
        "st_max_clean",
        "sm_min1",
        "sm_max1",
        "sm_min2",
        "sm_max2",
        "soil_ph",
        "available_nitrogen_kg_ha",
        "available_phosphorus_kg_ha",
        "available_potassium_kg_ha",
        "ndvi",
        "evi",
        "ndwi",
        "reci",
        "ndre",
        "ndmi",
        "lswi",
        "savi",
        "msi",
        "irrigation_liters_per_acre",
        "irrigation_liters_per_acre_winsorized",
        "n_applied_kg",
        "p_applied_kg",
        "k_applied_kg",
    )
    bool_fields = (
        "is_pre_planting",
        "is_blank_farmer_id",
        "sensor_st_zero_flag",
        "sensor_sm1_zero_flag",
        "soil_lab_available",
        "satellite_observed_flag",
        "irrigation_event_flag",
        "irrigation_outlier_flag",
        "fertilizer_event_flag",
        "pest_alert_logged",
        "pest_is_non_sugarcane",
        "pest_valid_sugarcane_alert",
    )

    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames:
            assert_no_pii_columns(list(reader.fieldnames))
        for raw in reader:
            rec: dict[str, Any] = {
                "plot_id": raw["plot_id"],
                "farmer_id": raw["farmer_id"],
                "plot_label": raw["plot_label"],
                "date": raw["date"],
                "month": raw["date"][:7],
                "planting_date": raw["planting_date"] or None,
                "canonical_growth_stage": raw["canonical_growth_stage"] or None,
                "district": raw["district"] or None,
                "taluka": raw["taluka"] or None,
                "village": raw["village"] or None,
                "sugar_factory": raw["sugar_factory"] or None,
                "input_name": raw["input_name"] or None,
                "input_type": raw["input_type"] or None,
                "pest_family": raw["pest_family"] or None,
                "pest_risk_raw": raw["pest_risk_raw"] or None,
            }
            for nf in numeric_fields:
                rec[nf] = _f(raw.get(nf))
            for bf in bool_fields:
                rec[bf] = _b(raw.get(bf))
            parsed.append(rec)
    return parsed


def run_phase2_eda(config: MLConfig | None = None) -> dict[str, Any]:
    """Execute full Phase 2 EDA and write `data/processed/eda_summary.json`."""
    cfg = config or MLConfig.from_env()
    dim_farmers = load_dim_farmers(cfg)
    dim_plots = load_dim_plots(cfg)
    rows = _load_curated_parsed(cfg.processed_dir)

    # 1. Population vs Observation overview
    two_level_metrics = {
        f: compute_two_level_metric(rows, f)
        for f in (
            "t_max",
            "t_min",
            "h_max",
            "rainfall_mm",
            "vpd",
            "et",
            "sm_min1",
            "sm_min2",
            "ndvi",
            "ndmi",
            "ndre",
            "msi",
            "irrigation_liters_per_acre_winsorized",
            "n_applied_kg",
            "soil_ph",
            "available_nitrogen_kg_ha",
            "available_potassium_kg_ha",
        )
    }

    # 2. District & Taluka Breakdown (distinguishing farmers, plots, observations)
    def group_spatial(key: str) -> list[dict[str, Any]]:
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[r[key] or "UNKNOWN"].append(r)
        out = []
        for name, grp in sorted(buckets.items(), key=lambda x: -len(x[1])):
            farmers = {r["farmer_id"] for r in grp}
            plots = {r["plot_id"] for r in grp}
            ndvi_two = compute_two_level_metric(grp, "ndvi")
            rain_two = compute_two_level_metric(grp, "rainfall_mm")
            tmax_two = compute_two_level_metric(grp, "t_max")
            soil_farmers = {r["farmer_id"] for r in grp if r["soil_lab_available"]}
            alert_farmers = {r["farmer_id"] for r in grp if r["pest_valid_sugarcane_alert"]}
            out.append({
                key: name,
                "farmer_count": len(farmers),
                "plot_count": len(plots),
                "observation_count": len(grp),
                "soil_lab_farmers": len(soil_farmers),
                "farmers_with_sugarcane_pest_alert": len(alert_farmers),
                "valid_sugarcane_pest_alerts": sum(1 for r in grp if r["pest_valid_sugarcane_alert"]),
                "irrigation_events": sum(1 for r in grp if r["irrigation_event_flag"]),
                "fertilizer_events": sum(1 for r in grp if r["fertilizer_event_flag"]),
                "satellite_obs_count": ndvi_two["observation_level"]["n"],
                "farmer_mean_ndvi": ndvi_two["farmer_level"]["mean"],
                "farmer_mean_tmax": tmax_two["farmer_level"]["mean"],
                "farmer_mean_rainfall_mm": rain_two["farmer_level"]["mean"],
            })
        return out

    by_district = group_spatial("district")
    by_taluka = group_spatial("taluka")

    # 3. Phenological Growth Stage & Pre-Planting Profiles
    stage_order = [
        "Pre-Planting (DAP < 0)",
        "Germination",
        "Tillering",
        "Grand Growth",
        "Ripening & Maturity",
    ]
    stage_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["is_pre_planting"]:
            stage_buckets["Pre-Planting (DAP < 0)"].append(r)
        else:
            stage_buckets[r["canonical_growth_stage"] or "Unknown"].append(r)

    by_stage = []
    for st in stage_order:
        grp = stage_buckets.get(st, [])
        if not grp:
            continue
        ndvi_two = compute_two_level_metric(grp, "ndvi")
        ndmi_two = compute_two_level_metric(grp, "ndmi")
        evi_two = compute_two_level_metric(grp, "evi")
        msi_two = compute_two_level_metric(grp, "msi")
        alerts = sum(1 for r in grp if r["pest_valid_sugarcane_alert"])
        by_stage.append({
            "stage": st,
            "farmer_count": len({r["farmer_id"] for r in grp}),
            "plot_count": len({r["plot_id"] for r in grp}),
            "observation_count": len(grp),
            "satellite_obs_count": ndvi_two["observation_level"]["n"],
            "farmer_mean_ndvi": ndvi_two["farmer_level"]["mean"],
            "obs_mean_ndvi": ndvi_two["observation_level"]["mean"],
            "farmer_mean_evi": evi_two["farmer_level"]["mean"],
            "farmer_mean_ndmi": ndmi_two["farmer_level"]["mean"],
            "farmer_mean_msi": msi_two["farmer_level"]["mean"],
            "valid_sugarcane_pest_alerts": alerts,
            "pest_alert_rate_per_1k_obs": round((alerts / len(grp)) * 1000, 2),
            "irrigation_events": sum(1 for r in grp if r["irrigation_event_flag"]),
            "fertilizer_events": sum(1 for r in grp if r["fertilizer_event_flag"]),
        })

    # 4. Monthly Seasonal Timeline (2025-04 to 2026-08)
    month_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        month_buckets[r["month"]].append(r)
    monthly_timeline = []
    for m in sorted(month_buckets.keys()):
        grp = month_buckets[m]
        ndvi_vals = [r["ndvi"] for r in grp if r["ndvi"] is not None]
        tmax_vals = [r["t_max"] for r in grp if r["t_max"] is not None]
        rain_vals = [r["rainfall_mm"] for r in grp if r["rainfall_mm"] is not None]
        vpd_vals = [r["vpd"] for r in grp if r["vpd"] is not None]
        monthly_timeline.append({
            "month": m,
            "active_farmers": len({r["farmer_id"] for r in grp}),
            "active_plots": len({r["plot_id"] for r in grp}),
            "observation_count": len(grp),
            "satellite_obs_count": len(ndvi_vals),
            "obs_mean_ndvi": round(sum(ndvi_vals) / len(ndvi_vals), 4) if ndvi_vals else None,
            "obs_mean_tmax": round(sum(tmax_vals) / len(tmax_vals), 2) if tmax_vals else None,
            "obs_mean_vpd": round(sum(vpd_vals) / len(vpd_vals), 2) if vpd_vals else None,
            "mean_rainfall_mm": round(sum(rain_vals) / len(rain_vals), 2) if rain_vals else None,
            "irrigation_events": sum(1 for r in grp if r["irrigation_event_flag"]),
            "fertilizer_events": sum(1 for r in grp if r["fertilizer_event_flag"]),
            "valid_sugarcane_pest_alerts": sum(1 for r in grp if r["pest_valid_sugarcane_alert"]),
        })

    # 5. Soil Lab Cohort Bias Check (151 available vs 53 missing farmers)
    soil_avail_farmers = [f for f in dim_farmers if f["soil_lab_available"]]
    soil_miss_farmers = [f for f in dim_farmers if not f["soil_lab_available"]]
    soil_cohort_comparison = {
        "available_cohort": {
            "farmer_count": len(soil_avail_farmers),
            "obs_per_farmer": summarize_numeric([float(f["observation_count"]) for f in soil_avail_farmers]),
            "mean_ndvi_per_farmer": summarize_numeric([float(f["mean_observed_ndvi"]) for f in soil_avail_farmers if f["mean_observed_ndvi"] is not None]),
            "pest_alerts_per_farmer": summarize_numeric([float(f["valid_sugarcane_pest_alert_count"]) for f in soil_avail_farmers]),
        },
        "missing_cohort": {
            "farmer_count": len(soil_miss_farmers),
            "obs_per_farmer": summarize_numeric([float(f["observation_count"]) for f in soil_miss_farmers]),
            "mean_ndvi_per_farmer": summarize_numeric([float(f["mean_observed_ndvi"]) for f in soil_miss_farmers if f["mean_observed_ndvi"] is not None]),
            "pest_alerts_per_farmer": summarize_numeric([float(f["valid_sugarcane_pest_alert_count"]) for f in soil_miss_farmers]),
        },
    }

    # 6. Pest Family & Weather Comparison (Valid Sugarcane Alerts vs Non-Alert Days)
    pest_family_counts = Counter(
        r["pest_family"] for r in rows if r["pest_valid_sugarcane_alert"] and r["pest_family"]
    )
    # Restrict weather comparison to active alert window (2025-09-10 to 2026-08-26) and active crop (DAP >= 0)
    alert_window_rows = [
        r for r in rows
        if not r["is_pre_planting"] and "2025-09-10" <= r["date"] <= "2026-08-26"
    ]
    alert_days = [r for r in alert_window_rows if r["pest_valid_sugarcane_alert"]]
    non_alert_days = [r for r in alert_window_rows if not r["pest_alert_logged"]]

    pest_env_comparison = {}
    for var in ("t_max", "t_min", "h_max", "lw_max", "vpd", "rainfall_mm", "sm_min1", "ndvi"):
        pest_env_comparison[var] = {
            "alert_days": summarize_numeric([r[var] for r in alert_days if r[var] is not None]),
            "non_alert_days": summarize_numeric([r[var] for r in non_alert_days if r[var] is not None]),
        }

    # 7. Fertilizer Input Patterns
    fert_rows = [r for r in rows if r["fertilizer_event_flag"]]
    top_inputs = Counter(r["input_name"] for r in fert_rows if r["input_name"]).most_common(12)

    # 8. Pairwise Correlations on Satellite-Observed Rows & Telemetry
    sat_rows = [r for r in rows if r["satellite_observed_flag"]]
    corr_pairs_spec = [
        ("ndvi", "evi"),
        ("ndvi", "ndmi"),
        ("ndvi", "ndre"),
        ("ndvi", "msi"),
        ("ndvi", "day_after_planting_dap"),
        ("ndmi", "sm_min1"),
        ("ndmi", "vpd"),
        ("t_max", "vpd"),
        ("t_max", "et"),
        ("h_max", "lw_max"),
        ("rainfall_mm", "sm_min1"),
    ]
    correlations = {}
    for a, b in corr_pairs_spec:
        source = sat_rows if a in ("ndvi", "ndmi") or b in ("ndvi", "ndmi") else rows
        pairs = [(r[a], r[b]) for r in source if r[a] is not None and r[b] is not None]
        correlations[f"{a}__vs__{b}"] = pearson_corr(pairs)

    # 9. Level 1 Showcase Farmers (diverse archetypes)
    farmers_sorted_obs = sorted(dim_farmers, key=lambda x: -x["observation_count"])
    multi_plot_sample = next((f for f in farmers_sorted_obs if f["plot_count"] > 1), None)
    soil_miss_sample = next((f for f in farmers_sorted_obs if not f["soil_lab_available"] and not f["is_blank_farmer_id"]), None)
    quarantined_sample = next((f for f in farmers_sorted_obs if f["is_blank_farmer_id"]), None)
    high_alert_sample = max(dim_farmers, key=lambda x: x["valid_sugarcane_pest_alert_count"])

    showcase_farmers = [
        s for s in (multi_plot_sample, high_alert_sample, soil_miss_sample, quarantined_sample)
        if s is not None
    ]

    summary = {
        "counts": {
            "farmers_total": len(dim_farmers),
            "plots_total": len(dim_plots),
            "farm_plot_daily_rows": len(rows),
            "satellite_observed_rows": len(sat_rows),
            "irrigation_event_rows": sum(1 for r in rows if r["irrigation_event_flag"]),
            "fertilizer_event_rows": len(fert_rows),
            "valid_sugarcane_pest_alerts": len(alert_days) + sum(1 for r in rows if r["pest_valid_sugarcane_alert"] and r["is_pre_planting"]),
        },
        "two_level_metrics": two_level_metrics,
        "spatial_by_district": by_district,
        "spatial_by_taluka": by_taluka,
        "by_growth_stage": by_stage,
        "monthly_timeline": monthly_timeline,
        "soil_cohort_comparison": soil_cohort_comparison,
        "pest_family_counts": dict(pest_family_counts.most_common()),
        "pest_vs_non_alert_environment": pest_env_comparison,
        "top_fertilizer_inputs": [{"input_name": k, "count": v} for k, v in top_inputs],
        "correlations": correlations,
        "level1_showcase_farmers": showcase_farmers,
    }

    out_path = cfg.processed_dir / "eda_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_phase2_eda()
    print(json.dumps({
        "counts": res["counts"],
        "districts": len(res["spatial_by_district"]),
        "talukas": len(res["spatial_by_taluka"]),
        "months": len(res["monthly_timeline"]),
    }, indent=2))
