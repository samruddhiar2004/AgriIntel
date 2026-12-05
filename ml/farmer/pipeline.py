"""Phase 5: Farmer Intelligence Pipeline (Module 03).

Builds farmer-level profiles (N=204 farmers, zero observation-count bias),
evaluates K-Means segmentation after missing-data auditing, computes top-5
similar farmers per farmer, and produces District/Taluka/Factory/Village
practice benchmarks without fabricating performance rankings.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.preprocessing import StandardScaler

from ml.config import MLConfig
from ml.data.loader import assert_no_pii_columns, load_dim_farmers, load_dim_plots

warnings.filterwarnings("ignore", category=UserWarning)

CLUSTER_FEATURES: list[str] = [
    "total_farm_area_acre",
    "elevation_m",
    "mean_tmax",
    "mean_vpd",
    "mean_et",
    "mean_rainfall_mm",
    "mean_sm_min1",
    "irrigation_events_per_100d",
    "mean_irrig_liters_per_event",
    "fertilizer_events_per_100d",
    "mean_n_per_event",
]


def build_farmer_feature_table(
    daily_df: pd.DataFrame,
    dim_farmers: list[dict[str, Any]],
) -> pd.DataFrame:
    """Aggregate curated plot-daily data to 1 row per farmer (equal farmer weight)."""
    assert_no_pii_columns(daily_df.columns)
    df = daily_df.copy()
    sm1_flag = df["sensor_sm1_zero_flag"].fillna(0).astype(int) == 1
    df["sm_min1_clean"] = np.where(sm1_flag, np.nan, df["sm_min1"])

    # Aggregate telemetry & practice intensities per farmer
    grp = df.groupby("farmer_id", as_index=False).agg(
        mean_tmax=("t_max", "mean"),
        mean_tmin=("t_min", "mean"),
        mean_hmax=("h_max", "mean"),
        mean_vpd=("vpd", "mean"),
        mean_et=("et", "mean"),
        mean_rainfall_mm=("rainfall_mm", "mean"),
        mean_sm_min1=("sm_min1_clean", "mean"),
        mean_sm_min2=("sm_min2", "mean"),
        mean_irrig_liters_per_event=("irrigation_liters_per_acre_winsorized", "mean"),
        total_irrig_liters=("irrigation_liters_per_acre_winsorized", "sum"),
        mean_n_per_event=("n_applied_kg", "mean"),
        total_n_kg=("n_applied_kg", "sum"),
        total_p_kg=("p_applied_kg", "sum"),
        total_k_kg=("k_applied_kg", "sum"),
        mean_ndmi=("ndmi", "mean"),
        mean_msi=("msi", "mean"),
        mean_soil_ph=("soil_ph", "mean"),
        mean_avail_n=("available_nitrogen_kg_ha", "mean"),
        mean_avail_k=("available_potassium_kg_ha", "mean"),
    )

    f_df = pd.DataFrame(dim_farmers).merge(grp, on="farmer_id", how="left")
    obs = f_df["observation_count"].clip(lower=1)
    f_df["irrigation_events_per_100d"] = (f_df["irrigation_event_count"] / obs) * 100.0
    f_df["fertilizer_events_per_100d"] = (f_df["fertilizer_event_count"] / obs) * 100.0
    f_df["pest_alerts_per_100d"] = (f_df["valid_sugarcane_pest_alert_count"] / obs) * 100.0

    # Event-intensity features: farmers with 0 logged events legitimately have 0 mean dose
    f_df["mean_irrig_liters_per_event"] = f_df["mean_irrig_liters_per_event"].fillna(0.0)
    f_df["mean_n_per_event"] = f_df["mean_n_per_event"].fillna(0.0)
    return f_df


def _label_cluster_archetype(centroid: dict[str, float], pop_medians: dict[str, float]) -> str:
    """Assign a descriptive (non-ranking) agro-climatic & practice label."""
    parts = []
    if centroid["mean_tmax"] >= pop_medians["mean_tmax"] + 0.6:
        parts.append("Warm-Arid")
    elif centroid["mean_tmax"] <= pop_medians["mean_tmax"] - 0.6:
        parts.append("Cool-Humid")
    else:
        parts.append("Moderate-Climate")

    if centroid["irrigation_events_per_100d"] >= pop_medians["irrigation_events_per_100d"] * 1.25:
        parts.append("High-Irrigation-Cadence")
    elif centroid["irrigation_events_per_100d"] <= max(1.0, pop_medians["irrigation_events_per_100d"] * 0.5):
        parts.append("Low-Logged-Irrigation")
    else:
        parts.append("Standard-Irrigation")

    if centroid["total_farm_area_acre"] >= pop_medians["total_farm_area_acre"] * 1.25:
        parts.append("Larger-Holdings")
    return " / ".join(parts)


def compute_similar_farmers(
    X_scaled: np.ndarray,
    farmer_df: pd.DataFrame,
    top_k: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Identify top-K similar peer farmers using standardized Euclidean distance."""
    dist_mat = euclidean_distances(X_scaled)
    fids = farmer_df["farmer_id"].tolist()
    peers_map: dict[str, list[dict[str, Any]]] = {}

    for i, fid in enumerate(fids):
        order = np.argsort(dist_mat[i])
        peers: list[dict[str, Any]] = []
        for j in order:
            if j == i:
                continue
            d = float(dist_mat[i, j])
            sim = round(1.0 / (1.0 + d), 4)
            row_j = farmer_df.iloc[j]
            row_i = farmer_df.iloc[i]
            reasons = []
            if row_j["district"] == row_i["district"]:
                reasons.append(f"Same District ({row_i['district']})")
            if abs(float(row_j["mean_tmax"] or 0) - float(row_i["mean_tmax"] or 0)) < 1.0:
                reasons.append("Matched Temp Regime")
            if abs(float(row_j["total_farm_area_acre"] or 0) - float(row_i["total_farm_area_acre"] or 0)) < 0.75:
                reasons.append("Similar Farm Area")
            if int(row_j["cluster_id"]) == int(row_i["cluster_id"]):
                reasons.append("Same Segment")

            peers.append({
                "peer_farmer_id": fids[j],
                "similarity_score": sim,
                "district": row_j["district"],
                "taluka": row_j["taluka"],
                "cluster_id": int(row_j["cluster_id"]),
                "cluster_label": row_j["cluster_label"],
                "total_farm_area_acre": round(float(row_j["total_farm_area_acre"]), 2)
                if pd.notna(row_j["total_farm_area_acre"]) else None,
                "mean_observed_ndvi": round(float(row_j["mean_observed_ndvi"]), 4)
                if pd.notna(row_j["mean_observed_ndvi"]) else None,
                "match_reasons": reasons[:3],
            })
            if len(peers) >= top_k:
                break
        peers_map[fid] = peers
    return peers_map


def run_phase5_farmer_pipeline(config: MLConfig | None = None) -> dict[str, Any]:
    """Execute Module 03 Farmer Intelligence pipeline."""
    cfg = config or MLConfig.from_env()
    farmer_dir = cfg.artifacts_dir / "farmer"
    farmer_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment("agriintel_farmer_intelligence")

    pq_path = cfg.processed_dir / "curated_plot_daily.parquet"
    if pq_path.exists():
        daily = pd.read_parquet(pq_path)
    else:
        daily = pd.read_csv(
            cfg.processed_dir / "curated_plot_daily.csv.gz",
            compression="gzip",
            low_memory=False,
        )

    dim_farmers = load_dim_farmers(cfg)
    dim_plots = load_dim_plots(cfg)
    plots_by_farmer: dict[str, list[dict[str, Any]]] = {}
    for p in dim_plots:
        plots_by_farmer.setdefault(p["farmer_id"], []).append(p)

    f_df = build_farmer_feature_table(daily, dim_farmers)

    # Record missingness on clustering features prior to imputation
    missing_audit = {
        col: int(f_df[col].isna().sum()) for col in CLUSTER_FEATURES
    }

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_imp = imputer.fit_transform(f_df[CLUSTER_FEATURES])
    X_scaled = scaler.fit_transform(X_imp)

    # Evaluate K in {3, 4, 5, 6}
    k_candidates: list[dict[str, Any]] = []
    best_k = 4
    best_sil = -1.0
    best_km: KMeans | None = None

    for k in (3, 4, 5, 6):
        km = KMeans(n_clusters=k, n_init=25, random_state=42)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        k_candidates.append({
            "k": k,
            "silhouette_score": round(sil, 4),
            "davies_bouldin_index": round(db, 4),
            "inertia": round(float(km.inertia_), 2),
        })
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_km = km

    assert best_km is not None
    f_df["cluster_id"] = best_km.predict(X_scaled).astype(int)

    pop_medians = {c: float(f_df[c].median()) for c in CLUSTER_FEATURES}
    cluster_profiles: list[dict[str, Any]] = []
    cluster_label_map: dict[int, str] = {}

    for cid, cgrp in f_df.groupby("cluster_id"):
        centroid = {
            c: round(float(cgrp[c].mean()), 3) for c in CLUSTER_FEATURES
        }
        label = _label_cluster_archetype(centroid, pop_medians)
        cluster_label_map[int(cid)] = label
        ndvi_nn = cgrp["mean_observed_ndvi"].dropna()
        cluster_profiles.append({
            "cluster_id": int(cid),
            "cluster_label": label,
            "farmer_count": int(len(cgrp)),
            "plot_count": int(cgrp["plot_count"].sum()),
            "observation_count": int(cgrp["observation_count"].sum()),
            "top_districts": cgrp["district"].value_counts().head(3).to_dict(),
            "mean_observed_ndvi": round(float(ndvi_nn.mean()), 4) if len(ndvi_nn) else None,
            "ndvi_contributing_farmers": int(len(ndvi_nn)),
            "soil_lab_available_farmers": int(cgrp["soil_lab_available"].sum()),
            "centroid": centroid,
        })

    f_df["cluster_label"] = f_df["cluster_id"].map(cluster_label_map)
    peers_map = compute_similar_farmers(X_scaled, f_df, top_k=5)

    # Save farmer profiles (strictly non-PII, descriptive only)
    profiles: list[dict[str, Any]] = []
    for _, r in f_df.iterrows():
        fid = r["farmer_id"]
        rec: dict[str, Any] = {
            "farmer_id": fid,
            "is_blank_farmer_id": bool(r["is_blank_farmer_id"]),
            "plot_count": int(r["plot_count"]),
            "plots": plots_by_farmer.get(fid, []),
            "district": r["district"],
            "taluka": r["taluka"],
            "sugar_factory": r["sugar_factory"],
            "total_farm_area_acre": round(float(r["total_farm_area_acre"]), 2)
            if pd.notna(r["total_farm_area_acre"]) else None,
            "elevation_m": round(float(r["elevation_m"]), 1)
            if pd.notna(r["elevation_m"]) else None,
            "geo_grid_lat": r["geo_grid_lat"],
            "geo_grid_lon": r["geo_grid_lon"],
            "soil_lab_available": bool(r["soil_lab_available"]),
            "observation_count": int(r["observation_count"]),
            "date_min": r["date_min"],
            "date_max": r["date_max"],
            "satellite_obs_count": int(r["satellite_obs_count"]),
            "mean_observed_ndvi": round(float(r["mean_observed_ndvi"]), 4)
            if pd.notna(r["mean_observed_ndvi"]) else None,
            "mean_ndmi": round(float(r["mean_ndmi"]), 4) if pd.notna(r["mean_ndmi"]) else None,
            "mean_tmax": round(float(r["mean_tmax"]), 2) if pd.notna(r["mean_tmax"]) else None,
            "mean_vpd": round(float(r["mean_vpd"]), 2) if pd.notna(r["mean_vpd"]) else None,
            "mean_sm_min1": round(float(r["mean_sm_min1"]), 2) if pd.notna(r["mean_sm_min1"]) else None,
            "irrigation_event_count": int(r["irrigation_event_count"]),
            "irrigation_events_per_100d": round(float(r["irrigation_events_per_100d"]), 2),
            "mean_irrig_liters_per_event": round(float(r["mean_irrig_liters_per_event"]), 1),
            "fertilizer_event_count": int(r["fertilizer_event_count"]),
            "fertilizer_events_per_100d": round(float(r["fertilizer_events_per_100d"]), 2),
            "mean_n_per_event": round(float(r["mean_n_per_event"]), 2),
            "total_n_kg": round(float(r["total_n_kg"]), 2),
            "valid_sugarcane_pest_alert_count": int(r["valid_sugarcane_pest_alert_count"]),
            "cluster_id": int(r["cluster_id"]),
            "cluster_label": r["cluster_label"],
            "similar_farmers": peers_map[fid],
        }
        profiles.append(rec)

    (farmer_dir / "farmer_profiles.json").write_text(
        json.dumps(profiles, indent=2), encoding="utf-8"
    )

    # Regional benchmarks (District, Taluka, Sugar Factory, and populated Village note)
    def _regional_table(col: str) -> list[dict[str, Any]]:
        rows_out = []
        for name, grp in f_df.groupby(col):
            ndvi_nn = grp["mean_observed_ndvi"].dropna()
            rows_out.append({
                col: name,
                "farmer_count": int(len(grp)),
                "plot_count": int(grp["plot_count"].sum()),
                "observation_count": int(grp["observation_count"].sum()),
                "farmer_mean_area_acre": round(float(grp["total_farm_area_acre"].mean()), 2),
                "farmer_mean_ndvi": round(float(ndvi_nn.mean()), 4) if len(ndvi_nn) else None,
                "farmer_mean_irrig_events_100d": round(float(grp["irrigation_events_per_100d"].mean()), 2),
                "farmer_mean_fert_events_100d": round(float(grp["fertilizer_events_per_100d"].mean()), 2),
                "dominant_cluster": grp["cluster_label"].mode().iloc[0] if len(grp) else None,
            })
        return sorted(rows_out, key=lambda x: -x["farmer_count"])

    village_nn = daily[daily["village"].notna()]
    village_summary = (
        village_nn.groupby("village")
        .agg(
            farmer_count=("farmer_id", "nunique"),
            observation_count=("plot_id", "count"),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    regional_benchmarks = {
        "by_district": _regional_table("district"),
        "by_taluka": _regional_table("taluka"),
        "by_sugar_factory": _regional_table("sugar_factory"),
        "by_village_populated_only": {
            "note": "Village is 97.63% missing in the raw dataset; shown only for populated entries.",
            "entries": village_summary,
        },
    }
    (farmer_dir / "regional_benchmarks.json").write_text(
        json.dumps(regional_benchmarks, indent=2), encoding="utf-8"
    )

    cluster_summary = {
        "n_farmers": int(len(f_df)),
        "n_plots": int(f_df["plot_count"].sum()),
        "clustering_features": CLUSTER_FEATURES,
        "missing_values_before_median_imputation": missing_audit,
        "k_selection_metrics": k_candidates,
        "selected_k": best_k,
        "selected_silhouette_score": round(best_sil, 4),
        "clusters": cluster_profiles,
        "governance_note": (
            "Segments describe agro-climatic and input-logging archetypes; "
            "no farmer performance rankings are generated because actual yield is absent."
        ),
    }
    (farmer_dir / "cluster_summary.json").write_text(
        json.dumps(cluster_summary, indent=2), encoding="utf-8"
    )

    joblib.dump(
        {
            "kmeans": best_km,
            "imputer": imputer,
            "scaler": scaler,
            "features": CLUSTER_FEATURES,
            "cluster_label_map": cluster_label_map,
        },
        farmer_dir / "farmer_segmentation_model.joblib",
    )

    with mlflow.start_run(run_name=f"kmeans_k{best_k}"):
        mlflow.log_params({"selected_k": best_k, "n_farmers": len(f_df), "n_features": len(CLUSTER_FEATURES)})
        mlflow.log_metrics({
            "silhouette_score": round(best_sil, 4),
            "davies_bouldin_index": next(c["davies_bouldin_index"] for c in k_candidates if c["k"] == best_k),
        })

    return cluster_summary


if __name__ == "__main__":
    out = run_phase5_farmer_pipeline()
    print(json.dumps({
        "n_farmers": out["n_farmers"],
        "selected_k": out["selected_k"],
        "selected_silhouette_score": out["selected_silhouette_score"],
        "clusters": [
            {
                "id": c["cluster_id"],
                "label": c["cluster_label"],
                "farmers": c["farmer_count"],
                "mean_ndvi": c["mean_observed_ndvi"],
            }
            for c in out["clusters"]
        ],
    }, indent=2))
