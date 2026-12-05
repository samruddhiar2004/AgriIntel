"""Phase 3: Training, Validation, SHAP Explainability & MLflow Tracking for Module 01.

Evaluates Logistic Regression, Random Forest, XGBoost, CatBoost, and Isolation Forest
using both Chronological Holdout and Farmer-Grouped Cross-Validation.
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
import shap
from catboost import CatBoostClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from ml.config import MLConfig
from ml.predictive.dataset_builder import (
    ANOMALY_FEATURES,
    BASE_MODEL_FEATURES,
    assert_no_leakage_columns,
    build_predictive_feature_frame,
)
from ml.predictive.validation import (
    compute_binary_metrics,
    make_chronological_split,
    make_farmer_group_folds,
)

warnings.filterwarnings("ignore", category=UserWarning)


def _make_binary_estimators(pos_weight: float) -> dict[str, Any]:
    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_leaf=5,
                n_jobs=-1,
                random_state=42,
            )),
        ]),
        "xgboost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=220,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                scale_pos_weight=1.0,  # Keep calibrated natural probabilities
                eval_metric="logloss",
                n_jobs=-1,
                random_state=42,
            )),
        ]),
        "catboost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", CatBoostClassifier(
                iterations=250,
                depth=6,
                learning_rate=0.05,
                verbose=0,
                random_seed=42,
            )),
        ]),
    }


def _make_multiclass_estimators(n_classes: int) -> dict[str, Any]:
    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )),
        ]),
        "xgboost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", XGBClassifier(
                n_estimators=220,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                num_class=n_classes,
                eval_metric="mlogloss",
                n_jobs=-1,
                random_state=42,
            )),
        ]),
        "catboost": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", CatBoostClassifier(
                iterations=250,
                depth=6,
                learning_rate=0.06,
                auto_class_weights="Balanced",
                verbose=0,
                random_seed=42,
            )),
        ]),
    }


def _compute_tree_shap(
    fitted_pipeline: Pipeline,
    X_sample: pd.DataFrame,
    feature_names: list[str],
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Compute global & sample-level SHAP values for tree-based pipeline."""
    imputer = fitted_pipeline.named_steps["imputer"]
    clf = fitted_pipeline.named_steps["clf"]
    X_imp = imputer.transform(X_sample[feature_names])
    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_imp)

    # Handle 3D output (n, p, 2) or list output from RF/binary explainers
    if isinstance(shap_vals, list):
        sv = np.asarray(shap_vals[1])
    elif getattr(shap_vals, "ndim", 2) == 3:
        sv = np.asarray(shap_vals)[:, :, 1]
    else:
        sv = np.asarray(shap_vals)

    mean_abs = np.mean(np.abs(sv), axis=0)
    ranked = sorted(
        [
            {"feature": fname, "mean_abs_shap": round(float(val), 5)}
            for fname, val in zip(feature_names, mean_abs)
        ],
        key=lambda x: -x["mean_abs_shap"],
    )
    return ranked, sv


def _evaluate_binary_task(
    task_name: str,
    df_task: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    artifacts_dir: Path,
) -> dict[str, Any]:
    """Train & benchmark 4 models using Chronological + Farmer-Group CV."""
    assert_no_leakage_columns(feature_cols)
    df_task = df_task.sort_values(["date", "plot_id"]).reset_index(drop=True)
    X = df_task[feature_cols]
    y = df_task[target_col].astype(int).to_numpy()
    groups = df_task["farmer_id"].to_numpy()

    chrono = make_chronological_split(df_task, date_col="date", test_fraction=0.25)
    folds = make_farmer_group_folds(y, groups, n_splits=5)

    pos_rate = float(np.mean(y))
    pos_weight = (1.0 - pos_rate) / max(pos_rate, 1e-4)

    leaderboard: list[dict[str, Any]] = []
    best_name = ""
    best_score = -1.0
    best_full_pipeline: Pipeline | None = None

    for model_name in ("logistic_regression", "random_forest", "xgboost", "catboost"):
        # 1. Chronological holdout evaluation
        est_chrono = _make_binary_estimators(pos_weight)[model_name]
        est_chrono.fit(X.iloc[chrono.train_idx], y[chrono.train_idx])
        prob_chrono = est_chrono.predict_proba(X.iloc[chrono.test_idx])[:, 1]
        chrono_metrics = compute_binary_metrics(y[chrono.test_idx], prob_chrono)

        # 2. 5-fold Farmer-Grouped Cross-Validation
        oof_probs = np.zeros(len(y), dtype=float)
        for tr_idx, va_idx in folds:
            est_cv = _make_binary_estimators(pos_weight)[model_name]
            est_cv.fit(X.iloc[tr_idx], y[tr_idx])
            oof_probs[va_idx] = est_cv.predict_proba(X.iloc[va_idx])[:, 1]
        group_cv_metrics = compute_binary_metrics(y, oof_probs)

        # Log to MLflow
        with mlflow.start_run(run_name=f"{task_name}__{model_name}"):
            mlflow.log_params({
                "task": task_name,
                "model": model_name,
                "n_rows": len(df_task),
                "n_farmers": int(df_task["farmer_id"].nunique()),
                "n_features": len(feature_cols),
                "chrono_cutoff_date": chrono.cutoff_date,
            })
            mlflow.log_metrics({
                "chrono_roc_auc": chrono_metrics["roc_auc"],
                "chrono_pr_auc": chrono_metrics["pr_auc"],
                "chrono_brier": chrono_metrics["brier_score"],
                "group_cv_roc_auc": group_cv_metrics["roc_auc"],
                "group_cv_pr_auc": group_cv_metrics["pr_auc"],
                "group_cv_brier": group_cv_metrics["brier_score"],
                "group_cv_ece": group_cv_metrics["ece"],
            })

        entry = {
            "model": model_name,
            "chronological_holdout": chrono_metrics,
            "farmer_grouped_cv": group_cv_metrics,
        }
        leaderboard.append(entry)

        # Rank by average of farmer-grouped CV PR-AUC and ROC-AUC
        composite = 0.5 * group_cv_metrics["roc_auc"] + 0.5 * chrono_metrics["roc_auc"]
        if model_name != "logistic_regression" and composite > best_score:
            best_score = composite
            best_name = model_name

    # Refit best tree model on full task dataset for deployment & SHAP
    best_full_pipeline = _make_binary_estimators(pos_weight)[best_name]
    best_full_pipeline.fit(X, y)
    joblib.dump(best_full_pipeline, artifacts_dir / f"{task_name}_best_model.joblib")

    # SHAP on up to 1,500 stratified rows
    sample_n = min(1500, len(df_task))
    X_shap = X.sample(n=sample_n, random_state=42)
    global_shap, _ = _compute_tree_shap(best_full_pipeline, X_shap, feature_cols)

    return {
        "task": task_name,
        "target_col": target_col,
        "n_rows": int(len(df_task)),
        "n_farmers": int(df_task["farmer_id"].nunique()),
        "n_plots": int(df_task["plot_id"].nunique()),
        "positive_rate": round(pos_rate, 4),
        "chrono_cutoff_date": chrono.cutoff_date,
        "best_tree_model": best_name,
        "leaderboard": leaderboard,
        "global_shap_top15": global_shap[:15],
    }


def _evaluate_pest_family_task(
    df_alerts: pd.DataFrame,
    feature_cols: list[str],
    artifacts_dir: Path,
) -> dict[str, Any]:
    """P2: Conditional sugarcane pest-family classification without Pest_name."""
    assert_no_leakage_columns(feature_cols)
    df_alerts = df_alerts.sort_values(["date", "plot_id"]).reset_index(drop=True)
    le = LabelEncoder()
    y = le.fit_transform(df_alerts["pest_family"].astype(str))
    classes = list(le.classes_)
    X = df_alerts[feature_cols]
    groups = df_alerts["farmer_id"].to_numpy()

    chrono = make_chronological_split(df_alerts, date_col="date", test_fraction=0.25)
    folds = make_farmer_group_folds(y, groups, n_splits=5)

    leaderboard: list[dict[str, Any]] = []
    best_name = ""
    best_f1 = -1.0

    for model_name in ("logistic_regression", "random_forest", "xgboost", "catboost"):
        # Chronological holdout
        est_c = _make_multiclass_estimators(len(classes))[model_name]
        est_c.fit(X.iloc[chrono.train_idx], y[chrono.train_idx])
        prob_c = est_c.predict_proba(X.iloc[chrono.test_idx])
        pred_c = np.argmax(prob_c, axis=1)

        # Farmer-grouped CV
        oof_prob = np.zeros((len(y), len(classes)), dtype=float)
        for tr, va in folds:
            est_cv = _make_multiclass_estimators(len(classes))[model_name]
            est_cv.fit(X.iloc[tr], y[tr])
            oof_prob[va] = est_cv.predict_proba(X.iloc[va])
        oof_pred = np.argmax(oof_prob, axis=1)

        c_macro = round(float(f1_score(y[chrono.test_idx], pred_c, average="macro", zero_division=0)), 4)
        c_acc = round(float(accuracy_score(y[chrono.test_idx], pred_c)), 4)
        g_macro = round(float(f1_score(y, oof_pred, average="macro", zero_division=0)), 4)
        g_weighted = round(float(f1_score(y, oof_pred, average="weighted", zero_division=0)), 4)
        g_acc = round(float(accuracy_score(y, oof_pred)), 4)
        g_top2 = round(float(top_k_accuracy_score(y, oof_prob, k=2, labels=list(range(len(classes))))), 4)

        with mlflow.start_run(run_name=f"P2_pest_family__{model_name}"):
            mlflow.log_params({"task": "P2_pest_family", "model": model_name, "n_classes": len(classes)})
            mlflow.log_metrics({
                "chrono_macro_f1": c_macro,
                "chrono_accuracy": c_acc,
                "group_cv_macro_f1": g_macro,
                "group_cv_weighted_f1": g_weighted,
                "group_cv_accuracy": g_acc,
                "group_cv_top2_acc": g_top2,
            })

        leaderboard.append({
            "model": model_name,
            "chronological_holdout": {"macro_f1": c_macro, "accuracy": c_acc, "n_samples": len(chrono.test_idx)},
            "farmer_grouped_cv": {
                "macro_f1": g_macro,
                "weighted_f1": g_weighted,
                "accuracy": g_acc,
                "top2_accuracy": g_top2,
                "n_samples": len(y),
            },
        })
        if model_name != "logistic_regression" and g_macro > best_f1:
            best_f1 = g_macro
            best_name = model_name

    best_est = _make_multiclass_estimators(len(classes))[best_name]
    best_est.fit(X, y)
    joblib.dump({"model": best_est, "classes": classes}, artifacts_dir / "P2_pest_family_best_model.joblib")

    return {
        "task": "P2_pest_family",
        "n_rows": int(len(df_alerts)),
        "n_farmers": int(df_alerts["farmer_id"].nunique()),
        "classes": classes,
        "chrono_cutoff_date": chrono.cutoff_date,
        "best_tree_model": best_name,
        "leaderboard": leaderboard,
    }


def _train_anomaly_detector(
    df_active: pd.DataFrame,
    artifacts_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """P4: Unsupervised Isolation Forest on multivariate crop & sensor observations."""
    assert_no_leakage_columns(ANOMALY_FEATURES)
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("iforest", IsolationForest(n_estimators=200, contamination=0.03, random_state=42, n_jobs=-1)),
    ])
    X = df_active[ANOMALY_FEATURES]
    pipe.fit(X)
    scores = pipe.decision_function(X)
    preds = pipe.predict(X)  # -1 = anomaly, 1 = normal

    out = df_active[["plot_id", "farmer_id", "date", "district", "taluka", "t_max", "vpd", "sm_min1_clean", "ndvi_last_observed"]].copy()
    out["anomaly_score"] = np.round(scores, 5)
    out["is_anomaly"] = (preds == -1).astype(int)

    joblib.dump(pipe, artifacts_dir / "P4_isolation_forest.joblib")

    with mlflow.start_run(run_name="P4_anomaly__isolation_forest"):
        mlflow.log_params({"task": "P4_anomaly_detection", "contamination": 0.03, "n_features": len(ANOMALY_FEATURES)})
        mlflow.log_metrics({
            "n_rows": len(out),
            "anomaly_count": int(out["is_anomaly"].sum()),
            "anomaly_rate": round(float(out["is_anomaly"].mean()), 4),
        })

    by_district = (
        out.groupby("district")
        .agg(
            farmer_count=("farmer_id", "nunique"),
            observation_count=("is_anomaly", "size"),
            anomaly_count=("is_anomaly", "sum"),
            anomaly_rate=("is_anomaly", "mean"),
        )
        .reset_index()
        .sort_values("anomaly_rate", ascending=False)
    )
    by_district["anomaly_rate"] = by_district["anomaly_rate"].round(4)

    summary = {
        "task": "P4_anomaly_detection",
        "features": ANOMALY_FEATURES,
        "n_rows": int(len(out)),
        "n_farmers": int(out["farmer_id"].nunique()),
        "anomaly_count": int(out["is_anomaly"].sum()),
        "anomaly_rate": round(float(out["is_anomaly"].mean()), 4),
        "by_district": by_district.to_dict(orient="records"),
    }
    return out, summary


def _compute_confidence_tier(row: pd.Series, prob: float) -> str:
    """Assess prediction confidence from feature freshness + probability margin."""
    sat_age = row.get("days_since_satellite_obs")
    has_recent_sat = pd.notna(sat_age) and float(sat_age) <= 21.0
    has_weather = pd.notna(row.get("t_max")) and pd.notna(row.get("sm_min1_clean"))
    margin = abs(prob - 0.5)
    if has_recent_sat and has_weather and margin >= 0.20:
        return "HIGH"
    if has_weather:
        return "MODERATE"
    return "LOW"


def _build_farmer_risk_summaries(
    df_active: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    p1_model: Pipeline,
    p3_model: Pipeline,
    feature_cols: list[str],
    artifacts_dir: Path,
) -> list[dict[str, Any]]:
    """Generate Level 1 farmer-specific risk predictions + local SHAP explanations."""
    # Take latest active observation per farmer (across their primary/latest plot)
    latest_per_plot = (
        df_active.sort_values("date")
        .groupby("plot_id", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    X_latest = latest_per_plot[feature_cols]
    p1_probs = p1_model.predict_proba(X_latest)[:, 1]
    p3_probs = p3_model.predict_proba(X_latest)[:, 1]

    _, sv_p1 = _compute_tree_shap(p1_model, X_latest, feature_cols)
    _, sv_p3 = _compute_tree_shap(p3_model, X_latest, feature_cols)

    # Anomaly stats per plot
    anom_plot = (
        anomaly_df.groupby("plot_id")
        .agg(anomaly_days=("is_anomaly", "sum"), latest_anomaly_score=("anomaly_score", "last"))
        .reset_index()
    )
    anom_map = anom_plot.set_index("plot_id").to_dict(orient="index")

    plot_records: list[dict[str, Any]] = []
    for i, row in latest_per_plot.iterrows():
        pid = row["plot_id"]
        p1_p = float(p1_probs[i])
        p3_p = float(p3_probs[i])

        top_p1 = sorted(
            [
                {"feature": f, "shap_value": round(float(sv_p1[i, j]), 4)}
                for j, f in enumerate(feature_cols)
            ],
            key=lambda d: -abs(d["shap_value"]),
        )[:5]
        top_p3 = sorted(
            [
                {"feature": f, "shap_value": round(float(sv_p3[i, j]), 4)}
                for j, f in enumerate(feature_cols)
            ],
            key=lambda d: -abs(d["shap_value"]),
        )[:5]

        anom_info = anom_map.get(pid, {"anomaly_days": 0, "latest_anomaly_score": 0.0})
        plot_records.append({
            "plot_id": pid,
            "farmer_id": row["farmer_id"],
            "latest_date": row["date"],
            "district": row["district"],
            "taluka": row["taluka"],
            "canonical_growth_stage": row["canonical_growth_stage"],
            "pest_alert_risk_prob_7d": round(p1_p, 4),
            "pest_risk_tier": "HIGH" if p1_p >= 0.60 else ("MODERATE" if p1_p >= 0.30 else "LOW"),
            "pest_prediction_confidence": _compute_confidence_tier(row, p1_p),
            "weather_moisture_stress_prob_7d": round(p3_p, 4),
            "stress_risk_tier": "HIGH" if p3_p >= 0.60 else ("MODERATE" if p3_p >= 0.30 else "LOW"),
            "stress_prediction_confidence": _compute_confidence_tier(row, p3_p),
            "anomaly_days_observed": int(anom_info["anomaly_days"]),
            "latest_anomaly_score": round(float(anom_info["latest_anomaly_score"]), 5),
            "top_pest_risk_drivers": top_p1,
            "top_stress_risk_drivers": top_p3,
        })

    (artifacts_dir / "plot_risk_summaries.json").write_text(
        json.dumps(plot_records, indent=2), encoding="utf-8"
    )
    return plot_records


def run_phase3_predictive_pipeline(config: MLConfig | None = None) -> dict[str, Any]:
    """Execute full Phase 3 Predictive Intelligence training and evaluation."""
    cfg = config or MLConfig.from_env()
    pred_dir = cfg.artifacts_dir / "predictive"
    pred_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment("agriintel_predictive_intelligence")

    df = build_predictive_feature_frame(cfg)
    active_df = df[df["is_pre_planting"] == 0].copy()

    # P1 Cohort: Active crop in alert-system window (2026-01-01 onward) for farmers with >=1 logged alert
    alert_farmers = set(
        active_df.loc[active_df["pest_valid_sugarcane_alert"] == 1, "farmer_id"].unique()
    )
    p1_df = active_df[
        (active_df["date"] >= "2026-01-01")
        & (active_df["farmer_id"].isin(alert_farmers))
        & (active_df["target_pest_alert_next_7d"].notna())
    ].copy()

    p1_report = _evaluate_binary_task(
        "P1_pest_alert_7d", p1_df, "target_pest_alert_next_7d", BASE_MODEL_FEATURES, pred_dir
    )

    # P2 Cohort: Valid sugarcane pest alert rows (n=4,556)
    p2_df = df[
        (df["pest_valid_sugarcane_alert"] == 1) & (df["pest_family"].notna())
    ].copy()
    p2_report = _evaluate_pest_family_task(p2_df, BASE_MODEL_FEATURES, pred_dir)

    # P3 Cohort: Active crop rows with valid future 7d weather/moisture telemetry
    p3_df = active_df[active_df["target_stress_next_7d"].notna()].copy()
    p3_report = _evaluate_binary_task(
        "P3_weather_moisture_stress_7d", p3_df, "target_stress_next_7d", BASE_MODEL_FEATURES, pred_dir
    )

    # P4: Isolation Forest anomaly detection across active crop observations
    anomaly_df, p4_report = _train_anomaly_detector(active_df, pred_dir)

    # Farmer & plot risk summaries + local SHAP
    p1_best = joblib.load(pred_dir / "P1_pest_alert_7d_best_model.joblib")
    p3_best = joblib.load(pred_dir / "P3_weather_moisture_stress_7d_best_model.joblib")
    plot_risks = _build_farmer_risk_summaries(
        active_df, anomaly_df, p1_best, p3_best, BASE_MODEL_FEATURES, pred_dir
    )

    # Level 2 population risk rollup by farmer (aggregated per farmer, not daily obs)
    pr_df = pd.DataFrame(plot_risks)
    farmer_risks = (
        pr_df.groupby("farmer_id", as_index=False)
        .agg(
            district=("district", "first"),
            taluka=("taluka", "first"),
            plot_count=("plot_id", "count"),
            max_pest_risk_prob_7d=("pest_alert_risk_prob_7d", "max"),
            max_stress_risk_prob_7d=("weather_moisture_stress_prob_7d", "max"),
            total_anomaly_days=("anomaly_days_observed", "sum"),
        )
    )
    (pred_dir / "farmer_risk_summaries.json").write_text(
        farmer_risks.to_json(orient="records", indent=2), encoding="utf-8"
    )

    summary = {
        "P1_pest_alert_7d": p1_report,
        "P2_pest_family": p2_report,
        "P3_weather_moisture_stress_7d": p3_report,
        "P4_anomaly_detection": p4_report,
        "scored_plots": len(plot_risks),
        "scored_farmers": int(farmer_risks["farmer_id"].nunique()),
        "high_pest_risk_farmers": int((farmer_risks["max_pest_risk_prob_7d"] >= 0.60).sum()),
        "high_stress_risk_farmers": int((farmer_risks["max_stress_risk_prob_7d"] >= 0.60).sum()),
    }
    (pred_dir / "predictive_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_phase3_predictive_pipeline()
    print(json.dumps({
        "P1_best": out["P1_pest_alert_7d"]["best_tree_model"],
        "P2_best": out["P2_pest_family"]["best_tree_model"],
        "P3_best": out["P3_weather_moisture_stress_7d"]["best_tree_model"],
        "P4_anomalies": out["P4_anomaly_detection"]["anomaly_count"],
        "scored_farmers": out["scored_farmers"],
        "high_pest_risk_farmers": out["high_pest_risk_farmers"],
        "high_stress_risk_farmers": out["high_stress_risk_farmers"],
    }, indent=2))
