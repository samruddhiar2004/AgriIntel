"""Phase 4: Causal Inference Pipeline (DoWhy + EconML with Native Cross-Fitted DML Fallback).

Uses DoWhy + EconML directly when permitted by the host OS runtime, and transparently
falls back to `ml.causal.native_dml` (NetworkX DAG backdoor verification + Robinson
cross-fitted DML + Nie & Wager R-learner Forest + refutation suite) when Windows
Application Control blocks third-party Cython `.pyd` extensions.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import MLConfig
from ml.causal.dags import CausalExperimentSpec, get_causal_specs
from ml.causal.dataset_builder import (
    _prepare_daily_panel,
    build_c1_irrigation_panel,
    build_c2_nitrogen_panel,
    build_c3_pest_exploratory_panel,
)
from ml.causal.native_dml import (
    estimate_linear_dml_native,
    estimate_rlearner_forest_native,
    run_native_refutations,
    verify_backdoor_dag,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _load_dowhy_econml():
    """Attempt to import DoWhy & EconML; return None if blocked by OS DLL policy."""
    try:
        from dowhy import CausalModel
        from econml.dml import CausalForestDML, LinearDML
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor

        return {
            "CausalModel": CausalModel,
            "LinearDML": LinearDML,
            "CausalForestDML": CausalForestDML,
            "GBR": GradientBoostingRegressor,
            "GBC": GradientBoostingClassifier,
        }
    except (ImportError, OSError):
        return None


def _compute_propensity_overlap(
    W: np.ndarray, T: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate propensity scores e(W) = P(T=1|W) and report common support diagnostics."""
    prop_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    prop_pipe.fit(W, T)
    ps = prop_pipe.predict_proba(W)[:, 1]
    in_support = (ps >= 0.05) & (ps <= 0.95)
    return in_support, {
        "treated_count": int(np.sum(T == 1)),
        "control_count": int(np.sum(T == 0)),
        "treated_rate": round(float(np.mean(T)), 4),
        "ps_p05": round(float(np.quantile(ps, 0.05)), 4),
        "ps_median": round(float(np.median(ps)), 4),
        "ps_p95": round(float(np.quantile(ps, 0.95)), 4),
        "common_support_fraction_05_95": round(float(np.mean(in_support)), 4),
    }


def _run_experiment(
    df_ep: pd.DataFrame,
    spec: CausalExperimentSpec,
    artifacts_dir: Path,
    dowhy_econml_mods: dict[str, Any] | None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run causal identification, ATE/CATE estimation, overlap check, and refutations."""
    df_work = df_ep.copy()
    imputer = SimpleImputer(strategy="median")
    W_all = imputer.fit_transform(df_work[spec.confounders])
    df_imputed = df_work.copy()
    df_imputed[spec.confounders] = W_all

    Y = df_imputed[spec.outcome_col].astype(float).to_numpy()
    T = df_imputed[spec.treatment_col].astype(int).to_numpy()
    X = df_imputed[spec.effect_modifiers].astype(float).to_numpy()
    W = df_imputed[spec.confounders].astype(float).to_numpy()

    in_support, overlap_diag = _compute_propensity_overlap(W, T)
    dag_check = verify_backdoor_dag(spec.treatment_col, spec.outcome_col, spec.confounders)

    if dowhy_econml_mods is not None:
        backend_used = "dowhy_econml"
        CausalModel = dowhy_econml_mods["CausalModel"]
        LinearDML = dowhy_econml_mods["LinearDML"]
        CausalForestDML = dowhy_econml_mods["CausalForestDML"]
        GBR = dowhy_econml_mods["GBR"]
        GBC = dowhy_econml_mods["GBC"]

        cols = [spec.treatment_col, spec.outcome_col] + spec.confounders
        cm = CausalModel(
            data=df_imputed[cols],
            treatment=spec.treatment_col,
            outcome=spec.outcome_col,
            graph=spec.to_gml_graph(),
        )
        identified = cm.identify_effect(proceed_when_unidentifiable=True)
        est_lr = cm.estimate_effect(identified, method_name="backdoor.linear_regression")
        backdoor_ate = float(est_lr.value)
        refutations = []
        for rname, mname, kw in (
            ("placebo_treatment", "placebo_treatment_refuter", {"placebo_type": "permute", "num_simulations": 25}),
            ("random_common_cause", "random_common_cause", {"num_simulations": 25}),
            ("data_subset", "data_subset_refuter", {"subset_fraction": 0.8, "num_simulations": 25}),
        ):
            ref = cm.refute_estimate(identified, est_lr, method_name=mname, **kw)
            refutations.append({
                "refuter": rname,
                "estimated_effect": round(backdoor_ate, 6),
                "new_effect": round(float(ref.new_effect), 6),
                "p_value": None,
                "summary": str(ref).splitlines()[0] if str(ref) else rname,
            })

        ldml = LinearDML(
            model_y=GBR(n_estimators=120, max_depth=3, random_state=42),
            model_t=GBC(n_estimators=120, max_depth=3, random_state=42),
            discrete_treatment=True,
            cv=3,
            random_state=42,
        )
        ldml.fit(Y, T, X=X, W=W)
        ldml_ate = float(ldml.ate(X))
        ldml_ci = [float(v) for v in ldml.ate_interval(X, alpha=0.05)]

        cf = CausalForestDML(
            model_y=GBR(n_estimators=120, max_depth=3, random_state=42),
            model_t=GBC(n_estimators=120, max_depth=3, random_state=42),
            discrete_treatment=True,
            n_estimators=200,
            min_samples_leaf=10,
            cv=3,
            random_state=42,
        )
        cf.fit(Y, T, X=X, W=W)
        cf_ate = float(cf.ate(X))
        cf_ci = [float(v) for v in cf.ate_interval(X, alpha=0.05)]
        cates = cf.effect(X).ravel()
        cate_lo, cate_hi = cf.effect_interval(X, alpha=0.05)
        trimmed_ate = (
            round(float(cf.ate(X[in_support])), 6)
            if int(np.sum(in_support)) >= 50 and len(np.unique(T[in_support])) == 2
            else None
        )
        feat_imp = cf.feature_importances_
        saved_estimator = cf
    else:
        backend_used = "native_crossfitted_dml_rlearner"
        ols_reg = LinearRegression().fit(np.column_stack([T, W]), Y)
        backdoor_ate = float(ols_reg.coef_[0])

        ldml_res = estimate_linear_dml_native(Y, T, X, W, n_splits=3, seed=42)
        ldml_ate = ldml_res["ate"]
        ldml_ci = ldml_res["ci_95"]

        cf_res = estimate_rlearner_forest_native(
            Y, T, X, W, ldml_res["y_tilde"], ldml_res["t_tilde"], n_bootstrap=25, seed=42
        )
        cf_ate = cf_res["ate"]
        cf_ci = cf_res["ci_95"]
        cates = cf_res["cates"]
        cate_lo = cf_res["cate_ci_lo"]
        cate_hi = cf_res["cate_ci_hi"]
        trimmed_ate = (
            round(float(np.mean(cates[in_support])), 6)
            if int(np.sum(in_support)) >= 50 and len(np.unique(T[in_support])) == 2
            else None
        )
        feat_imp = cf_res["feature_importances"]
        saved_estimator = cf_res["model"]
        refutations = run_native_refutations(Y, T, W, backdoor_ate, n_simulations=25, seed=42)

    df_work["cate"] = np.round(cates, 6)
    df_work["cate_ci_lo"] = np.round(np.asarray(cate_lo).ravel(), 6)
    df_work["cate_ci_hi"] = np.round(np.asarray(cate_hi).ravel(), 6)

    stage_cates = []
    for stage_name, sgrp in df_work.groupby("canonical_growth_stage"):
        stage_cates.append({
            "stage": stage_name,
            "n_episodes": int(len(sgrp)),
            "n_farmers": int(sgrp["farmer_id"].nunique()),
            "mean_cate": round(float(sgrp["cate"].mean()), 6),
            "median_cate": round(float(sgrp["cate"].median()), 6),
        })

    heterogeneity_drivers = sorted(
        [
            {"feature": f, "importance": round(float(imp), 4)}
            for f, imp in zip(spec.effect_modifiers, feat_imp)
        ],
        key=lambda x: -x["importance"],
    )

    joblib.dump(
        {"estimator": saved_estimator, "imputer": imputer, "spec": spec.to_dict(), "backend": backend_used},
        artifacts_dir / f"{spec.experiment_id}_model.joblib",
    )

    with mlflow.start_run(run_name=spec.experiment_id):
        mlflow.log_params({
            "experiment_id": spec.experiment_id,
            "backend": backend_used,
            "n_episodes": len(df_work),
            "n_farmers": int(df_work["farmer_id"].nunique()),
            "confidence_level": spec.confidence_level,
        })
        mlflow.log_metrics({
            "backdoor_linear_ate": round(backdoor_ate, 6),
            "linear_dml_ate": round(ldml_ate, 6),
            "causal_forest_ate": round(cf_ate, 6),
            "common_support_fraction": overlap_diag["common_support_fraction_05_95"],
        })

    result = {
        "experiment_id": spec.experiment_id,
        "title": spec.title,
        "backend": backend_used,
        "treatment": spec.treatment_label,
        "outcome": spec.outcome_label,
        "confidence_level": spec.confidence_level,
        "n_episodes": int(len(df_work)),
        "n_farmers": int(df_work["farmer_id"].nunique()),
        "n_plots": int(df_work["plot_id"].nunique()),
        "dag_verification": dag_check,
        "dag": {"nodes": spec.nodes, "edges": spec.edges},
        "overlap_diagnostics": overlap_diag,
        "estimates": {
            "backdoor_linear_ate": round(backdoor_ate, 6),
            "linear_dml": {
                "ate": round(ldml_ate, 6),
                "ci_95": [round(ldml_ci[0], 6), round(ldml_ci[1], 6)],
            },
            "causal_forest_rlearner": {
                "ate": round(cf_ate, 6),
                "ci_95": [round(cf_ci[0], 6), round(cf_ci[1], 6)],
                "trimmed_common_support_ate": trimmed_ate,
                "cate_quantiles": {
                    "min": round(float(np.min(cates)), 6),
                    "p25": round(float(np.quantile(cates, 0.25)), 6),
                    "median": round(float(np.median(cates)), 6),
                    "p75": round(float(np.quantile(cates, 0.75)), 6),
                    "max": round(float(np.max(cates)), 6),
                },
            },
        },
        "heterogeneity_by_stage": stage_cates,
        "heterogeneity_drivers": heterogeneity_drivers,
        "refutations": refutations,
        "assumptions": spec.assumptions,
        "limitations": spec.limitations,
    }
    return result, df_work


def run_phase4_causal_pipeline(config: MLConfig | None = None) -> dict[str, Any]:
    """Execute Module 02 Causal Intelligence pipeline across C1, C2, and C3."""
    cfg = config or MLConfig.from_env()
    causal_dir = cfg.artifacts_dir / "causal"
    causal_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment("agriintel_causal_intelligence")

    dowhy_econml_mods = _load_dowhy_econml()
    daily = _prepare_daily_panel(cfg)
    specs = get_causal_specs()

    c1_df = build_c1_irrigation_panel(daily, cfg)
    c2_df = build_c2_nitrogen_panel(daily, cfg)
    c3_df = build_c3_pest_exploratory_panel(daily, cfg)

    c1_res, c1_scored = _run_experiment(c1_df, specs["C1_irrigation_to_ndmi"], causal_dir, dowhy_econml_mods)
    c2_res, c2_scored = _run_experiment(c2_df, specs["C2_nitrogen_to_ndvi"], causal_dir, dowhy_econml_mods)
    c3_res, c3_scored = _run_experiment(c3_df, specs["C3_irrigation_to_pest_exploratory"], causal_dir, dowhy_econml_mods)

    c1_f = (
        c1_scored.groupby("farmer_id", as_index=False)
        .agg(c1_episodes=("cate", "count"), c1_mean_cate_ndmi=("cate", "mean"), c1_latest_cate_ndmi=("cate", "last"))
    )
    c2_f = (
        c2_scored.groupby("farmer_id", as_index=False)
        .agg(c2_episodes=("cate", "count"), c2_mean_cate_ndvi=("cate", "mean"), c2_latest_cate_ndvi=("cate", "last"))
    )
    c3_f = (
        c3_scored.groupby("farmer_id", as_index=False)
        .agg(c3_episodes=("cate", "count"), c3_mean_cate_pest_prob=("cate", "mean"))
    )

    farmer_cate = c1_f.merge(c2_f, on="farmer_id", how="outer").merge(c3_f, on="farmer_id", how="outer")
    for col in ("c1_mean_cate_ndmi", "c1_latest_cate_ndmi", "c2_mean_cate_ndvi", "c2_latest_cate_ndvi", "c3_mean_cate_pest_prob"):
        farmer_cate[col] = farmer_cate[col].round(6)
    (causal_dir / "farmer_cate_summaries.json").write_text(
        farmer_cate.to_json(orient="records", indent=2), encoding="utf-8"
    )

    summary = {
        "experiments": {
            "C1_irrigation_to_ndmi": c1_res,
            "C2_nitrogen_to_ndvi": c2_res,
            "C3_irrigation_to_pest_exploratory": c3_res,
        },
        "farmers_with_cate_estimates": int(farmer_cate["farmer_id"].nunique()),
    }
    (causal_dir / "causal_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_phase4_causal_pipeline()
    brief = {
        k: {
            "backend": v["backend"],
            "n_episodes": v["n_episodes"],
            "n_farmers": v["n_farmers"],
            "linear_dml_ate": v["estimates"]["linear_dml"]["ate"],
            "linear_dml_ci_95": v["estimates"]["linear_dml"]["ci_95"],
            "cf_rlearner_ate": v["estimates"]["causal_forest_rlearner"]["ate"],
            "cf_rlearner_ci_95": v["estimates"]["causal_forest_rlearner"]["ci_95"],
        }
        for k, v in out["experiments"].items()
    }
    print(json.dumps(brief, indent=2))
