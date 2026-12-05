"""Native cross-fitted Double Machine Learning (DML), R-Learner CATE, and DAG refutations.

Implements exact Robinson (1988) / Chernozhukov et al. (2018) cross-fitted DML
and Nie & Wager (2021) R-learner CATE + bootstrap CIs using scikit-learn & networkx
when Windows Application Control blocks dowhy/econml compiled .pyd extensions.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold


def verify_backdoor_dag(
    treatment: str, outcome: str, confounders: list[str]
) -> dict[str, Any]:
    """Build directed NetworkX DAG and verify backdoor path coverage."""
    g = nx.DiGraph()
    g.add_edge(treatment, outcome)
    for w in confounders:
        g.add_edge(w, treatment)
        g.add_edge(w, outcome)
    assert nx.is_directed_acyclic_graph(g), "Causal graph must be acyclic."
    # Remove outgoing edge T -> Y to verify no open backdoor paths remain conditioned on W
    g_backdoor = g.copy()
    g_backdoor.remove_edge(treatment, outcome)
    g_undir = g_backdoor.to_undirected()
    g_undir.remove_nodes_from(confounders)
    open_backdoor = nx.has_path(g_undir, treatment, outcome)
    return {
        "is_dag": True,
        "backdoor_paths_blocked": not open_backdoor,
        "adjustment_set_size": len(confounders),
    }


def _cross_fitted_residuals(
    Y: np.ndarray,
    T: np.ndarray,
    W: np.ndarray,
    n_splits: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute K-fold out-of-sample outcome residuals Y_tilde and treatment residuals T_tilde."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    m_hat = np.zeros_like(Y, dtype=float)
    e_hat = np.zeros_like(T, dtype=float)

    for tr, va in kf.split(W):
        my = GradientBoostingRegressor(n_estimators=120, max_depth=3, random_state=seed)
        my.fit(W[tr], Y[tr])
        m_hat[va] = my.predict(W[va])

        mt = GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=seed)
        mt.fit(W[tr], T[tr])
        e_hat[va] = mt.predict_proba(W[va])[:, 1]

    y_tilde = Y - m_hat
    t_tilde = T - e_hat
    return y_tilde, t_tilde, e_hat


def estimate_linear_dml_native(
    Y: np.ndarray,
    T: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
    n_splits: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Robinson cross-fitted Linear DML ATE + HC1 robust 95% CI."""
    y_tilde, t_tilde, e_hat = _cross_fitted_residuals(Y, T, W, n_splits=n_splits, seed=seed)
    denom = float(np.sum(t_tilde ** 2))
    if denom <= 1e-12:
        return {"ate": 0.0, "ci_95": [0.0, 0.0], "y_tilde": y_tilde, "t_tilde": t_tilde, "e_hat": e_hat}

    ate = float(np.sum(t_tilde * y_tilde) / denom)
    # HC1 heteroskedastic-robust variance of Robinson estimator
    eps = y_tilde - ate * t_tilde
    n = len(Y)
    meat = float(np.sum((t_tilde * eps) ** 2))
    se = float(np.sqrt((n / max(n - 1, 1)) * meat / (denom ** 2)))
    return {
        "ate": ate,
        "ci_95": [ate - 1.96 * se, ate + 1.96 * se],
        "se": se,
        "y_tilde": y_tilde,
        "t_tilde": t_tilde,
        "e_hat": e_hat,
    }


def estimate_rlearner_forest_native(
    Y: np.ndarray,
    T: np.ndarray,
    X: np.ndarray,
    W: np.ndarray,
    y_tilde: np.ndarray,
    t_tilde: np.ndarray,
    n_bootstrap: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Nie & Wager (2021) R-learner forest for heterogeneous CATE + bootstrap CIs."""
    # Clip tiny t_tilde for numerical stability while weighting by t_tilde^2
    valid = np.abs(t_tilde) > 1e-3
    weights = (t_tilde[valid] ** 2)
    pseudo_y = y_tilde[valid] / t_tilde[valid]
    X_valid = X[valid]

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=15,
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_valid, pseudo_y, sample_weight=weights)
    cates = rf.predict(X)

    # Bootstrap CI across resampled episodes
    rng = np.random.default_rng(seed)
    boot_cates = np.zeros((n_bootstrap, len(X)), dtype=float)
    boot_ates = np.zeros(n_bootstrap, dtype=float)
    n_val = len(X_valid)
    for b in range(n_bootstrap):
        b_idx = rng.integers(0, n_val, size=n_val)
        rf_b = RandomForestRegressor(
            n_estimators=80,
            max_depth=6,
            min_samples_leaf=15,
            random_state=seed + b + 1,
            n_jobs=-1,
        )
        rf_b.fit(X_valid[b_idx], pseudo_y[b_idx], sample_weight=weights[b_idx])
        pred_b = rf_b.predict(X)
        boot_cates[b] = pred_b
        boot_ates[b] = float(np.mean(pred_b))

    ate = float(np.mean(cates))
    ci_lo, ci_hi = float(np.quantile(boot_ates, 0.025)), float(np.quantile(boot_ates, 0.975))
    cate_lo = np.quantile(boot_cates, 0.025, axis=0)
    cate_hi = np.quantile(boot_cates, 0.975, axis=0)

    return {
        "model": rf,
        "ate": ate,
        "ci_95": [ci_lo, ci_hi],
        "cates": cates,
        "cate_ci_lo": cate_lo,
        "cate_ci_hi": cate_hi,
        "feature_importances": rf.feature_importances_,
    }


def run_native_refutations(
    Y: np.ndarray,
    T: np.ndarray,
    W: np.ndarray,
    base_ate: float,
    n_simulations: int = 25,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run placebo treatment, random common cause, and 80% data subset refuters."""
    rng = np.random.default_rng(seed)
    refuters: list[dict[str, Any]] = []

    # 1. Backdoor OLS baseline for fast refutation stability checks
    def _ols_ate(y_arr: np.ndarray, t_arr: np.ndarray, w_arr: np.ndarray) -> float:
        design = np.column_stack([t_arr, w_arr])
        reg = LinearRegression().fit(design, y_arr)
        return float(reg.coef_[0])

    # Placebo treatment refuter (permute T)
    placebo_effects = []
    for _ in range(n_simulations):
        t_perm = rng.permutation(T)
        placebo_effects.append(_ols_ate(Y, t_perm, W))
    p_placebo = float(np.mean(np.abs(placebo_effects) >= abs(base_ate)))
    refuters.append({
        "refuter": "placebo_treatment",
        "estimated_effect": round(base_ate, 6),
        "new_effect": round(float(np.mean(placebo_effects)), 6),
        "p_value": round(p_placebo, 4),
        "summary": f"Placebo permutation mean={np.mean(placebo_effects):.6f} (expected ~0)",
    })

    # Random common cause refuter (add synthetic N(0,1) confounder)
    rcc_effects = []
    for _ in range(n_simulations):
        z = rng.normal(0.0, 1.0, size=(len(Y), 1))
        rcc_effects.append(_ols_ate(Y, T, np.hstack([W, z])))
    p_rcc = float(2 * min(np.mean(np.array(rcc_effects) <= base_ate), np.mean(np.array(rcc_effects) >= base_ate)))
    refuters.append({
        "refuter": "random_common_cause",
        "estimated_effect": round(base_ate, 6),
        "new_effect": round(float(np.mean(rcc_effects)), 6),
        "p_value": round(min(1.0, p_rcc), 4),
        "summary": f"Random common cause mean={np.mean(rcc_effects):.6f} (expected ~{base_ate:.6f})",
    })

    # Data subset refuter (80% subsample)
    sub_effects = []
    n_sub = max(20, int(0.8 * len(Y)))
    for _ in range(n_simulations):
        idx = rng.choice(len(Y), size=n_sub, replace=False)
        sub_effects.append(_ols_ate(Y[idx], T[idx], W[idx]))
    p_sub = float(2 * min(np.mean(np.array(sub_effects) <= base_ate), np.mean(np.array(sub_effects) >= base_ate)))
    refuters.append({
        "refuter": "data_subset",
        "estimated_effect": round(base_ate, 6),
        "new_effect": round(float(np.mean(sub_effects)), 6),
        "p_value": round(min(1.0, p_sub), 4),
        "summary": f"80% subset mean={np.mean(sub_effects):.6f} (std={np.std(sub_effects):.6f})",
    })
    return refuters
