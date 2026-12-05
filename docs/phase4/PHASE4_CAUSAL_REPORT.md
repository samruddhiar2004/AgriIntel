# Phase 4 — Causal Intelligence (Module 02) Report

**Status:** Completed & Validated  
**Pipeline Entrypoint:** `python -m ml.causal.pipeline`  
**MLflow Experiment:** `agriintel_causal_intelligence`  
**Artifacts Directory:** `data/artifacts/causal/`  
**Execution Backend Note:** On this local Windows environment, Windows Application Control blocked compiled Cython `.pyd` extensions inside `dowhy`/`econml` (`_smoothers_lowess`, `_classical`, `_criterion`). Therefore, `ml/causal/pipeline.py` ran the verified **`native_crossfitted_dml_rlearner`** backend (`ml/causal/native_dml.py` using `networkx` DAG backdoor verification, 3-fold cross-fitted Robinson DML with HC1 SEs, Nie & Wager R-learner random forest with 25-bootstrap CIs, and 25-simulation placebo/common-cause/subset refutations), while retaining automatic `dowhy_econml` dispatch for HPC/Linux/Azure environments.

---

## 1. Strict Longitudinal Design & Non-Claims

- **Zero Yield Causal Claims:** Actual yield columns are 100% empty; `Target_Yield_MT_Acre` is constant `100`. No yield causal estimates are produced.
- **Temporal Ordering:** All panels anchor on observed baseline satellite passes $t_0$ (`C1`, `C2`) or non-overlapping 14-day windows (`C3`) with:
  $$W_{\le t_0} \longrightarrow T_{(t_0, t_0 + \Delta_T]} \longrightarrow Y_{(t_0 + \Delta_T, t_0 + \Delta_Y]}$$
  ensuring zero reverse causality and zero fabricated satellite interpolations.

---

## 2. Experiment Results (`causal_summary.json`)

| Experiment | Episodes / Farmers | Common Support `[0.05, 0.95]` | Linear DML ATE (95% CI) | R-Learner Forest ATE (95% CI) | Trimmed ATE | Confidence |
|---|---|---|---|---|---|---|
| **C1: Irrigation (7d) $\rightarrow$ $\Delta$NDMI** (`t+8..t+22`) | `1,614` / `180` | `91.14%` | `-0.0038` (`[-0.0098, +0.0023]`) | `-0.0013` (`[-0.0098, +0.0045]`) | `-0.0038` | `VALIDATED_OBSERVATIONAL` |
| **C2: Nitrogen (14d) $\rightarrow$ $\Delta$NDVI** (`t+15..t+35`) | `1,102` / `180` | `86.48%` | `-0.0023` (`[-0.0202, +0.0155]`) | `+0.00004` (`[-0.0220, +0.0126]`) | `+0.0020` | `VALIDATED_OBSERVATIONAL` |
| **C3: Irrigation (7d) $\rightarrow$ Pest Alert** (`t+8..t+21`) | `2,142` / `158` | `89.96%` | `-0.0133` (`[-0.0655, +0.0390]`) | `-0.0195` (`[-0.0563, +0.0230]`) | `-0.0085` | `EXPLORATORY` |

### Key Scientific Takeaways
1. **Null Population ATEs Honored Honestly:** Across all three experiments, population-average 95% CIs span `0`, indicating no statistically significant uniform population ATE from binary intervention indicators alone (reflecting drip-irrigated baseline parity, missing unlogged events on non-reporting days, and 2–3 week satellite pass spacing).
2. **Stage & Moisture CATE Heterogeneity:**
   - In **C1**, `Germination` (`n=101`, `45` farmers) shows positive estimated $\Delta\text{NDMI}$ response (`mean CATE = +0.0175`), driven primarily by pre-treatment soil moisture (`sm_min1_pre`: `0.2902`), baseline canopy moisture (`ndmi_pre`: `0.2630`), and `DAP` (`0.2255`).
   - In **C2**, `Ripening & Maturity` (`n=142`) shows higher positive heterogeneity (`+0.0516`) vs `Germination` (`-0.0135`), driven by `DAP` (`0.2847`), prior 14-day rain (`0.2626`), and `ndvi_pre` (`0.1999`).
   - In **C3**, `Grand Growth` shows slight negative CATE (`-0.0400`) vs `Ripening & Maturity` (`+0.0485`), flagged strictly exploratory due to alert-reporting bias.

---

## 3. Refutation & Sensitivity Summary

All three experiments passed NetworkX DAG backdoor blocking (`backdoor_paths_blocked = true`) and 25-simulation refutations:
- **Placebo Treatment:** Effect collapsed toward `0` (`C1`: `0.000004`, `C2`: `-0.000002`, `C3`: `-0.004948`).
- **Random Common Cause & 80% Subset:** Estimates remained tightly centered on the backdoor linear estimates (`p = 0.64–0.96`).
- **Individualized CATE Outputs:** Saved for **`185` farmers** in `data/artifacts/causal/farmer_cate_summaries.json`.
