# Phase 11 — HPC Integration Interfaces Guide

**Status:** Completed & Validated  
**Runner Entrypoint:** `python -m ml.hpc.runner`  
**Templates:** `ml/hpc/submit_slurm.sh`, `ml/hpc/submit_pbs.sh`, `ml/hpc/experiment_matrix.json`

---

## 1. Architecture & Portability

- **Zero Coupling:** The `ml/` package requires neither FastAPI nor PostgreSQL and runs standalone in any Python 3.11+ environment.
- **Parallel Execution:** `ml/hpc/runner.py` executes `preprocess` and `eda` sequentially, fans out independent intelligence modules (`predictive`, `causal`, `farmer`, `crop`) via `ProcessPoolExecutor`, and finishes with `recommendations`.
- **Reproducibility & Artifact Manifest:** Generates `data/artifacts/artifact_manifest.json` with SHA-256 checksums, Python/platform metadata, and MLflow URI — while **strictly excluding `farmer_pii_lookup.csv`** from portable manifests.
- **Remote DoWhy/EconML Activation:** On Linux/HPC nodes without Windows DLL restrictions, `ml/causal/pipeline.py` automatically uses `dowhy` + `econml` (`LinearDML`, `CausalForestDML`).

---

## 2. HPC Usage Examples

```bash
# Dry-run execution plan
python -m ml.hpc.runner --stage all --dry-run

# Run full parallel pipeline (4 workers)
python -m ml.hpc.runner --stage all --workers 4 --seed 42

# Submit via SLURM or PBS
sbatch ml/hpc/submit_slurm.sh
qsub ml/hpc/submit_pbs.sh
```
