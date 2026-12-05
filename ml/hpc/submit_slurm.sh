#!/bin/bash
#SBATCH --job-name=agriintel-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/agriintel_%j.out

set -euo pipefail

export AGRIINTEL_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-file://${AGRIINTEL_ROOT}/mlruns}"
export MLFLOW_ALLOW_FILE_STORE="true"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p logs
python -m ml.hpc.runner --stage all --workers 4 --seed 42
