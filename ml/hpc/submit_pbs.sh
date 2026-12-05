#!/bin/bash
#PBS -N agriintel-train
#PBS -l select=1:ncpus=8:mem=32gb
#PBS -l walltime=02:00:00
#PBS -j oe

set -euo pipefail
cd "${PBS_O_WORKDIR:-$(pwd)}"

export AGRIINTEL_ROOT="$(pwd)"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-file://${AGRIINTEL_ROOT}/mlruns}"
export MLFLOW_ALLOW_FILE_STORE="true"

python -m ml.hpc.runner --stage all --workers 4 --seed 42
