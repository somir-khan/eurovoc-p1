#!/bin/bash
#SBATCH --job-name=eurovoc_conf_dev
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/confirmatory_dev_%j.log
#SBATCH --error=logs/confirmatory_dev_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export HF_HOME="$PWD/models"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# No git pull or dependency updates inside a queued/running experiment.
python -u run_confirmatory.py --stage all --device cuda \
    --results-root "${P1_RESULTS:-results}" --p3-root "${P3_RESULTS:-results/p3}" \
    --output "${CONFIRMATORY_OUTPUT:-results/confirmatory_dev}"
echo "CONFIRMATORY DEV JOB COMPLETE"
