#!/bin/bash
#SBATCH --job-name=eurovoc_p3
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/p3_%j.log
#SBATCH --error=logs/p3_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export HF_HOME="$PWD/models"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# No git pull here: the submitted code and frozen P2 inputs must stay fixed.
P3_OUTPUT="${P3_OUTPUT:-results/p3}"
P1_RESULTS="${P1_RESULTS:-results}"
python -u run_p3.py --stage all --results-root "$P1_RESULTS" --output "$P3_OUTPUT"
python -u profile_p3.py --results-root "$P1_RESULTS" --output "$P3_OUTPUT"
echo "P3 RUN COMPLETE"
