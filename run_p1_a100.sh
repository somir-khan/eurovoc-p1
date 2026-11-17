#!/bin/bash
#SBATCH --job-name=eurovoc_p1
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --array=0-2%1
#SBATCH --output=logs/p1_%A_%a.log
#SBATCH --error=logs/p1_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export HF_HOME="$PWD/models"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
encoders=(bge e5 mpnet)
encoder="${encoders[${SLURM_ARRAY_TASK_ID:?Submit with sbatch}]}"
python -u run_p1.py --encoder "$encoder" --stage all --batch-size 32
