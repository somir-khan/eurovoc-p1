#!/bin/bash
#SBATCH --job-name=eurovoc_smoke
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_%j.log
#SBATCH --error=logs/smoke_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export HF_HOME="$PWD/models"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for encoder in bge e5 mpnet reranker; do
  python -u run_p1.py --encoder "$encoder" --stage smoke --batch-size 32
done
