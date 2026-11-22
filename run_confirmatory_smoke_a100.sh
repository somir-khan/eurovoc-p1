#!/bin/bash
#SBATCH --job-name=eurovoc_conf_smoke
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/confirmatory_smoke_%j.log
#SBATCH --error=logs/confirmatory_smoke_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export HF_HOME="$PWD/models"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u -m unittest discover -s tests -p 'test_confirmatory*.py' -v
python -u run_confirmatory.py --stage smoke --device cuda \
    --results-root "${P1_RESULTS:-results}" --p3-root "${P3_RESULTS:-results/p3}" \
    --output "${CONFIRMATORY_SMOKE_OUTPUT:-results/confirmatory_smoke}"
python -u profile_confirmatory.py --smoke \
    --results-root "${P1_RESULTS:-results}" --p3-root "${P3_RESULTS:-results/p3}" \
    --output "${CONFIRMATORY_SMOKE_OUTPUT:-results/confirmatory_smoke}"
echo "CONFIRMATORY SERVER SMOKE COMPLETE"
