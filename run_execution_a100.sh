#!/bin/bash
#SBATCH --job-name=eurovoc_execution
#SBATCH --partition=gpu2
#SBATCH --account=loni_driftaudit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=13
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/execution_%j.log
#SBATCH --error=logs/execution_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source .venv/bin/activate
export HF_HOME="$PWD/models"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Deliberately no pull, pip install, model download or authorization in a job.
stage="${EXECUTION_STAGE:-smoke}"
case "$stage" in
  smoke)
    python -m unittest discover -s tests -v
    python -u run_execution.py smoke --dev-root "${CONFIRMATORY_DEV:-results/confirmatory_dev}"
    ;;
  predict|evaluate)
    python -u run_execution.py "$stage" \
      --dev-root "${CONFIRMATORY_DEV:-results/confirmatory_dev}" \
      --archive "${DATASET_ARCHIVE:?Set the existing frozen dataset archive path only after authorization}" \
      --authorization "${TEST_AUTHORIZATION:-results/execution/test_authorization.json}"
    ;;
  *) echo "Unknown execution stage: $stage" >&2; exit 2 ;;
esac
echo "EXECUTION ${stage} JOB COMPLETE"
