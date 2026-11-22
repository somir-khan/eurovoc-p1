#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v module >/dev/null 2>&1; then
    echo "Use a LONI login shell with the module command available." >&2
    exit 1
fi
module load python/3.11.5-anaconda
source .venv/bin/activate
mkdir -p logs
python -c 'import sys; assert sys.version_info[:2] in ((3,11),(3,12)), "Use Python 3.11 or 3.12"'
python -c 'import torch; assert torch.__version__ == "2.9.1+cu126", "Keep the existing P1 CUDA environment"'
# Run only while no experiment job uses this environment.
python -m pip install -r requirements_confirmatory.txt
python -m pip check
python p4/verify_lock.py | tee logs/p4_design_verification.json
python -c 'from prepare_confirmatory import segmenter; print("Sentence components:", segmenter().pipe_names)'
echo "CONFIRMATORY LONI SETUP COMPLETE"
