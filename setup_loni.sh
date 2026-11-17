#!/bin/bash
# Run once after loading/activating your normal Python 3.11 or 3.12 environment.
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,12), "Use Python 3.11 or 3.12"'
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
mkdir -p logs results
python -m pip freeze > results/environment.lock.txt
python -m unittest discover -s tests -v
python preflight.py
python download_models.py
