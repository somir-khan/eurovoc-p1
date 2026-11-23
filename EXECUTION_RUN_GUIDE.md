# Locked P4 execution on LONI

The package fixes centrality at four 64-token windows as the primary system, with all 7,201 concepts, E5/S2, max aggregation and 200 candidates. RCD `(1,1,0)`, GraphCluster `0.90` and PGR `0.8` are fixed from development; RCD is the original H3 comparator. There is no selector search in the execution runner.

**Current authorization covers finalizing this package and development-only validation. Test access remains unauthorized. Run sections 1–3 now; section 4 is a future procedure requiring a separate explicit instruction.** The freeze is `execution/LOCK.json`; inherited P2/P4 locks and the completed dev outputs remain unchanged.

## 1. Transfer the committed code

On Windows, from PowerShell:

```powershell
cd 'D:\Free Text Mapping\p1_eurovoc48'
git status --short
git push origin main
```

On LONI, with no experiment running from this checkout:

```bash
cd /ddnB/work/somir49/eurovoc-p1
git status --short
git pull --ff-only origin main
module load python/3.11.5-anaconda
source .venv/bin/activate
mkdir -p logs
export HF_HOME="$PWD/models"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Keep the existing environment, `inputs/`, model cache and `results/confirmatory_dev/`. No new dataset transfer or full dev rerun is needed for validation. The tracked evidence files are small copies of selected completion records, choices and audit results, not raw data. Do not run setup/pip upgrades again unless an actual missing dependency is diagnosed.

## 2. Verify the package without opening test data

```bash
set -o pipefail
python -u run_execution.py verify --runtime \
  --dev-root results/confirmatory_dev \
  | tee logs/execution_verification.json
```

Require `"status": "PASS"`, `"runtime_checked": true`, and `"test_read": false`. This checks package/input hashes, the original completed dev/timing manifests, pinned dependency versions, the sentence model and cached E5/reranker weight/tokenizer hashes. It never opens the dataset archive. It does not need a GPU allocation for the verification stage.

If your dev results live elsewhere, substitute that path and export it for the job:

```bash
export CONFIRMATORY_DEV=/absolute/path/to/confirmatory_dev
```

The path must contain `fixed/`, `sentences/`, `companions/`, `scores/`, `timing/` and `COMPLETE.json`, not the outer partial duplicate. Do not edit or regenerate locks to make a failing verification pass.

## 3. Run the new execution-path smoke test on dev only

```bash
smoke_job=$(sbatch --parsable --time=02:00:00 \
  --export=ALL,EXECUTION_STAGE=smoke run_execution_a100.sh) &&
printf 'Dev smoke job: %s\n' "$smoke_job"
squeue -u "$USER"
```

This runs the tests and the actual frozen inference path on the first two sorted eligible **development** documents, with the final selected settings. It compares candidates, selections, predictions, budgets and saved raw-score values against the reviewed dev outputs. It performs no calibration or gold evaluation. Output: `results/execution/dev_smoke/`; logs: `logs/execution_JOBID.log` and `.err`.

Require:

```text
EXECUTION DEV SMOKE PASS; test data unopened
EXECUTION smoke JOB COMPLETE
```

Also require `results/execution/dev_smoke/SMOKE_PASS.json` with `status` equal to `EXECUTION_DEV_SMOKE_PASS`. All ranking/selection/candidate comparisons must agree exactly; a recorded raw-score numerical tolerance of 1e-4 accommodates only batching roundoff, never a changed prediction. A completed smoke rerun verifies and reuses the saved result. Do not delete outputs or relax the tolerance if the smoke fails; preserve the log for investigation.

Download the smoke record and logs for review. **Stop here under the current instruction.** No authorization record has been created, and the job script defaults to `smoke`.

## 4. Future authorized test procedure — do not run yet

Only after the dev smoke passes and the user explicitly authorizes official test access, record the exact instruction. That later record is separate from the immutable pre-test freeze. The package already contains the prediction/evaluation code; the model and analysis settings do not change when access is granted.

The future authorization command is:

```bash
python run_execution.py authorize \
  --smoke results/execution/dev_smoke/SMOKE_PASS.json \
  --output results/execution/test_authorization.json \
  --user-instruction 'REPLACE WITH THE ACTUAL LATER USER INSTRUCTION AUTHORIZING TEST ACCESS'
```

Do not create that record from the present instruction, which explicitly excludes test access. It is bound to this package hash, its passing dev smoke and the single `results/execution/official_test/` run directory.

After authorization, set `DATASET_ARCHIVE` to the existing EURLEX57K archive on LONI. The archive must match the P0-recorded SHA256 `dc6830ce8ea49aea049989c4a8253b12d0fb3665fc336d830cb07b9bd28c0f92`. No alternate corpus release or split is accepted. If it is absent on LONI, transfer the already downloaded `D:\Free Text Mapping\data\p0_sources\dataset.zip` at that later stage.

Then, from the repository directory, submit prediction and chain evaluation in one block:

```bash
export DATASET_ARCHIVE=/absolute/path/to/dataset.zip
export TEST_AUTHORIZATION="$PWD/results/execution/test_authorization.json"
predict_job=$(sbatch --parsable --export=ALL,EXECUTION_STAGE=predict run_execution_a100.sh) &&
sbatch --dependency="afterok:${predict_job%%;*}" \
  --export=ALL,EXECUTION_STAGE=evaluate run_execution_a100.sh
```

The script requests one A100 and up to three days per stage. Evaluation uses CPU statistics within the same pinned job environment. Submission of both jobs is conditional on the first successful `sbatch`; evaluation runs only after successful prediction. The `afterok` dependency does not substitute for the internal prediction-seal verification.

Prediction opens only the official `test.jsonl` member after the access guard, applies label-independent eligibility, runs only the frozen choices, saves per-document neural scores/predictions, and seals the complete population before any gold evaluation. Official JSON records contain text and labels together: parsing these records necessarily encounters the mixed object, but label fields are discarded during prediction and never passed to inference. Evaluation rereads gold only after verifying the complete prediction seal.

Expected markers:

```text
ALL TEST PREDICTIONS SEALED; evaluation remains separate
FROZEN TEST EVALUATION COMPLETE; no retuning permitted
```

Require both `PREDICTIONS_SEALED.json` and `EVALUATION_COMPLETE.json` in `results/execution/official_test/`. The report records the joint primary result, all nine adjusted secondary comparisons, original H3, every frequency band, candidates, literal/proxy diagnostics, adjusted descriptive effects, costs and subgroup tables. No test-selected replacement, concept filtering, reader switch or extra grid is performed.

## Resumption and collection

If a prediction job times out, resubmit the same prediction command with unchanged code/environment/inputs. Sealed documents are reused; an interrupted document may be recomputed. Never pull or install packages while a job is running or queued. Never delete `RUN.lock` to bypass a process. An evaluation dependency on a failed/timed-out job will not run: cancel that pending evaluation job and chain a new one to the successful resumed prediction job. Evaluation can resume the identical locked computation after interruption, but cannot regenerate predictions once evaluation has started.

After the later authorized evaluation completes:

```bash
tar -czf execution_results.tar.gz results/execution
```

Download the archive and its execution logs. Re-running a completed stage only verifies its saved outputs. Any substantive correction after test access requires a separately versioned, disclosed amendment; it cannot silently replace this run.
