# Run the frozen P3 comparison on LONI

P3 implements the locked P2 configuration: all 7,201 concepts, E5 candidates, BGE reranker, 64-token windows, m=200 and max aggregation. It compares lead, five random seeds, six MMR settings, four cluster representative settings and six candidate-informed settings. Settings are selected only at k=4 on E4, then reused at k=2 and k=8. No test records are loaded.

The prediction comparison reuses P1 embeddings and all-window reranker scores. The job subsequently measures live inference costs on the first 32 sorted eligible dev IDs, with one measurement per setting and document. This timing sample is descriptive, not a random sample or a claim about average performance across the whole population. All five random seeds are included. Startup/model-loading and one-time concept embedding costs are reported separately from warm per-document latency. Any numerical differences between live and saved candidate rankings or selections are flagged.

The two Slurm scripts use your existing `gpu2` partition, `loni_driftaudit` account and one A100. The GPU is used by the timing stage; the cached selector comparison itself runs on the CPU. There are no new Python packages to install. Use the existing pinned P1 environment and model cache. Do not rerun P1 or the setup script.

## Upload the implementation from Windows

From PowerShell, after the implementation has been committed:

```powershell
cd 'D:\Free Text Mapping\p1_eurovoc48'
git push origin main
```

The P2 freeze remains unchanged. This update adds P3 code, tests, Slurm scripts and this guide; it does not replace data, model weights or P1 results.

## Update the existing server checkout

While no experiment job is running in this checkout:

```bash
cd /ddnB/work/somir49/eurovoc-p1
git status --short
git pull --ff-only origin main
module load python/3.11.5-anaconda
source .venv/bin/activate
mkdir -p logs
```

If Git reports a conflict or a divergent branch, inspect it rather than resetting the checkout. Keep the existing `inputs/`, `models/`, `results/e5/` and `results/summary/` folders. The frozen summary files already transferred for the P2 verifier are still required. Do not pull code while a P3 job is queued or running.

## Submit the smoke test first

```bash
sbatch run_p3_smoke_a100.sh
```

Slurm prints the job ID. Monitor it with:

```bash
squeue -u "$USER"
```

The logs are `logs/p3_smoke_JOBID.log` and `logs/p3_smoke_JOBID.err`. The smoke job runs the P3 synthetic tests, verifies the P2 lock and all P1 cached artifacts, runs selectors on two real documents without gold evaluation or tuning, and measures one lead-four document on the GPU. It does not select a winning configuration.

A successful log contains:

```text
P3 SMOKE PASSED; no gold evaluation or tuning
P3 GPU TIMING SMOKE PASSED
P3 SERVER SMOKE COMPLETE
```

The synthetic tests must also end with `OK`. Check the error log if a marker is absent. Smoke results are isolated in `results/p3_smoke/` and are never used as full-run checkpoints.

## Submit the full job after the smoke passes

```bash
sbatch run_p3_a100.sh
```

This is a single job, not a three-encoder array. It writes `logs/p3_JOBID.log`, `logs/p3_JOBID.err` and `results/p3/`. Its eight-hour allocation is a checkpoint interval, not a runtime promise.

The stages are:

1. Verify the unchanged P2 specification, input hashes and all 2,959 P1 artifacts.
2. Compute and save each document's selections, predictions, native/source token counts and literal-label matches. Selectors receive no gold labels or training-frequency counts.
3. Select each family's configuration using k=4 pooled-tail recall only. Report all tuning settings and evaluate the fixed winners at all budgets.
4. Produce paired document-bootstrap intervals, candidate recall, per-band metrics, random-seed ranges, adjusted frequency effects, proxy retention, representative diagnostics, duplication and detectability calculations under explicit hypothetical assumptions.
5. Run live GPU timing for the selected methods and full-input reference on the fixed sample. This uses the same frozen prediction windows; it does not alter or retune predictions.

A successful log ends with:

```text
P3 ANALYSIS COMPLETE; GPU timing is a separate step
P3 TIMING PROFILE COMPLETE
P3 RUN COMPLETE
```

On a resumed job, `P3 ALREADY COMPLETE; verified saved outputs` can replace the first marker. Check both `results/p3/COMPLETE.json` and `results/p3/timing/COMPLETE.json`. The first records completion of prediction analysis only; the second records timing completion. A numerical-drift flag in the timing output requires review before using the timing results for an efficiency claim.

## Resume after a time limit

Resubmit the same command with unchanged code and environment:

```bash
sbatch run_p3_a100.sh
```

Completed document checkpoints are reused. If summary generation was interrupted, it is regenerated from the complete document checkpoints. If timing was interrupted, it resumes from completed timing documents. A process lock prevents two jobs from writing the same output folder; the operating system releases it when a job exits or is killed. Do not delete `RUN.lock` to bypass an active job.

The runner rejects changed code, package versions, input files or edited checkpoints. Do not regenerate the P2 lock to work around an error. A later implementation amendment must be documented and use a new P3 output folder; the scripts accept `P3_OUTPUT` or `P3_SMOKE_OUTPUT` for that purpose. The original frozen P2 record remains the reference.

## Results to download

Create one archive after the job finishes:

```bash
tar -czf p3_results.tar.gz results/p3
```

Download that archive plus the full job's `.log` and `.err` files. Important outputs are:

| File under `results/p3/` | Purpose |
|---|---|
| `summary/REPORT.md` | Main development comparison |
| `summary/chosen_configurations.json` | Settings selected at k=4 |
| `summary/tuning.csv` | Every tried setting, ties and equivalent selections |
| `summary/scores.csv` | Micro and macro recall, bands, supports and intervals |
| `summary/candidate_recall.csv` | Frozen candidate coverage, including misses |
| `summary/paired_differences.csv` | Matched-budget paired comparisons |
| `summary/frequency_effects.csv` | Adjusted descriptive frequency-band effects |
| `summary/proxy_diagnostics.csv` | Retention and representative diagnostics |
| `summary/cost_and_duplication.csv` | Source/native token accounting, duplication and cached CPU selector timings |
| `summary/literal_match_coverage.csv` | Full-vocabulary literal matching coverage; its top-five scores are in `scores.csv` |
| `summary/random_seed_ranges.csv` | Random baseline variation across the five fixed seeds |
| `summary/detectability_assumptions.json` | Hypothetical power calculation using actual paired dev variance; not a test-set guarantee |
| `summary/P4_review_inputs.json` | Numeric outcome-A check and diagnostics for a later P4 judgment |
| `timing/live_timing.csv`, `timing/timing_summary.csv` | Live GPU measurements on the fixed sample |
| `documents/`, `identity.json`, `COMPLETE.json` | Reproducible checkpoints and integrity information |

The numeric outcome-A check does not authorize automatic test experiments. Outcomes B/C require a reasoned P4 review. All intervals are exploratory and do not correct for selecting settings on dev. The random baseline averages five seeds' hits; it never unions their predictions or chooses the best seed. Historical-prefix results remain capacity-limited, and the reranker budget does not hide full-document retrieval and encoding costs.

## Local implementation checks

The test suite uses deterministic synthetic fixtures for selector objectives, ties, overlap, candidate misses, bootstrap/macro metrics, adjusted regression, checkpoint resumption and tamper rejection. A separate two-document cached smoke test exercises the actual P1 file formats without scoring gold labels. The local computer has no GPU, so live model execution is checked by the LONI smoke job before the full submission.
