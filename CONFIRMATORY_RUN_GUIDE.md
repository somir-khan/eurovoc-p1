# Run the P4 controls on development data on LONI

These jobs implement the P4 comparator plan on the same **982 development documents**. They cannot open a test split. Centrality stays fixed as the primary selected system. RCD, GraphCluster and sentence-level PGR each use only the six registered dev configurations. k-center and largest-cluster have one setting each. The P2/P3/P4 locks remain unchanged.

The fixed-window controls reuse the downloaded P1 scores. Sentence-level PGR and its matched-payload companions need new GPU scores; they are not substitutes for the original sentence-level method. The [implementation note](confirmatory/IMPLEMENTATION.md) records the source-preserving token adapter clarification and its exact matching rules. No primary selection settings changed.

## 1. Push the code from Windows

The implementation is committed locally. In PowerShell:

```powershell
cd 'D:\Free Text Mapping\p1_eurovoc48'
git status --short
git push origin main
```

Code goes through GitHub. The additional **dev-only input bundle** is excluded from Git, just like the existing data. Upload `D:\Free Text Mapping\confirmatory_dev_inputs_2026-11-21.tar.gz` with your normal transfer tool to:

```text
/ddnB/work/somir49/eurovoc-p1/
```

This small archive contains only `inputs/confirmatory/sentences.jsonl.gz`, `tfidf.json` and `manifest.json`. It does not contain the dataset archive, test data, model weights or the original P1 inputs. The raw development texts have been checked against their existing P2 hashes. Keep the original `inputs/`, `models/`, P1 results and P3 results on LONI.

## 2. Update the server and install the additional packages

Do this while no experiment job is queued or running from the checkout/environment:

```bash
cd /ddnB/work/somir49/eurovoc-p1
git status --short
git pull --ff-only origin main
mkdir -p logs
tar -xzf confirmatory_dev_inputs_2026-11-21.tar.gz
bash setup_confirmatory_loni.sh
```

If `inputs/confirmatory/` already exists, compare its manifest with the incoming archive before extracting; do not overwrite a changed experiment input. The setup script loads `python/3.11.5-anaconda`, activates the existing `.venv`, checks the frozen CUDA PyTorch version, installs the pinned spaCy/scientific dependencies and verifies P4. Run setup on a login node with network access. It does not run inference, alter the old requirements file or read test data.

Expected final line:

```text
CONFIRMATORY LONI SETUP COMPLETE
```

If pip reports incompatible requirements, stop and keep the error log; do not upgrade NumPy, scikit-learn, Transformers or PyTorch to work around it. The intended CUDA build remains `torch==2.9.1+cu126`.

The defaults assume these directories:

```text
results/e5/                   # frozen P1 scores/embeddings
results/summary/              # frozen P1 summaries used by P2 verification
results/p3/COMPLETE.json      # complete P3 prediction run
results/p3/documents/         # P3 per-document results
```

All other files listed in the P2/P3 artifact manifests must also remain present. The runner verifies them rather than reconstructing missing results. If your downloaded folders use different locations, set the roots before submission, for example:

```bash
export P1_RESULTS=/absolute/path/to/p1_results/results
export P3_RESULTS=/absolute/path/to/p3_results/results/p3
```

## 3. Submit the GPU smoke test first

```bash
sbatch run_confirmatory_smoke_a100.sh
squeue -u "$USER"
```

Logs are `logs/confirmatory_smoke_JOBID.log` and `.err`. The job runs the automated tests, verifies all locks, exercises every fixed-window/PGR configuration on two dev documents, scores the matched companions, and checks a small live timing path. It does **not** evaluate dev gold or select a winning PGR setting. Results are isolated in `results/confirmatory_smoke/`.

Require all these markers, and review any traceback:

```text
OK
CONFIRMATORY DEV SMOKE PASSED; no gold evaluation or tuning
CONFIRMATORY TIMING SMOKE PASSED
CONFIRMATORY SERVER SMOKE COMPLETE
```

Also check `results/confirmatory_smoke/SMOKE_PASS.json` and `results/confirmatory_smoke/timing/COMPLETE.json`. The latter records candidate, selection and prediction drift; investigate any true `numerical_drift_flag` before making accuracy/cost claims. On a resumed timing smoke run, `CONFIRMATORY DEV TIMING ALREADY COMPLETE` is the corresponding completion marker.

## 4. Submit full development calibration

After the smoke passes:

```bash
sbatch run_confirmatory_a100.sh
```

This is one A100 job, not an array. It has an eight-hour allocation and saves per-document checkpoints. It performs:

1. All fixed-window controls using the frozen candidates and cached P1 scores.
2. Sentence-level PGR at the six weights and three budgets, saving live raw scores and predictions.
3. One dev-only choice per new tunable family at k=4; then the fixed choices at all budgets. Centrality is not reselected.
4. Exact matched-payload/matched-pair companion scoring for the chosen PGR setting, including the separate clustering/H3 pair.
5. Dev frequency-band tables, every tuning trial, paired tail intervals, cost counts and a draft execution record.

Full-run output: `results/confirmatory_dev/`. Logs: `logs/confirmatory_dev_JOBID.log` and `.err`. Completion markers:

```text
CONFIRMATORY DEV CALIBRATION COMPLETE; timing and execution lock remain separate
CONFIRMATORY DEV JOB COMPLETE
```

Require `results/confirmatory_dev/COMPLETE.json`, with status `CONFIRMATORY_DEV_CALIBRATION_COMPLETE` and 982 documents. A Slurm log that merely stops after a checkpoint does not mean completion. PGR scores and companion inputs are new; runtime is not guaranteed to fit in one allocation.

If a time limit interrupts the job, resubmit the same script with unchanged code, packages and inputs. It reuses sealed checkpoints. An edited checkpoint, changed raw-score file, changed code/environment or missing input is an error, not a reason to regenerate an old lock. For a deliberate revised implementation, preserve old outputs and use a new `CONFIRMATORY_OUTPUT` directory. Never delete `RUN.lock` to bypass a running process.

## 5. Run the live timing job after calibration completes

```bash
sbatch run_confirmatory_timing_a100.sh
```

This separate job profiles the locked dev choices on the 64 dev IDs selected by the P4 hash rule. It runs three repeats with seeded method order, includes full-document embedding/retrieval and selector overhead, and records startup, GPU memory, actual tokens, pairs and drift. Full-input and all five random seeds are included. This can require multiple allocations; resubmit unchanged to resume from completed timing documents.

Require:

```text
CONFIRMATORY DEV TIMING COMPLETE
CONFIRMATORY TIMING JOB COMPLETE
```

Also require `results/confirmatory_dev/timing/COMPLETE.json`, status `CONFIRMATORY_DEV_TIMING_COMPLETE`. The timing record has 64 documents; accuracy calibration has 982. Timing is not complete just because the accuracy job finished. The results require review if any numerical-drift flag is true.

## 6. Download the outputs for review

After calibration and timing finish:

```bash
tar -czf confirmatory_dev_results.tar.gz results/confirmatory_dev
```

Download that archive and the matching `logs/confirmatory_*.log` and `.err` files. Important outputs include:

- `summary/REPORT.md`, `scores.csv`, `dev_trials.csv`, and `paired_tail_differences.csv`.
- `DEV_SELECTION.json`, including the dev-selected H3 comparator.
- `scores/` and the sealed `fixed/`, `sentences/`, and `companions/` records.
- `timing/summary.csv`, `measurements.csv`, and `COMPLETE.json`.
- `execution_manifest_DRAFT.json` — explicitly a draft, not permission to use test data.

No test-run command is supplied. After reviewing these outputs, the next step is a separate execution freeze and your instruction before any test access. Git pulls belong before job submission, not inside the Slurm scripts, so queued/resumed jobs keep the same code.
