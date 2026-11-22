# P1 EuroVoc reader and candidate check

This package runs P1 from revision 8 DRAFT v3 using the aligned historical EuroVoc 4.8 resource. It compares the three named encoders and two scorer types, with 64, 128 and 256 source-token windows. It does not run selector experiments, train models, open test annotations, or lock P2.

The completed P1 results have a separate [P2 freeze record](p2/FREEZE.md), with the full 7,201-concept vocabulary retained. Its settings, limitations, population IDs and artifact hashes are fixed in `p2/freeze.json` and `p2/LOCK.json`. The P1 commands remain unchanged. The [P3 server run guide](P3_RUN_GUIDE.md) describes the new selector runner, tests, smoke job and full job. P3 verifies the existing P2 lock and cached P1 files before executing.

The completed P3 pilot has a [P4 decision record](p4/DECISION.md) and [finalized confirmatory design](p4/CONFIRMATORY_PLAN.md). Outcome A proceeds with centrality (`mmr:1`); clustering did not pass the primary pilot comparison. The P4 design lock retains all required controls and prohibits test access until development-only preparation, a separate execution lock, and user authorization are complete. Verify this record with `python p4/verify_lock.py`.

The [development-only confirmatory run guide](CONFIRMATORY_RUN_GUIDE.md) covers the missing controls, additional sentence bundle, LONI setup, GPU smoke test, full dev calibration and separate live timing job. The [implementation note](confirmatory/IMPLEMENTATION.md) documents the exact-token companion adapter refinement. No test-data runner is included.

The GPU scripts follow your supplied `run_frozen_replication_c4_a100.sh`: `gpu2`, `loni_driftaudit`, one A100, 13 CPUs, 96 GB, eight hours. Three array tasks run serially (`%1`), one per encoder. Each task evaluates S1 and S2; S2 is the same pinned BGE reranker with that encoder's candidates.

## Files to transfer

Put this folder's code, protocol, `models.lock.json`, `model_metadata/`, and `tests/` in your GitHub repository. `.gitignore` keeps data, model weights, caches and results out of Git. Do not upload the entire `D:\Free Text Mapping` workspace.

### First upload from Windows to GitHub

Create an empty GitHub repository, for example `eurovoc-p1`, using your preferred visibility (private is suitable for work in progress). Do not initialize it with a README, licence or `.gitignore`, because the local folder already contains files. In Windows PowerShell, replace `YOUR_GITHUB_USERNAME` below with your GitHub username:

```powershell
cd 'D:\Free Text Mapping\p1_eurovoc48'
git init
git branch -M main
git add .
git status --short
```

Check that `inputs/`, `models/`, `results/` and `.venv/` are absent from the staged list. Then upload:

```powershell
git commit -m "Prepare EuroVoc P1 pilot and LONI smoke test"
git remote add origin https://github.com/YOUR_GITHUB_USERNAME/eurovoc-p1.git
git push -u origin main
```

Use your existing GitHub sign-in when Git prompts. If this folder is already a Git repository with an origin, inspect `git remote -v` and `git status` first and reuse the existing repository rather than adding origin again. The included `.gitattributes` preserves Linux line endings for job scripts.

### First download to LONI

Log into LONI as you normally do and move to your usual work/project directory. Use the repository URL and authentication method that you use for your other projects:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/eurovoc-p1.git
cd eurovoc-p1
git log -1 --oneline
```

`git clone` is needed only once: it creates the local repository. On later visits, update that existing copy with `git pull --ff-only`, as described below. Private repositories require your existing GitHub authentication on LONI; a GitHub account password is not a substitute for a configured credential/token or SSH key.

Clone that repository on LONI. Transfer the separate `p1_eurovoc48_inputs.tar.gz` into the repository directory and extract it there:

```bash
tar -xzf p1_eurovoc48_inputs.tar.gz
```

The resulting `inputs/` folder contains only the 982 eligible development documents (already chunked), 7,201 aligned concept records, their prepared English text, and training frequency counts. It contains no test records and no original corpus archive. The input manifest verifies hashes before every run.

Use your normal file-transfer application to place the input archive alongside `setup_loni.sh` in the cloned repository. Git does not transfer this archive because data are deliberately excluded from the code repository.

### Later code updates

After editing locally, commit and push from the Windows code folder:

```powershell
git add .
git diff --cached --stat
git commit -m "Describe the P1 update"
git push
```

On LONI, from inside the existing repository, while no pilot job is running:

```bash
git status --short
git pull --ff-only
git log -1 --oneline
```

If Git reports conflicting local changes or divergent history, inspect them instead of forcing an overwrite. Do not pull new code during a running or checkpoint-resumed experiment. The run fingerprint must stay fixed across resumes; an intentional code/protocol change may require a separate run directory. There is intentionally no automatic `git pull` inside either Slurm script, so queued jobs cannot silently change their code version when they start.

## Prepare the environment

Load the Python 3.11 or 3.12 environment you normally use on LONI. Your example script did not specify a module name, so none is invented here. Run:

```bash
bash setup_loni.sh
```

The setup installs pinned PyTorch 2.9.1 with CUDA 12.6 wheels and the application dependencies into `.venv`, verifies the inputs and metric tests, and downloads only the pinned public model files. The NVIDIA driver on the compute node must support the selected CUDA runtime; the smoke job checks actual availability. Setup/download commands need internet access. Model inference runs only inside the allocated GPU jobs, with network access disabled by environment settings.

The final environment versions are saved in `results/environment.lock.txt`. Keep that file with results. The model commits are fixed in `models.lock.json`; do not rerun `lock_models.py` to update versions during P1.

## Submit a small GPU check first

```bash
mkdir -p logs results
sbatch run_smoke_a100.sh
```

Check its log for four `SMOKE PASSED` messages and inspect `results/smoke_*_cuda.json`. This run uses two windows and eight concepts per model and never evaluates gold labels or chooses a configuration. It verifies GPU execution and pair construction; its timing is not an estimate of full-job duration.

## Run P1

```bash
sbatch run_p1_a100.sh
```

The job array maps `0=bge`, `1=e5`, `2=mpnet`. It writes results under `results/<encoder>/` and logs under `logs/`. It first embeds all windows, evaluates R1-max/R1-mean at m=50/100/200, and evaluates the full-input and lead readers. It then scores the selected candidate lists with S2, computes the P1 diagnostics and writes `COMPLETE.json` for that encoder.

The cross-encoder can require millions of pairs. Eight hours is a checkpoint interval, not a promised completion time. If a task reaches the time limit, resubmit the same array entry; completed documents are reused:

```bash
sbatch --array=0 run_p1_a100.sh
```

Replace `0` with the unfinished entry. Do not run two copies of the same encoder simultaneously. Leave the code, protocol, inputs and model lock unchanged between resumes; a fingerprint guard rejects mixed runs. Any intentional methodological change requires a new result directory, and should be documented before inspecting new results.

After all three encoder folders contain `COMPLETE.json`, collect the results:

```bash
source .venv/bin/activate
python collect_results.py
```

The summary includes candidate recall, full/lead scores with bootstrap intervals, aggregation checks, Gate 1 proxy diagnostics, Gate 2 paired comparisons, and `P1_choice_for_P2_review.json`. Download `results/summary/`, the three `environment.json` and `run_identity.json` files, the preflight report and job logs for review. Keep the complete `results/` directory on LONI for reproducibility and future P3 reuse.

## Decisions recorded before results

`protocol.json` is authoritative for this implementation. These choices resolve details left open in the plan:

- P0 supplies only 982 eligible dev documents, so P1 uses all of them rather than adding short documents to reach a few thousand. Comparisons that choose the unit and reader use the same 226 documents eligible at k=4 for all three sizes. Results on each unit's own E4 are also reported.
- The concept vocabulary is all 7,201 benchmark descriptors. No test-derived 4,271-label restriction is inferred. This is stated in every result summary.
- R1 variant and candidate count are chosen by all-gold candidate recall on the shared population. The smallest m within two percentage points of recall at 200 is selected.
- A unit is excluded within a reader if its full-input pooled-tail recall is more than two percentage points below that reader's best unit on the shared population. The remaining reader/unit combination is chosen by the mean of full-input and lead4 tail recall; tie rules are fixed in the protocol.
- Max remains the aggregator unless top-two mean improves both full-input and lead4 tail recall with positive lower bounds from paired document-bootstrap 95% intervals. These are exploratory dev checks.
- All source windows retain their fixed P0 token spans. Native reader token counts are audited separately. No window is silently truncated. Any overlength window invalidates that reader/unit; concept-only overflow is counted and shortens only the concept suffix.
- The historical reference starts from the first 512 source tokens but is explicitly shortened to fit the reader. For S2, the complete concept is preserved and only the document prefix is shortened to fit each pair. Actual lengths and truncation fractions are recorded. This is a capacity-limited reference, not an exact 512-content-token comparison for every reader.
- Gate 1 uses lexical and embedding proxies, never claims verified passage evidence, and keeps unmatched lexical cases unknown. Selector differential effects and selected-set duplication are P3 outputs.

## Source and preservation notes

The original benchmark concept file stays unchanged. Input provenance records its original SHA256 and the hashes of the plan, P0 audit and aligned EuroVoc exports. The full historical EuroVoc archive remains in the local project; only the necessary English derived view travels with this package.

Model usage follows the pinned official cards: [BGE](https://huggingface.co/BAAI/bge-base-en-v1.5), [E5](https://huggingface.co/intfloat/e5-base-v2), [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), and [BGE reranker](https://huggingface.co/BAAI/bge-reranker-base). BGE/E5/reranker list MIT and MPNet Apache 2.0. The checkpoint metadata and cards are saved in `model_metadata/`. The [LONI submission guide](https://hpc.loni.org/documentation/job-submission/) documents the scheduler workflow.
