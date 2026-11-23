# Execution validation — 23 November 2026

All checks here use development or fabricated data. No official test records, IDs, labels or lengths were accessed. Synthetic workflow tests use temporary invented records, including an invented ZIP member named test.jsonl; those are not benchmark test records.

| Check | Result |
| --- | --- |
| Automated suite, including inherited regressions | 49 passed; 11 new execution tests |
| Production source preprocessing against frozen dev | All 982 documents match |
| Chosen fixed-window selections and predictions | 42,226 checks match reviewed LONI outputs |
| Chosen PGR selections | 2,946 cases match |
| Prespecified paired comparison entry point | All 11 intervals reproduced with 20,000 resamples |
| Complete production prediction function using saved neural scores | 118 method checks across two dev documents pass |
| Live sentence segmentation | Two dev documents match prepared inputs |
| Complete reporting path, including proxy diagnostics | Two dev documents; 462 score rows checked independently; 100 resamples for this integration check only |
| Slurm Bash syntax and Python compilation | Passed |

The production bootstrap count remains 20,000; the smaller reporting integration run is only a software check, not a replacement inferential analysis. The full reviewed dev analysis remains authoritative.

Tests cover pre-access guards, explicit package-bound authorization, gold-free prediction records, safe paths, eligibility and final-window overlap, valid CELEX parenthetical identifiers, candidate misses, random-seed averaging, the joint primary gate, original H3's additional direction requirement, unsupported populations, degenerate geometry/fallback reporting, per-document tamper checks, prediction sealing before evaluation and completed-stage reuse. A reporting integration check separately exercises adjusted frequency effects, subgroup tables, literal matching, overlap, proxy evidence and the result-file pipeline.

The full dev replay exposed valid CELEX identifiers with parentheses; the new loader was corrected and the all-document replay then passed. The implementation reuses the frozen selector functions; no selector or concept-text tuning was performed. The final diagnostic additions only record existing geometry/fallback outcomes and have dedicated automated coverage.

No local live E5 GPU run is claimed. The machine has no GPU, and the final selected-only production batching differs from the dev grid's shared batching. Run the new dev-only A100 smoke on LONI before any separate test authorization. It requires exact candidate, selected-window and prediction agreement, matched accounting, and a reported raw-score discrepancy no greater than 1e-4. A failure blocks authorization; do not relax the check or replace outputs.
