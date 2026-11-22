# Development-only validation — 21 November 2026

The missing P4 controls are implemented: k-center, largest-cluster, RCD, GraphCluster, sentence-level PGR and its matched-payload companions. Existing centrality, diversity MMR, cluster representatives, candidate-informed selection, lead and random are retained. P2, P3 and P4 locked files remain unchanged. No test records were opened or enumerated.

## Checks completed locally

| Check | Result |
| --- | --- |
| Automated tests, including existing P1/P3 regressions | 38 passed; 19 are new-control tests |
| Fixed-window controls on the entire frozen dev population | 982 documents completed |
| Independent replay of saved prediction lists from P1 logits | 72,668 lists reproduced |
| Dev sentence preparation | 40,512 sentences; all 982 original-text hashes match P2 |
| All PGR grid/budget selections and both matching adapters | 17,676 cases passed; no gold evaluation in this audit |
| Live selection/segmentation path against prepared dev inputs | 116 method/budget checks on two documents passed |
| Actual frozen reranker, limited CPU integration | Two dev sentences × four concepts; finite scores and zero concept shortening, including a 243-native-token concept |
| Bash syntax of setup and three Slurm scripts | Passed |
| Python dependency consistency | `pip check` passed |
| Current implementation identity versus the final fixed-window run | Match |
| P2/P3/P4 inherited locks | Passed |

Tests include independent scalar/set-objective checks for RCD and k-center, a linear-system PageRank oracle, graph-component coverage, degeneracy/ties, empty/overlong sentences, candidate misses, random averaging, token matching, persisted workflow resumption and raw-score tamper rejection.

## Adapter correction found during dev validation

The initial budget audit found 139 configuration/budget cases where frozen cluster windows supplied fewer actual standalone tokens than their nominal source spans. The separate clustering/PGR companion now uses the smaller available payload on both sides; no non-cluster evidence is added and no document is dropped. The centrality/PGR pair remains at the PGR sentence selection's actual B_s tokens.

Across the 17,676 final cases, 1,744 centrality/PGR pairs needed an extra packed unit to preserve literal text and measured token equality at WordPiece boundaries. The largest companion used nine units at the 512-token cap. Each pair still has exactly equal actual source-token counts, per-unit lengths and scoring-pair counts. These are supplementary reader adapters, not changes to primary centrality or original sentence-level PGR. The explicit pre-test refinement is recorded in [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Preliminary fixed-window development results

The following are development point estimates, not held-out confirmation or a new winner-selection rule. PGR scoring is still pending on LONI.

| System | k=4 pooled-tail recall@5 |
| --- | ---: |
| Centrality, frozen primary | 12.544% |
| Diversity MMR, lambda 0.8 | 12.189% |
| Cluster representatives | 10.765% |
| Candidate-informed | 8.630% |
| Lead-4 | 10.587% |
| Random, five-seed mean | 9.466% |
| k-center | 8.363% |
| Largest-cluster | 12.544% |
| RCD, coefficients (1,1,0) | 12.989% |
| GraphCluster, threshold 0.90 | 12.900% |

RCD and GraphCluster have slightly higher dev point estimates than centrality. Centrality remains the P4-frozen primary system; it is not claimed to be the best of the expanded control suite. These control settings result from the prescribed six-setting grids. The final H3 comparator is not selected until sentence-level PGR's dev run is complete. Repeated implementation checks used the same configurations and did not expand any search grid.

## What is still pending

The full live GPU smoke, all-document PGR/companion scoring and 64-document three-repeat GPU timing have **not** run locally. The computer has no GPU. The [LONI guide](../CONFIRMATORY_RUN_GUIDE.md) provides those jobs, their completion markers, resume rules and output locations. A successful local CPU integration check is not a substitute for the server smoke.

The additional transfer archive is `confirmatory_dev_inputs_2026-11-21.tar.gz` (3,368,508 bytes), SHA256 `79dfae4e0e8b411a82619e8f7edb6a344bbe893315ee9fe2bfaffe1adcde1ea6`. Its three members are only the prepared dev sentences, TF-IDF resource and manifest. Full local evidence is saved outside Git in `outputs/confirmatory_implementation_2026-11-21/validation.json`, with fixed-window results in that folder's `fixed_dev_final/` directory.

The future execution manifest remains a draft until GPU outputs and timing are reviewed and a separate freeze is made. Test access is not authorized by these jobs.
