# Confirmatory design following P4 outcome A

Status: design finalized before test access, 21 November 2026. Governing document: `Chunk_Selection_Plan_Paper1_rev8_DRAFT_v3_2026-11-13.md`, especially sections 2c, 6.1–6.3 and 7. The source plan and [P2 freeze](../p2/FREEZE.md) remain unchanged. [DECISION.md](DECISION.md) records the development outcome; `plan.json`, `evidence.json` and `LOCK.json` make this decision auditable.

## 1. Question and explicit post-development amendment

**Primary confirmatory question:** with the frozen E5/S2 pipeline and all 7,201 EuroVoc concepts, does selecting four windows by document centrality improve pooled-tail micro recall@5 over both lead-4 and five-seed random-4 on the official held-out test population?

Centrality was selected on development data as `mmr:1`. It is an existing simple selection rule, not a new method. This centrality question is a declared post-development, pre-test addition to revision 8 v3. It does not retroactively replace the original H3 about cluster representatives. Retain clustering and test its original prediction separately; report the negative primary pilot result regardless of the test result.

The primary conclusion is confined to this reader, corpus, eligible length population and reranker budget. New controls may beat centrality on dev or test; disclose that outcome without replacing centrality, changing the primary budget or conducting a second test-driven search.

## 2. Inherited configuration and access boundary

Inherit `p2/freeze.json`, `p2/LOCK.json`, `models.lock.json` and their exact model revisions, input hashes, concept text, window construction, score orientation, tie handling and candidate rules. Primary: E5-base-v2, 64 source-token windows, BGE reranker S2, max aggregation, R1=max, m=200. No model fitting, concept-text revision, train-seen filtering, deprecated-concept filtering, graph expansion or candidate-list change. Training label counts are evaluation strata only.

Use 2, 4 and 8 windows: source-token budgets 128, 256 and 512. Four windows is primary. Fixed-window comparisons use the same windows and per-document candidate list; selecting fewer windows never changes candidate retrieval. All document windows are encoded for R1. Full-input and the frozen historical-prefix reference remain references, not ceilings.

**No test records, texts, labels, IDs, lengths or eligibility lists are to be read or enumerated at P4 or during dev calibration.** Test counts are unknown. Before future access: implement controls, finish dev choices under section 4, validate budgets and score paths, seal code/configuration/input hashes in a pre-test execution manifest, and obtain the user's instruction to proceed. A design lock is not an execution lock. After authorization, use label-independent eligibility, freeze predictions before evaluation, and evaluate once with the locked analysis. Any correction after access must be versioned and disclosed, never silently substituted.

## 3. Populations and metrics

Use the official test split, without resplitting or a handpicked subset. For each k, E_k requires `n_windows >= 2*k` and `content_tokens >= max(2*k*64,1024)`, computed using frozen preprocessing. Primary: E4. Budget curves: C = E2 ∩ E4 ∩ E8; also report each E_k. With these windows and the 1,024-token floor these populations should coincide; verify that from preprocessing when access is authorized, rather than copying the development count of 982.

Primary metric: sum of top-five correct pooled-tail labels divided by **all** pooled-tail gold occurrences. Pooled tail is train frequency 0–50. Rank globally before filtering by frequency. Gold labels missing from the 200 candidates remain misses. Do not use candidate-conditional recall or a denominator capped at five. Report candidate recall separately.

Secondary tables: all labels, frequent >50, few-shot 1–50, zero-shot 0, very-low-frequency 1–5, and one-shot 1; micro and label-macro recall@5, document/label/positive counts and uncertainty. Preserve the existing macro definition. Random's primary statistic averages hits per document over the five frozen P2 seeds, then aggregates; never pool their predictions or choose the best seed. Report seed ranges separately.

The 1,000-document/50-tail-positive figures are feasibility and precision flags, not exclusion or stop rules. Report low-support bands descriptively. Undefined ratios stay undefined; disclose zero-denominator bootstrap replicates. Do not translate corpus frequency into model-training exposure or a claim about ontology knowledge compensating for missing training examples.

## 4. Required selectors and bounded dev calibration

All controls below are retained from section 6.3. Reuse P3 selections and settings without new searches. New controls use **at most six complete configurations per family**, chosen on the existing dev E4 pooled-tail metric at k=4. Ties take the first listed configuration. Carry that choice unchanged to k=2 and k=8. Log every attempted configuration, including failures and duplicates; no replacement search for a disappointing result. No joint cross-family optimization.

| System | Setting or permitted dev grid | Role |
| --- | --- | --- |
| Centrality / selected MMR | `mmr:1`, fixed | Primary selected system; one row, not two independent methods |
| MMR with a diversity penalty | `mmr:0.8`, fixed from the already completed P3 grid, best among weights below 1 | Additional diversity control; explicitly dev-selected |
| Cluster representatives | `cluster:centroid_euclidean`, fixed P3 winner | Original hypothesis, retained despite primary pilot failure |
| Candidate-informed | `candidate:10:uniform`, fixed P3 winner | Informed comparator, reported separately from label-blind controls |
| Lead-k | First k windows | Positional sanity baseline |
| Random-k | Existing P2 five seeds and document-specific nested permutations | Random sanity baseline |
| k-center | Centrality initialization, farthest-first cosine distance | One deterministic configuration |
| Largest-cluster | Same frozen k-means; take members of largest clusters first, nearest their centroid first | One deterministic salience control |
| RCD | Six coefficient triples below | Relevance/coverage/diversity control, declared fixed-window adaptation |
| GraphCluster | Cosine-edge thresholds 0.50, 0.60, 0.70, 0.80, 0.90, 0.95 | Graph-component control, declared fixed-window adaptation |
| Sentence-level PGR | MMR weights 0, 0.2, 0.4, 0.6, 0.8, 1; remaining settings below | Original sentence selection, adapted frozen reader |

For all new deterministic ties use earlier source index; for equal-size clusters/components use earliest member. Return selected content in source order. Empty or degenerate geometry has an explicit deterministic fallback and a reported count, not silent document exclusion.

**k-center:** choose the highest-centrality window first; repeatedly maximize the minimum cosine distance to selected windows. **Largest-cluster:** order nonempty k-means groups by size, then earliest member; within each group order by Euclidean distance to its centroid. Fill k slots in that order, spilling into the next group if needed. This is not the one-representative-per-cluster method.

**RCD adaptation:** let x be unit-normalized window embeddings, `K_ij=(1+dot(x_i,x_j))/2`, and `r_i=(1+cos(x_i,mean(x)))/2` (zero-mean cosine is zero). Use

`F(S)=a*sum(r_i in S)/k + b*sum_i max_{j in S}(K_ij)/n + c*logdet(I+K_S)/(k*log(2))`.

Empty-set coverage and log determinant are zero. Greedily choose the largest marginal gain, breaking ties by source index, until k windows. All window costs are equal. The six ordered `(a,b,c)` settings are `(1,1,1), (1,1,0), (1,0,1), (0,1,1), (0,1,0), (0,0,1)`. The shifted Gram kernel is nonnegative and positive semidefinite; use stable log determinants. These normalization choices and grid are this study's operationalization, not attributed defaults or an exact reproduction of the original system.

**GraphCluster adaptation:** make an undirected graph with an edge for cosine similarity at least the selected threshold, excluding self edges. Find connected components. Rank components by maximum document-centrality relevance; rank members within each component by cosine to that component's mean. Select one member per component in repeated passes until k slots are filled, skipping exhausted components. This explicitly preserves component coverage and a relevance ordering; it is a fixed-window operationalization of the published graph-component idea, not a claim to reproduce the source implementation exactly.

The RCD objective and graph-component motivation come from [Qureshi et al., Budget-Aware Routing for Long Clinical Text](https://arxiv.org/html/2605.00336v1). Their setting and units differ from this experiment. The execution manifest must record these adaptations and their source checks; source discrepancies cannot be resolved by an undocumented change after test access.

### Sentence-level PGR and fair accounting

Preserve sentence selection, rather than relabeling a chunk selector as original PGR. Use spaCy English sentence segmentation; pin the exact package and language-model artifact before dev scoring. Fit a standard lowercased unigram TF-IDF vocabulary/IDF on **development sentences only, without labels**, using scikit-learn defaults (`smooth_idf=True`, L2 normalization, no stop-word removal, no feature pruning), and freeze it for test. This corpus/reader transfer is declared; it is not a reproduction of the paper's trained DeBERTa classifier.

Use TF-IDF cosine edges >=0.10, no self edges, PageRank damping 0.85, positional prior `exp(-0.015*i)` (zero-based i), centroid-cosine prior, weights 0.4/0.6. Normalize each prior to sum one, mix, and normalize; use uniform when a prior has zero mass. Dangling transitions use the mixed prior. Iterate to L1 change <1e-6, with a 10,000-iteration hard failure boundary. The paper's prose uses PageRank importance but its MMR equation describes document similarity; **our declared resolution uses PageRank score divided by its document maximum as MMR relevance**, with TF-IDF cosine as redundancy. This is an operational interpretation, not an assertion that an unspecified author implementation has been reproduced. Published ingredients: [Rosamma et al., IEEE Access 2026](https://doi.org/10.1109/ACCESS.2026.3708100).

Select whole sentences greedily in MMR order, skipping a sentence that would exceed the source-token cap. Preserve character/source-token spans. For individual-sentence scoring, skip sentences exceeding the cross-encoder's native pair limit even with the longest frozen concept text; compute that universal capacity from all 7,201 concept strings, independent of the document's gold labels or candidate ranks. No silent truncation or unreported sentence splitting. Report skipped sentences, unselected tokens, realized tokens B_s, and empty selections. An empty selection has no predictions and zero recall; never fall back to an unbudgeted reader. A numerical or segmentation failure blocks execution rather than dropping a document.

Report two views, fixed before dev scoring:

1. **Sentence-reader view:** each selected whole sentence is scored against the same 200 candidates, then max-pooled. This respects sentence units but has variable scoring-pair counts. The cap is B=64*k; underfilled outputs are explicitly cap-matched, not falsely called exact-token matches.
2. **Matched-token and matched-pair companion:** concatenate the selected sentences in source order and repack into consecutive source-token blocks of at most 64, without overlap. Obtain the same B_s source tokens from centrality's ranked windows, shortening only its last block as needed; repack identically. Both use `ceil(B_s/64)*200` pairs and exactly B_s payload tokens. This reader adapter is explicitly secondary and does not redefine the frozen primary centrality system. Record any source-tokenization boundary discrepancies and require exact equality before accepting the paired comparison. If B_s=0 both companion outputs are empty.

Choose PGR's MMR weight by its **sentence-reader view** dev score at B=256, then freeze it for both views and all budgets. The matched companion is a control for payload and max-pooling opportunities, not a second tuning objective. Formal PGR-versus-centrality comparison uses the matched companion; display the original sentence-reader result alongside it. If the prescribed adapter cannot meet native context limits without truncation, resolve and version that implementation issue before any test access. Do not claim an unqualified win over published PGR from an underfilled or different-pair-count comparison.

## 5. Confirmatory inference and hypotheses

Resample **documents**, preserving the paired predictions, all gold labels and the random five-seed mean within each resampled document. Recalculate ratios from resampled totals, not mean per-document recall. Use the same resamples across systems. Fix seed 20261117 and 20,000 percentile-bootstrap replicates. This is an explicit pre-test precision extension of P2/P3's 2,000 dev replicates; it changes neither their results nor the P2 lock. Save sorted document IDs, resampling implementation/version and seed in the future execution manifest. Report valid replicates and use deterministic linear quantiles.

**Primary joint claim:** at k=4 on E4, centrality-minus-lead and centrality-minus-random must each have a strictly positive lower bound of its paired two-sided 95% interval. Both must pass. This intersection rule supports the single claim “better than both”; do not count a pass against only one as confirmation. No minimum-effect threshold was established by the pilot, so report magnitude and uncertainty instead of inventing a clinically or scientifically meaningful threshold after seeing test results. Failure to exclude zero is inconclusive, not equivalence.

**Secondary confirmatory family:** nine contrasts, all at k=4 on E4:

1. Centrality minus cluster representatives.
2. Centrality minus candidate-informed selection.
3. Centrality minus diversity MMR (0.8).
4. Centrality minus k-center.
5. Centrality minus RCD.
6. Centrality minus GraphCluster.
7. Centrality minus largest-cluster.
8. Centrality minus PGR in the matched-token/matched-pair companion (the explicitly different matched-payload estimand above).
9. Cluster representatives minus the best label-blind control, **selected on dev before test**, for original H3.

For contrast 9 choose the highest k=4 dev pooled-tail score among centrality, diversity MMR, lead, random mean, k-center, RCD, GraphCluster, largest-cluster and the PGR sentence-reader view; ties use lexicographic system ID. If PGR is selected, H3's contrast uses the corresponding matched-payload companion for clustering instead of centrality. Flag its changed unit adapter; require the sentence-reader comparison to have the same direction before interpreting H3. Never choose “best control” from test scores.

Use Bonferroni simultaneous percentile intervals for these nine contrasts: each interval has confidence `1 - 0.05/9`, with quantiles `0.05/(2*9)` and `1 - 0.05/(2*9)`. They are bootstrap approximations, not finite-sample guarantees. Formal secondary claims are gated on passing the primary joint claim; otherwise show estimates and intervals as descriptive. This keeps secondary discoveries from substituting for a failed primary result. Claim centrality exceeds the full strong-control suite only if **all applicable centrality contrasts** have positive simultaneous lower bounds, including the qualified PGR companion. Never promote a favorable isolated comparison to “best selector.”

For original H3, additionally require the cluster-minus-that-same-control point estimate to be positive at k=2 or k=8, as revision 8 v3 specifies. Both directions must be shown; they do not change the primary budget. If the primary centrality gate fails, H3's estimates remain available but do not become a new confirmatory headline under this amendment. Budget-2/8 tests, additional band tests, macro scores, full-input comparisons and post-hoc subgroups are descriptive unless explicitly listed above; do not claim confirmation from searching them.

## 6. Diagnostics, cost and robustness

Retain the P1/P3 diagnostic definitions: candidate coverage; literal-match floor; representative-hit and minority-cluster rates by frequency; embedding-proxy evidence retention; evidence position; and tail-minus-frequent changes. Show length and label-count strata and adjust descriptive differential-effect models for these factors. A proxy maximum or literal occurrence is not adjudicated passage evidence. Negative primary clustering evidence is not proof that all clustering approaches fail.

Report selected-window overlap, unique and processed source tokens, native model tokens, candidate pairs, full-document encoding and retrieval work, selector overhead, latency and peak memory. No duplication-removal branch is added: P3 did not trigger the preset >10% redundancy follow-up. Do not add that search after observing test performance.

Before test access, freeze a dev timing sample of up to 64 documents by ascending SHA256 of `20261117|document_id` from E4. Profile all methods/budgets on that same sample, same A100 type, precision and batches. Warm up once and collect three repeats in a seeded randomized method order; synchronize GPU measurements. Include end-to-end per-document stages and cold startup/concept embedding separately. Report medians, means, dispersion, actual payload/pairs, and runtime/memory failures. Do not infer end-to-end speed from cached score replay. Keep the earlier 32-document timing as pilot evidence, not this stronger timing design.

The finalized **first confirmatory stage is E5 only**. P2's `second_primary_reader=false` remains true. Gate 5 is explicitly unresolved until evidence across readers exists. A subsequent MPNet or other-reader replication needs its own pre-access specification and authorization, and must not be used to rescue a failed E5 primary result or silently replace it. No cross-reader, broad explanatory or robust efficiency claim is licensed by this first stage alone. No noninferiority margin is set here; similarity to full input or a nonsignificant difference does not prove matching accuracy.

## 7. Outcome handling and required execution manifest

- If the joint primary claim passes, report a confirmed centrality-versus-lead/random result in this setting, then assess the strong-control family. A known centrality rule winning does not create methodological novelty.
- If it fails, report an unconfirmed pilot effect and its uncertainty. Do not retune, change budgets, filter concepts, switch readers or reopen test for another attempt. Reassess the broader explanatory/concept research direction using the full evidence.
- If clustering fails again, retain its original hypothesis, settings, intervals and diagnostics in the report. Do not remove the arm, claim universal failure, or equate absence of significance with equivalence.
- Publication-level Gate 5 remains a later synthesis. Broader explanations require validated diagnostics and replication; robust efficiency requires cost and accuracy evidence across readers. No outcome guarantees a paper.

The future pre-test execution manifest must contain: this P4 lock hash and Git commit; P2 lock hash; final code/dependency/model and tokenizer hashes; all new-control dev trials and chosen settings; the dev-selected H3 control; TF-IDF and sentence-segmenter artifacts; PGR unit-adapter checks; exact metric/bootstrap implementation; dev timing IDs and settings; full vocabulary/concept hashes; dev/synthetic regression checks against P3; a prediction-sealing and evaluation procedure; and an explicit test-access authorization record. **This manifest has not been completed at P4.** The next authorized preparation is development-only implementation and validation, not a test run.
