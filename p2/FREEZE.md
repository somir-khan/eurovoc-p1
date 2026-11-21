# P2 freeze for the EuroVoc evidence selection pilot

This record freezes the primary P3 configuration under revision 8 DRAFT v3, using the completed P1 results. The user authorized keeping all 7,201 concepts and locking P2 before P3. The machine-readable specification is `freeze.json`; `LOCK.json` binds the specification, supporting evidence, population IDs, verifier and P1 dependencies to their SHA-256 hashes. The Git commit containing this record identifies the locked version. P3 has not been run by this freeze.

## Frozen primary experiment

| Component | Fixed choice |
|---|---|
| Prediction vocabulary | All 7,201 benchmark concepts; no train-seen, dev-seen or deprecation filter and no replacement remapping |
| Concept resource | Aligned EuroVoc 4.8, release 20180621-0; unchanged P1 preferred labels, alternative labels, definitions and scope notes |
| Encoder | `intfloat/e5-base-v2` at revision `f52bf8ec8c7124536f0efb74aca902b2995e5bcd`; masked mean, normalized vectors, `query: ` prefix on both sides |
| Scorer | Frozen `BAAI/bge-reranker-base` at revision `2cfc18c9415c912f9d8155881c133215df768a70`; window first, concept second |
| Unit | 64 content tokens under the frozen P0 BGE tokenizer; original source spans and text slices |
| Candidates | R1-max over every document window, top 200 from the full vocabulary; identical lists for all selectors |
| Aggregation | Maximum raw reranker score over selected windows; global top five, ties by lexicographic concept ID |
| Primary budget | Four windows, 256 processed source tokens |
| Secondary budgets | Two windows / 128 tokens and eight windows / 512 tokens |
| Population | 982 dev documents in each E2, E4, E8 and their intersection C; exact IDs in `populations.json` |
| Primary metric | Pooled-tail micro recall@5 at k=4 on E4, with all 1,124 tail positives in the denominator |
| Bands | Train frequency >50, 1–50, 0, 1–5, 1, pooled 0–50, and all; overlapping bands labeled |
| Uncertainty | Paired document bootstrap, 2,000 replicates, seed 20261117; exploratory intervals |

Training frequencies are used only to define evaluation strata, never to exclude or rank candidate concepts. There are 4,108 train-seen and 3,093 train-unseen concepts. Of the full vocabulary, 3,004 are absent from both train and dev; this is not evidence that they are invalid concepts. The 31 zero-shot occurrences refer to this eligible dev population, not the complete dev split (89 train-unseen concepts and 96 occurrences).

The budget limits the **reranker stage**, not all document access. Every method still embeds the full document and constructs candidates. Report processed and unique source tokens separately because the final window can overlap its predecessor. Native model tokens and repeated concept text are additional accounting quantities.

## P3 selectors and tuning limits

Lead selects the first k windows. Random uses five fixed seeds, 20261117 through 20261121. A document-specific PCG64 permutation is derived from the seed and SHA-256 of its ID; each budget takes a prefix of the same permutation, without replacement. Windows are passed to the reader in source order. The exact seed derivation is in `freeze.json`.

The random baseline is the mean of the five seeds' per-document hit counts, not a union of their predictions and not the best seed. Paired intervals resample documents against that mean while holding the five seeds fixed. Also report all five seed scores and their range. Label-macro recall is averaged across seed-specific macro scores.

| Family | Fixed search |
|---|---|
| MMR | Relevance is cosine to the document mean embedding; redundancy is maximum cosine to already selected windows, zero for the empty set. Six relevance weights: 0, .2, .4, .6, .8, 1. |
| Cluster representatives | Euclidean k-means on normalized vectors, k clusters, 10 initializations, seed 20261117, Lloyd algorithm. Four representative variants: nearest centroid or medoid, each with Euclidean or cosine distance. |
| Candidate-informed selection | Greedy weighted facility location over the top q frozen R1 candidates; q=10,20,50 crossed with uniform or reciprocal-log-rank weights. Similarity is (1+cosine)/2 and empty-set coverage is zero. |

The default cluster method is nearest centroid with Euclidean distance. A medoid minimizes summed within-cluster distances. Distance ties and greedy ties choose the earlier window. Degenerate clustering with fewer than k nonempty clusters takes their representatives and fills the remaining slots with earliest unselected windows; every fallback is reported. Equivalent configurations are recorded, not replaced by additional searches.

Each family chooses its configuration once using primary pooled-tail recall on E4 at k=4, then reuses it at k=2 and k=8. Exact score ties use the listed grid order. Report every tried configuration and the original cluster default. The allowance never exceeds six configurations per family and does not grow after a loss. No second reader pipeline, larger candidate list or alternative concept representation is included.

## Comparisons and diagnostics

Compare every selector against lead at the **same budget** and against the five-seed random mean. In particular, eight-window claims must use lead-eight. Candidate misses stay in all main denominators; conditional recall among retrieved labels is descriptive only. Report micro and label-macro recall by band with supports, marking fewer than 50 positives as low support. No band-specific ranking is allowed.

Bootstrap the same document indices across paired methods and recompute denominators and macro scores. Keep the selected configuration fixed within the bootstrap; intervals do not correct for tuning or winner selection. There is no fixed 1.5-point detectable-effect rule. After P3, estimate detectability from the actual paired per-document variance under explicitly stated assumptions.

Report best-proxy window retention, R1 argmax retention, representative rank/gap for cluster selection, and frequency-dependent changes in hits adjusted for log document length and gold label count. `freeze.json` fixes the difference-regression and document-bootstrap definitions. Lexical misses remain unknown. These proxies do not establish passage-level evidence or a causal mechanism.

For every selector and budget, report the fraction of selected windows with cosine above 0.95 to another selected window in the same document. A share above 10% flags the plan's optional later redundancy analysis; it does not expand the P3 search automatically.

A literal-label sanity diagnostic is specified for later execution: match preferred and alternative labels from all 7,201 concepts within the existing 64-token windows, using the P1 lexical normalization. Rank by longest matched alias, then earliest matching window and concept ID. Return at most five matched concepts without padding. Report full-window and lead-2/4/8 results with the same gold denominators. This diagnostic bypasses R1, has no tuning, can miss phrases crossing window boundaries, and cannot change the primary reader choice. It is neither exact-set accuracy nor a guaranteed performance floor, and is not an outcome-A selector competitor. It has not been run at P2.

P3 may reuse the saved all-window scores and embeddings after hash verification. Cached replay is not a latency benchmark. An efficiency claim requires measured shared embedding and candidate cost, selector overhead, reranker pairs, end-to-end latency and peak memory on the same hardware. The selected reranker uses k times 200 window-concept pairs; full-document costs remain additional.

## Limitations recorded before P3

- **E5 is selected by the preset rule, not established as superior.** On common226 its selection-score advantage over MPNet is 0.46 points, with paired 95% interval −1.91 to +3.06. MPNet's point score is higher on the 982-document population. The rule and selection population remain unchanged.
- **Candidate coverage is weak and lower for E5.** Tail candidate coverage on E4 is E5 396/1,124 (35.23%), BGE 490/1,124 (43.59%), and MPNet 516/1,124 (45.91%). The 728 E5 candidate misses are unreachable under frozen R1. Candidate recall is an upper bound, not a guaranteed attainable recall@5.
- **Absolute accuracy is low.** Full-input tail recall is 10.32%, lead-four 10.59%, and lead-eight 11.48%. Full minus lead-four is −0.27 points, interval −1.88 to +1.20. This does not establish equivalence or absent selection opportunity.
- **Historical-prefix comparisons confound coverage and scoring.** Its 0.98% tail recall versus segmented lead-eight's 11.48% cannot demonstrate a benefit from later content. The historical prefix is shortened per concept to model capacity. It is not a strict 512-content-token reference, and full max aggregation is not an oracle.
- **Scope is the 64-token regime.** Larger-window S2 configurations performed worse in P1. This does not establish that other rerankers or longer-context systems would behave similarly.
- **The proposed rare-concept mechanism lacks support.** The proxies show no descriptive enrichment of tail concepts in small clusters and often disagree about localization. This neither proves absence of relevant content nor rules out other reasons for clustering to help.
- **Zero-shot evidence is sparse.** There are 31 zero-shot and 26 one-shot positives in E4. Report counts and uncertainty without a capability or sample-efficiency claim. Frequency bands describe the corpus, not the frozen models' supervision.
- **This is not an ontology-only system.** Pretrained models provide learned knowledge, and dev labels selected the configuration. Only 15% of the concept vocabulary has English definitions or scope notes; graph relationships are not used.
- **Generality is limited.** A negative P3 result concerns this reader, candidate stage, corpus stratum and budgets. It does not show that selection cannot help a stronger mapping system.

The existing P1 rule already chose max aggregation: top-two mean improved full input but did not meet the paired-improvement requirement for lead-four. The current evidence does not authorize replacing it. Train-seen filtering, label-only text, MPNet as a second pipeline and graph expansion remain deferred.

## Continuation and change control

Apply revision 8 v3's P4 rule after P3. Outcome A requires a cluster, MMR or candidate-informed selector to beat both lead-four and the random mean on the primary metric, with both exploratory paired intervals excluding zero in the positive direction. An informed-selector win must not be presented as a clustering win. Outcome B permits only bounded explanatory work if no selector clears A but credible diagnostic patterns emerge. Outcome C stops or reframes the selector study if neither gains nor meaningful patterns appear. The B/C diagnostic judgment belongs in a reasoned memo, without inventing a new numerical threshold. No test records are used in P2 or P3.

Do not overwrite this record or `LOCK.json`. Any later amendment requires a new dated record and commit, the reason, affected hashes, and disclosure of results already seen. Preserve this original lock.

Run `python p2/verify_freeze.py --results-root PATH_TO_P1_RESULTS` before P3. Without the optional results path, the verifier checks the frozen record, P1 dependencies and input bundle; with it, it additionally checks every recorded cached artifact. Hashes for tracked text normalize Windows CRLF to LF; input and result artifacts use raw bytes. Verification does not run inference, selectors or test evaluation.
