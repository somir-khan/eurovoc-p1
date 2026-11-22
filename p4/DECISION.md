# P4 continuation decision — 21 November 2026

**Outcome A: continue to a bounded confirmatory study. The development winner is centrality (`mmr:1`), not cluster-representative selection. Test access remains unauthorized.** This decision applies revision 8 DRAFT v3, sections 6.1–6.3, to the completed, independently checked P3 run. It does not establish a new method or guarantee a paper.

## Evidence for the decision

The primary development population contains 982 documents and 1,124 pooled-tail gold occurrences. At four 64-token windows, with the locked E5/S2 reader, 200 candidates and max aggregation:

| Selector | Tail hits | Tail recall@5 | Difference versus lead-4, percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Lead-4 | 119 | 10.59% | — | — |
| Random, five-seed mean | 106.4 | 9.47% | — | — |
| **Centrality** | **141** | **12.54%** | **+1.96** | **+0.09 to +3.75** |
| Cluster representatives | 121 | 10.77% | +0.18 | −1.67 to +2.08 |
| Candidate-informed | 97 | 8.63% | −1.96 | −3.53 to −0.44 |

Centrality also beats random by **3.08 points [1.74, 4.44]**. It therefore satisfies the preset outcome-A rule. These are exploratory development intervals, unadjusted for tuning and winner selection; the lower bound against lead is close to zero. The independent audit checked 995 output hashes, reproduced 66,776 rankings and 36 paired intervals, and verified centrality's selections on all 982 documents.

## What happened to clustering

The selected clustering configuration is still `cluster:centroid_euclidean`. At the primary budget it did not establish an improvement over either lead or random: its interval against random is **−0.04 to +2.66 points**. Its positive two-window result is retained as a secondary observation; it does not replace the primary four-window result. P1's minority-cluster and representative-hit diagnostics also did not support the proposed rare-concept mechanism.

The winning MMR weight is 1, which removes the diversity penalty and ranks windows by cosine similarity to their document's mean embedding. Thus the pilot supports simple centrality in this setting, not a benefit from diversity, clustering or preferential protection of rare concepts. The tail-minus-frequent improvement over lead is only **+0.71 points [−1.42, 2.78]**. The original clustering H3 remains an unconfirmed hypothesis; it is not renamed as a successful centrality hypothesis.

## Scope and limitations carried forward

- Keep all **7,201 concepts**, aligned EuroVoc 4.8 text, and the entire P2 reader/candidate specification. Only 396/1,124 development tail occurrences enter E5's candidate lists. BGE and MPNet had higher candidate coverage; that does not justify replacing the preset primary reader.
- The budget limits **reranking**. Candidate retrieval embeds all document windows and considers the full vocabulary. Count this work in total cost.
- Lead-8 reaches 11.48%; compare each selector with lead at its own budget. Neither segmentation gains nor the historical-prefix gap establish that later passages caused an improvement.
- Absolute recall remains low; zero-shot support is only 31 development positives. Frequency bands are not controlled training-support experiments, and proxy evidence is not expert-validated passage evidence.
- The 32-document warm timing sample suggests about 6.79× less time for centrality-4 than full input, but matched-budget selectors cost almost the same. This is preliminary evidence about budgeting, not a centrality-specific or cross-reader efficiency claim.

## Decision and next boundary

Finalize the [confirmatory design](CONFIRMATORY_PLAN.md), with centrality fixed as the primary selected system and the full revision-8-v3 control suite retained. Implement and validate the missing controls on development data, complete the prescribed bounded calibration, then seal a separate execution manifest. This P4 record finalizes the design; it is **not** a completed confirmatory implementation or permission to inspect test data. Any later test access needs the user's explicit instruction. No P2 settings, P3 results or source-plan text are changed.
