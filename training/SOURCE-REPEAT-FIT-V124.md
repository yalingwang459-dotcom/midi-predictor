# v124: can the current core fit genuine repeat/exit source contexts?

TRAIN-only fit-capability diagnostic, **not a general music model or repetition fix**. Both audited v121expanded parents (seeds17/29) are retained. This diagnostic branch is not the v106 common generalization-control lineage and its fitted weights are not used to initialize v125. No validation, v112 or Boismortier Op40 row is evaluated or optimized here.

## Frozen design

Before optimization, select all141old TRAIN positions with at least3actually observed equal-pitch attacks:70true next-repeat and71true next-exit. All141model-visible input sequences are distinct, and every exact next pitch is representable. No source note, future target or legitimate repetition is rewritten; no exit/repeat quota or new teacher is introduced. The threshold selects a diagnostic training subset, never a generation cap.

For each seed, copy the corresponding fixed v121expanded weights and unchanged TRAIN timing vocabulary into the original core. Fresh AdamW lr.001, decay.01, clip1; all original parameters trainable; unchanged pitch CE+.3role/duration/wait CE. Uniform source-position shuffled full passes with carried tails,128positions per batch,512updates. Report all0/128/512points, without stopping or selection when a desired fit appears. No extra binary gate, class weights, negative target penalty, reranker, grouped decoder or runtime repair.

## Every checkpoint

| Seed/updates | Correct actual exits /71 | Correct actual repeats /70 | Exact pool next-pitch accuracy | Other old TRAIN next-pitch accuracy |
| --- | ---: | ---: | ---: | ---: |
| 17/0 | 2 | 70 | 49.65% | 50.45% |
| 17/128 | 49 | 70 | 76.60% | 33.89% |
| 17/512 | 71 | 70 | 100.00% | 24.68% |
| 29/0 | 5 | 67 | 48.94% | 51.75% |
| 29/128 | 57 | 69 | 84.40% | 39.53% |
| 29/512 | 71 | 69 | 99.29% | 26.53% |

The two final models recognize every actual exit in this subset while retaining70/70or69/70legitimate repeats. Seed29still mispredicts one legitimate repeat, preserved as a failure. Final exact joint four-head accuracy is97.16%for both seeds, not100%. No free-generation or generalization success is asserted.

The sharp degradation on the remaining5843old TRAIN positions is equally important. Concentrated fitting is not a usable model update. These are all training-position scores, not heldout accuracy, musical quality, classical composition-law certification or Mac latency. The experiment shows the current core can nearly fit this narrow finite subset under concentrated source supervision; it does not isolate whether a broader failure is caused by optimization interference, capacity, representation, corpus coverage or decoder behavior.

## Verification and next matched trial

Independent cold training replay starts from each parent and reproduces all1024optimizer updates. Model and optimizer tensors match exactly at every0/128/512point, as do source schedules, all846pool pitch decisions, source metrics and old TRAIN remainder scores. Parent hashes and source-pool content are checked.475unit tests pass. All six model snapshots and full optimizer/RNG states are archived; nothing is installed or promoted.

The next v125trial keeps identical normal-source replay in both arms and changes only the supplementary old-source positions: uniform old versus the141real repeat-tail positions. Cohort exposure, model, loss, optimizer, timing vocabulary, seeds and budget are matched; legitimate repeats remain. Its parents are the two original v106expanded512controls with common TRAIN-only vocabulary expansion, **not these deliberately overfitted weights**. Report retention, exact source predictions and raw continuation failure counts together. Historical v18unlikelihood and v22frozen-base calibration are already tested approaches; this is ordinary full-core source exposure with matched replay, not a claim that those ideas are new.
