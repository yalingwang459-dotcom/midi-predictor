# v125: normal-source replay plus genuine repeat-tail contexts

Four matched512update runs completed (2048optimizer updates). This is research only; no model is promoted or installed. The v124subset-fit weights are not parents.

## Predeclared matched design

Both seeds17/29 start from the corresponding original v106expanded final512 weights, semantically expanded into the same TRAIN-only timing vocabulary as v121. Same full original core, physical-MIDI mask and raw argmax. Fresh AdamW lr.001 decay.01 clip1; unchanged pitch CE+.3each role/duration/wait CE. No binary gate, special negative penalty, category weights, grouped decoding, END, forced exit, run cap, resampling or source retrieval.

Every batch has the same32old+32horn+32complete-line positions. The final32positions are uniform old TRAIN/control or uniform141genuine old3-equal-tail positions/repeat_tail. Both arms therefore receive exactly32768old+16384horn+16384complete exposures over512updates. The targeted pool retains70actual continued-repeat positions and71actual exits; no exit-only quota or source note rewriting. Shuffled complete passes carry tails. Work identity and source-frequency correlations remain, so these exposures are not independent works or work-balanced repertoire.

The purpose is to test whether common normal replay can retain ordinary source prediction while learning the under-fit contexts identified in v123. Historical v18exit-unlikelihood and v22frozen-base calibrated gates already exist; this trial uses neither their objectives nor their weights. All0/256/512milestones and both seeds are retained; no validation-selected checkpoint or further budget extension is used.

## Every nonzero milestone

| Seed/arm/update | True exits recognized /71 | True repeats retained /70 | Exact pool pitch | Other old TRAIN pitch | Old validation pitch | Reserved96 same24 | Cycles | Bounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17/uniform_old/256 | 2 | 70 | 49.65% | 51.81% | 26.00% | 4/30 | 6/30 | 24/30 |
| 17/uniform_old/512 | 2 | 70 | 49.65% | 52.05% | 25.88% | 4/30 | 11/30 | 22/30 |
| 17/repeat_tail/256 | 13 | 70 | 56.03% | 49.51% | 25.52% | 5/30 | 10/30 | 18/30 |
| 17/repeat_tail/512 | 45 | 70 | 71.63% | 49.60% | 24.75% | 4/30 | 9/30 | 23/30 |
| 29/uniform_old/256 | 1 | 70 | 49.65% | 52.05% | 26.12% | 5/30 | 9/30 | 22/30 |
| 29/uniform_old/512 | 1 | 70 | 49.65% | 52.35% | 25.70% | 4/30 | 13/30 | 21/30 |
| 29/repeat_tail/256 | 10 | 69 | 53.90% | 50.03% | 25.52% | 6/30 | 10/30 | 22/30 |
| 29/repeat_tail/512 | 48 | 70 | 77.30% | 49.63% | 24.99% | 0/30 | 6/30 | 20/30 |

At the fixed final512 milestone, reserved96 same24 is8/60control versus4/60targeted; cycles24/60versus15/60; physical-bound cases43/60versus43/60. Full96 coverage is60/60versus60/60. The entire32and96event traces, source accuracy, stops and all failures remain in the report. No structural count is a musicality score.

The old two-work validation and v112six-work roster are reused regression, not untouched evaluation. Boismortier Op40 remains unused. The pure subset-fit control showed near-perfect TRAIN fitting with severe nonpool forgetting; v125must be judged on retention and raw continuations together, rather than claiming141memorized positions solve music. Neither a good seed nor an earlier milestone is selected for deployment.

## Preservation and verification

475unit tests pass. Every model and full optimizer/RNG state at0/256/512 is retained. Independent verification reconstructs pool membership and every batch/cohort schedule, initial semantic copies, all source metrics and pool modes; checks every optimizer counter and archive/hash; cold-replays36original96continuations and12native32continuations. Each of the four256-to512optimizer segments is independently replayed, matching final model and optimizer tensors exactly (1024replayed updates total). This does not claim cold replay of the first half of v125training; all initial and intermediate states are nevertheless checked. The v124control separately has exact full1024update replay.

CPU research checks do not certify minimum-MacBook request latency. Existing models/source quarantines are preserved. No installer, background scheduler or production corpus clearance is introduced.

## Paired failures and remaining costs

Final source-exit classification is not exact note prediction. The targeted models classify45/71and48/71source exits as changes, but match the **actual next pitch** on31/71and39/71; both controls match0/71. Both targeted finals retain all70legitimate repeat targets. These are still TRAIN-position results.

Post-training paired-case analysis (`repeat-replay-v125-paired.json`) shows seed17resolves1old same24case, retains3and introduces1newcase; seed29resolves4and introduces0. Thus the combined net reduction8→4contains5resolved and1introduced case, not uniformly safe improvement. Both seeds and all failures remain. Sustained directional24cases change49/60control to46/60targeted, while physical-bound cases remain43/60; that pervasive range drift remains unresolved. Counts do not certify musical development.

At final512, retention/generalization metrics also show costs:

| Seed/arm | Horn TRAIN pitch | Complete TRAIN pitch | Reserved source pitch |
| --- | ---: | ---: | ---: |
| 17/uniform_old | 38.88% | 31.79% | 30.57% |
| 17/repeat_tail | 38.51% | 31.92% | 29.42% |
| 29/uniform_old | 37.27% | 30.93% | 30.93% |
| 29/repeat_tail | 37.95% | 30.91% | 30.20% |

Together with the other-old TRAIN and old-validation declines in the milestone table, these mixed costs prevent a production or musicality claim. This is more informative than the v124concentrated-fit result, but it does not solve repeated notes or excessive stepwise development. Future work must account for newly introduced failures and context transfer; do not simply extend this budget or select seed29as the delivered model.
