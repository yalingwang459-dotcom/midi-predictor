# v309: preserve one-note behavior during recurrent training

2026-11-26. Research only. Studio and native decoder are unchanged.

## Fixed design

The v308 recurrent treatment improved two-note source accuracy and finite short-input loop checks but degraded one-note vocal source accuracy. This trial adds a training-only retention term, not a post-generation correction: KL(original parent || student) over the 128 real pitches, using only the four old-TRAIN one-note slots in each batch. Teacher temperature and KL coefficient are both 1, fixed before outcomes. The teacher is the unmodified parent, not a trained v308 candidate. It is not an oracle for musicality.

All other settings match the v308 recurrent treatments: fresh original-parent initialization, seeds 17 and 29, 200 updates each, 24 Torinesi TRAIN plus 24 old vocal TRAIN examples, the exact same row/length draws, head LR 1e-4, GRU LR 1e-5, pitch CE over original 129 output classes plus 0.1 each of velocity/onset/duration teacher NLL, AdamW and global norm clipping at 1. Other parameters stay frozen. Training uses four threads and native generation one. The frozen v308 context runs are reused controls: their 400 updates are **not new training**. This trial performs 400 new updates, not 800.

There is no new corpus, target relabeling, repeat cap, forced pitch change, inference reroll or reranking. Old vocal development and whole Rieding remain excluded from training and teacher lookup. The same repeatedly inspected development sets are used for evaluation, not a fresh final test. Pretrained Lakh overlap remains unknown; research does not establish commercial rights or stylistic generalization.

## Preflight and causal boundaries

All 4774 old-TRAIN one-note feature rows supply frozen teacher log probabilities. In 24 distributed live checks from the fixed schedules, teacher vs parent live log probability error is at most 5.73e-6 and self KL is within 1e-6 of zero. Independent probability-domain vs log-domain KL arithmetic agrees within 1.3e-17. These checks use zero optimizer updates. The teacher consumes completed observed context only, not target pitch/time. v307 packed-context and future-perturbation verification remain unchanged. The treatment only adds a loss on causal pitch logits; auxiliary teacher objectives retain their existing autoregressive boundaries.

## Evaluation and verification contract

Fixed final step 200, both seeds; no intermediate selection or coefficient search. Report parent and same-seed v308 controls for source top-1/NLL at lengths 1/2/16 and unchanged primary80/short30 native suites (24 generated note pairs each). Old length16 genuine repeats/exits/background and teacher timing/velocity NLL must also be retained. Both seeds must pass the declared checks before any promotion could be considered. Finite repetition checks alone cannot certify musicality, rhythm or phrase development; Mac latency and human musicality acceptance remain untested.

Model deltas and optimizer states are atomically saved every 50 updates. Independently replay final 50 updates per seed from the step150 state and compare losses, final weights and optimizer buffers; the first 300 updates are not independently reexecuted. Recompute source results, structurally inspect all generated note pairs, and independently regenerate four fixed native trajectories per seed. This is 100 verification updates, not additional training.

Final weight archives contain only the GRU+pitch parameter deltas and hash manifests; reconstruct using the pinned original v282 parent and strictly merge full parameter names. The original parent, features, intermediate snapshots and v309 optimizer states are outside these Git archives. This is not a full workspace backup. External optimizer paths and hashes are recorded in checkpoint reports.

## Fixed-final results: rejected for promotion

Counts are next-pitch top-1 correct at observed lengths 1/2/16. Each vocal length has 1240 targets and each Rieding length 527. These are source prediction counts, not musicality judgments.

| Model | Vocal 1 / 2 / 16 | Rieding 1 / 2 / 16 | Primary80 Same8 / alternating8 | Short30 Same8 / alternating8 |
|---|---|---|---|---|
| Parent | 287 / 270 / 409 | 28 / 70 / 182 | 2 / 3 | 0 / 1 |
| v308 control 17 | 207 / 319 / 416 | 72 / 93 / 175 | 0 / 1 | 0 / 0 |
| v308 control 29 | 198 / 325 / 416 | 65 / 80 / 183 | 1 / 0 | 0 / 0 |
| v309 retention 17 | 265 / 318 / 421 | 35 / 93 / 186 | 0 / 0 | 0 / 0 |
| v309 retention 29 | 272 / 329 / 415 | 34 / 86 / 190 | 0 / 2 | 0 / 0 |

The one-note regression is reduced but not eliminated. The 24-note continuations have no measured Same8 in either candidate, yet seed29 retains two primary-suite alternating8 failures. Shorter repeats remain: descriptive primary80 Same4 counts are 5/15 (parent11, v308 controls6/17), and short30 counts3/4 (parent5, controls4/9). Same4 is an existing recorded flag, reported descriptively after seeing the first seed; it was not added retrospectively to the predeclared acceptance test. None of these thresholds makes shorter repeats inherently unmusical or certifies musicality when absent.

Crucially, old vocal length16 repeat-exit prediction falls from parent 8/62 to **6/62 and 0/62**. Wrongly selecting the previous pitch on these exit examples occurs 44/62 and 53/62 times. Genuine repeat continuation improves from parent46/63 to49/63 and57/63. This is a failure to balance continuation and development, not a solved repetition problem. Total source counts conceal it. Both candidates fail the fixed acceptance criteria and are not installed or promoted.

This experiment supports a narrow conclusion: the training-only one-note retention loss reduces short-context forgetting, but does not solve longer-context repeat exits. Merely increasing that same retention coefficient or extending this failed run is not a justified next training step. A subsequent experiment should first audit how the shared recurrent update trades repeat-exit learning against one-note retention, using TRAIN-only evidence and matched controls. No new holdout, listening acceptance, model deployment or claim of convergence is implied.

## Completed recovery verification

Both final-50-step replays pass with exactly matching losses, final parameter deltas and optimizer buffers (100 replay operations, separate from the 400 main updates). Source pitch/cohort and auxiliary NLL results were independently recomputed; all 5280 generated note pairs were structurally verified. Eight selected trajectories, 192 note pairs, were independently regenerated exactly. The remaining trajectories were not independently regenerated. Two final weight archives round-trip to their pinned hashes. Additional failed checks include Rieding length2 NLL and short-context velocity likelihood; consult the machine-readable acceptance report for the full list. No candidate passed all criteria.

## Follow-up TRAIN-only diagnostic (zero further training)

The fixed final v308/v309 models were checked without optimizer updates or parameter changes. Forty-eight ordinal-spaced oldTRAIN one-note anchors compare their parent-retention KL gradient with the mean next-pitch CE gradient over all 173 oldTRAIN repeat exits and all 55 newTRAIN exits, separately. No development examples are used. The diagnostic protocol and input delta hashes are recorded before its results.

The new retention loss reduces anchor KL from v308 0.90971/0.90756 to v309 0.01815/0.01438. Nevertheless, gradient conflict is **not consistent across seeds**: combined old-exit/retention gradient cosines are -0.0813 for retention17 and +0.0472 for retention29; new-exit cosines are +0.0065/+0.0704. Thus this local check does not support attributing the failure simply to two universally opposed objectives. It omits auxiliary and background gradients, uses only 48 retention anchors, and does not prove the cause of the training trajectory.

The actual matched schedules contain only 237/231 full-history exit targets out of 9600 queries per seed (about 2.4%). Only 162/151 of these have requested context lengths3/4/8/16; remaining one/two-note contexts need not reveal the full-history repeat class. Background queries are9150/9158. This is a descriptive exposure count, not proof that oversampling will work. The next justified research direction is an explicitly matched TRAIN-only test of adequate observed exit supervision while preserving genuine repeats and one-note retention, rather than more updates with the identical failed objective. No extra training or inference correction was performed by either diagnostic.
