# v310: matched training emphasis on observed repeated prefixes

2026-11-26. Research experiment. No Studio or native-decoder changes.

## Hypothesis and fixed design

v309 reduced one-note forgetting but retained poor repeat-exit prediction. Its TRAIN-only audit found only162/151 repeat-exit queries with requested lengths3+ in9600queries per seed. The gradient diagnostic did not establish a consistent opposition between one-note retention and repeat-exit learning. This trial tests training emphasis with a matched computation/data budget; it does not assume that emphasis will solve musicality.

Start from the original parent, not a selected v309 checkpoint. Reuse precisely the same old/new TRAIN rows, requested observed lengths, two seeds17/29, batch48 and200updates as v309. Retain old-one-note parent KL (native128, coefficient1), pitch CE129, auxiliary velocity/onset/duration teacher NLL (0.1each), headLR1e-4, GRULR1e-5, AdamW, norm clipping1 and4training/1native threads. Only change: if the completed observed prefix contains at least3notes and the last3onset pitches are identical, multiply that query's pitch CE weight by8; otherwise weight1. Normalize by the batch weight sum. Both continuation and exit examples receive the same factor; target pitch or desired direction does not enter the weight. Auxiliary and KL weights are unchanged.

The fixed coefficient8 was selected before outcomes to raise the influence of the roughly3% observable repeated-prefix subset; no coefficient sweep or intermediate checkpoint selection. This is training-only supervision emphasis. No inference cap, forced pitch change, reroll or post-generation repair is introduced. All128real pitches remain available, including the previous pitch. Architecture/parameter count and native generation API stay unchanged.

Frozen v309 runs are same-seed matched controls; their400updates are reused and not newly performed. v310 makes400new optimizer updates. Old vocal development and whole Rieding remain excluded from training and teacher data. No new music corpus or fresh final holdout is introduced. Repeatedly inspected development, duet-derived Torinesi material, original Lakh overlap uncertainty and unresolved commercial model/corpus rights remain limitations.

## Correctness and preregistration

Before main optimization, all19200scheduled TRAIN queries were independently checked using a reversed trailing-run count. Weighted queries are308/288:162/151 exits and146/137genuine continuations. All are TRAIN with enough observed notes. One/two-note queries never receive repeat weights even if their unobserved full-source history is classified as repetitive. The normalized weighted loss and gradient agree with explicit example replication to1e-12. Old-one-note teacher alignment checks also pass; no preflight optimizer steps.

The protocol pins implementation, causal helper, control, source and feature hashes. One launch-path error referenced the new result file instead of the prior control report; it was corrected before protocol creation or any optimizer update. No training results were discarded or selected due to that launch failure.

Fixed final200, both seeds must retain source correct/NLL at observed lengths1/2/16, long-repeat/background cohorts and Rieding auxiliary/source behavior against parent. Native primary80 and short30 Same8/alternating8 must not regress against parent **and** matched v309 control. Same4 is reported descriptively from the start. These finite tests do not certify phrase development, rhythm, human musicality or Mac latency.

## Recovery and verification scope

Atomic parameter-delta and optimizer snapshots every50updates. Independently replay the final50updates per seed from step150; compare loss sequence, final weights and optimizer buffers. This is100verification operations, separate from400main updates; the first300main updates are not independently reexecuted. Recompute all source scores/cohorts/auxiliary NLL and structural native checks; independently regenerate four fixed trajectories per seed (192note pairs). Weight preflight is independently repeated in the verifier.

Final Git archives hold two final GRU+pitch parameter deltas with SHA manifests, checked by extraction. Reconstruct the pinned original v282 parent via the reviewed safe loader, verify hashes, merge the full-named deltas and load strictly. Original parent, feature caches, optimizers and intermediate snapshots remain outside the final-weight archives; this is not a complete workspace backup. Neither research weights nor an installer are promoted solely on numerical scores.

## Fixed final outcome: rejected

| Model | Vocal correct1 / 2 / 16 (of1240each) | Rieding correct1 / 2 / 16 (of527each) | Primary80 Same8 / alternating8 | Short30 Same8 / alternating8 |
|---|---|---|---|---|
| Parent | 287 / 270 / 409 | 28 / 70 / 182 | 2 / 3 | 0 / 1 |
| v309 control17 | 265 / 318 / 421 | 35 / 93 / 186 | 0 / 0 | 0 / 0 |
| v309 control29 | 272 / 329 / 415 | 34 / 86 / 190 | 0 / 2 | 0 / 0 |
| v310 weighted17 | 261 / 326 / 422 | 35 / 98 / 179 | 0 / 0 | 0 / 0 |
| v310 weighted29 | 278 / 332 / 411 | 28 / 91 / 184 | 1 / 2 | 0 / 0 |

Long vocal repeat-exit correct4/62 and1/62 (v3096/62 and0/62; parent8/62), with wrong same-note choices50/62 and58/62. Genuine repeat continuation52/63 and59/63 (controls49/57; parent46). Primary Same4=8/21 (controls5/15) and short Same4=3/5 (controls3/4). Same4/8 absence is not musicality certification. The treatment does not solve exits and the second seed reintroduces Same8. Both fail promotion; Studio unchanged.

All100last-quarter replay updates match exactly, final weights/optimizer buffers match, source metrics/cohorts/auxiliary NLL recompute, all5280native pairs pass structural checks, and192selected native pairs regenerate exactly. Weight preflight recheck also passes. The two final weight deltas have round-trip-verified Git archives; optimizer/parent/cache scope remains as above. These checks validate execution, not musical quality.

## TRAIN fit audit: failure is present in the training material too

A separate fixed protocol evaluates all436TRAIN repeated-prefix targets, not development, with no optimizer updates. It uses strictly past-only native128 pitch logits. OldTRAIN has173exits/113continues; newTRAIN55exits/95continues. Models: parent, both v309 controls, both v310 final candidates. It does not measure fresh generalization or select a model.

| Model | OldTRAIN exit correct/173 | NewTRAIN exit correct/55 | OldTRAIN continue correct/113 | NewTRAIN continue correct/95 |
|---|---|---|---|---|
| Parent | 16 | 4 | 84 | 78 |
| v309 control17 | 17 | 3 | 86 | 79 |
| v309 control29 | 13 | 4 | 98 | 83 |
| v310 weighted17 | 19 | 3 | 99 | 86 |
| v310 weighted29 | 12 | 1 | 104 | 90 |

Target NLL decreases on TRAIN exits, but exact exit prediction remains poor while continuation improves strongly. Thus the observed failure is not adequately explained by overfitting from good TRAIN exit accuracy to poor development accuracy. Uniformly emphasizing the whole repeated-prefix subset is insufficient here. The next distinct trial v311 explicitly supervises probability mass for repeat versus exit, retaining specific next-pitch CE and genuine-repeat examples; it is a new hypothesis, not a claim that these statistics prove its success.
