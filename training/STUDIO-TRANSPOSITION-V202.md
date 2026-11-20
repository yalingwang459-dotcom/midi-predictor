# v202 transposition trial, recovered and verified 2026-11-20

Both seeds fail the existing acceptance screen. No Studio model, installer or accompaniment model is updated.

The read-only v201 audit showed substantial per-work differences (roughly26%pitch accuracy on Bach versus87–92%on the short Foster work) and poorer four-note prediction on transposed Grieg inputs. These transformed queries are correlated diagnostics, not independent music or a proof of the sole failure cause.

The pretraining protocol compares whole-history TRAIN transposition against the fixed v201 controls: identical parents, source queries, history lengths,60querybatches,1,024updates, learning rate0.001 and unchanged supervised five-head loss. Only valid whole-history shifts from -12,-7,-5,0,5,7,12 are added. Source and successor pitches shift together; interval targets, timing and all nonpitch labels stay unchanged. Target range validity is used only in supervised TRAIN augmentation; no held-out target is used for training or runtime transformation. There is no clipping, output correction or repeat prohibition. A separate augmentation generator preserves the exact source sampling sequence. Both seeds must pass against their unchanged parent AND trained v201 control, without selecting checkpoints or seeds after results.

| Metric | Control17 | Augmented17 | Control29 | Augmented29 |
| --- | ---: | ---: | ---: | ---: |
| TRAIN full-history pitch accuracy |36.49%|26.04%|36.01%|27.64%|
| Development3/4-note pitch accuracy |13.45%|15.13%|19.33%|15.97%|
| Development3/4-note pitch CE |3.3551|2.9177|3.1113|2.7792|
| Eight-note alternating sketch cases |0|2|2|1|

Lower development loss is a partial technical improvement, not musical acceptance. Both models still loop and lose source accuracy against controls. Seed29 also loses development pitch/duration retention and introduces a same-direction diagnostic flag. The historically reused119position Grieg line is excluded from optimization, but is not blind evaluation or evidence of cross-style generalization. All24-note sketch requests complete, and no four-identical runs occur on this roster; this does not establish that the user's original same-note failure is cured.

The completed runs and archive survived the execution-environment outage. Restoring the archive verifies all optimizer step counters at1,024, protocol/checkpoint/parent hashes, nonzero logged gradients and exact replay of BOTH source sampling and augmentation generators/counts. There are2,048real updates; this is activity, not effectiveness. Relevant augmentation/runtime-batch tests pass4cases. `recoverable-v202.tar.gz` retains both complete final model/optimizer/generator states, parents and protocol. Reports include per-work and transposition diagnostics, unchanged acceptance gates and independent verification. No corpus or user music is in the archive.

This outcome supports testing a representation that encodes relative pitch relationships directly, with a matched absolute-input control, rather than claiming that augmentation alone solves repetition or musicality.
