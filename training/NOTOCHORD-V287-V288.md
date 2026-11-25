# v287 source baseline and v288 pitch-head adaptation: rejected

2026-11-25. Actual finite training, not a successful quality update; no Studio/backend/installer promotion.

## Frozen baseline

Select all411 v286 repeat-related rows, plus64 background rows per partition by fixed SHA256 ranking before outputs:539rows total. Train350, prospective adaptation validation189. All selected groups retain v286 whole-group exclusion. Sources are reused accompanied vocal lines; Lakh overlap unknown, not blind final evaluation or solo instrumental gold.

Metric is pitch conditional on GOLD next-event velocity/time and fixed piano, using observed complete events before target_event_index. It is not raw next-note prediction. Batched recurrent prefixes include native start tokens;12single-native-prefix comparisons check hidden states and conditional probabilities. No next target pitch/onset/offset is fed into the recurrent context. Frozen contexts/conditional features are cached externally with hash for reproducibility.

Validation baseline: genuine continuations46/63 (73.02%); exact exits8/62 (12.90%), wrong same exits41/62; background17/64 (26.56%). Correct exact exit differs from merely choosing any different pitch.

## Finite training protocol

Two independently initialized sampling schedules17/29 from the same pretrained parent;64 AdamW updates each (128actual new updates), lr1e-4, grad clip1. Batch48 =12 genuine continuations +12 exits +24 background, sampled with replacement from train only. Only pitch projection parameters change; frozen teacher-forced features, embeddings/backbone/shared projection/rhythm parameters unchanged. Model stays eval mode (no dropout). Fixed final64, no early stopping or best-seed selection. Background pool is only64train examples: this is deliberately a small feasibility experiment, not broad corpus learning.

Protocol written before updates, all row draws/losses preserved. Two heads and optimizer/RNG files remain in external model cache with SHA256, NOT Git-backed and not commercially cleared. Original parent is unchanged. Replay verifier repeats all128optimizer updates bit-exactly and recomputes source metrics;192native pairs receive structural/flag checks, not a second full native generation replay.

## Results and rejection

Validation exact exits:8/62 baseline ->7/62 BOTH trained seeds. Wrong-same exits41 ->38/40, but choosing another wrong pitch is not success. Genuine continuations46/63 ->43/44. Background17/64 ->15/17. All validation target NLLs worsen. Train background accuracy improves to34/64 and37/64, indicating fit without demonstrated transfer on this split.

Four fixed native trajectories per head (same3 and first real prefix, each original sampling schedule) generate24notes each,192pairs total. Same decoding/support as v282, no repetition cap or repair. Seed17head:Same8on2/4, alternating8on1/4. Seed29head:Same8on2/4, alternating8on1/4. Parent same four trajectories:Same8on1/4 and alternating8zero. Thus native checks do not support improvement; full76-fixture retest was not run because source and small native checks already fail. Native rhythm can still change through changed sampled pitches/context despite frozen rhythm parameters.

Reject both heads. This limited failure does not prove all adaptation or larger contextual training will fail, and it does not identify a single cause. Do not add inference caps to report success. Next experiment needs broader source coverage than the tiny background subset and work-level validation of genuine exits/continuations; change one training factor at a time and keep the frozen baseline, rather than blindly extending this run.
