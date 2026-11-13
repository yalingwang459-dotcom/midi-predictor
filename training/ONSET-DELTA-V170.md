# v170: direct next-attack onset head

`attack_onset_delta.py` adds a fifth categorical head to the v169small typed clock harness. Its20candidate-only classes are actual positive next-attack onset deltas already recorded by v166, not inferred future tie ends.815ordinary labels are known;36grace-adjacent labels remain masked. No inferred grace performance onset, END or phrase labels are added.

Input tensors are unchanged: currently observed noteheads/local written durations, continuation roles and visible score clocks. Future current-note tie continuation duration is not inserted into input. The new decoder places an ordinary next attack at current onset plus the predicted delta. Current outgoing ties therefore no longer require inspecting their future continuation before decoding a proposed onset. Target total notated duration and intervening silence retain separate meanings. For a model-generated candidate these heads can disagree; this stage adds no clamping, resampling, forced rest, note changes or hidden consistency repair.

Actual source-label roundtrip:815ordinary next onsets match source exactly, including all15current outgoing-tie positions that v169could not place.36grace cases still have unknown onset. These use GOLD labels, not model predictions or an accuracy score. No claim of improved music follows from correct label decoding.

All851candidates execute the five-head random model's forward/backward interface preflight. Known onset rows receive nonzero logit gradients;36unknown onset rows receive exactly zero. Mutating onset labels/masks leaves logits identical. The weighted loss adds.3times known-onset cross entropy to the four existing losses, excluding unknown placeholder indices before CE. State hashes remain unchanged: two forward calls, one backward, no optimizer update. Candidate-only onset vocabulary is not a frozen TRAIN vocabulary. No old trained checkpoint is overwritten or implicitly compatible.

Four new tests cover unresolved-current-tie decoding independent of written duration, elapsed tie versus silence, fully masked unknown-grace onset gradients and label-independent forward results. Full unittest suite:616tests pass. Evidence: `reports/onset-delta-v170.json`, `research-archives/onset-delta-v170/`.

Remaining: explicit work/split admission, compatible free-rollout protocol with unsupported cases exposed, controlled optimizer experiment and old repetition/contour/rhythm regressions. No training admission, generated listening samples, latency certification, Studio update or installed model change occurred.
