# v177: exact finite-state recurrence audit

2026-11-14. Saved v176models and raw96step histories are immutable. No optimizer or installed model changes. Goal: distinguish source ambiguity/underfit from repeated finite generation states, without inventing gold successors for generated histories.

## Source inputs

For EACHarm, all851same-work TRAINpositions have unique actual model-input tensors (trimmed to packed lengths). There are no identical-input/different-pitch-label groups in this finite dataset. Its deterministic pitch mapping therefore has a dataset upper bound of100%, which is NOT an achievable/generalization promise or evidence that this GRU/budget suffices. It only rules out exact source-input label collisions as the reason this dataset fits around55%. Near-identical inputs, capacity, optimization, source diversity and population ambiguity are not ruled out.

## Free-running states

All40v176raw trajectories are reconstructed using only their original visible source seed and their own recorded/generated successors.244sampled saved-weight decisions replay exactly. Within the original96step horizon, four trajectories show exact model-input recurrence. They also share exact finite semantic state after translation of absolute time: last64attack pitches/roles, rational relative onsets, meter/phase and known-duration values including the currently masked duration. Including that masked value matters: equal input tensors alone can hide different next transitions when current duration becomes past.

These four trajectories are control/past-duration×seeds17/29 from ONEindependent starting source position(candidate256), not four independent compositions. Each first repeats from decision55to79, a24step period. Original full histories differ in length312versus336, but their last64relevant state is equal. No other case is declared free of later/near recurrence simply because exact equality was not found within96steps.

## Independent extension

A protocol selects ALLfour exact-state cases, then independently generates160steps under the same frozen weights and deterministic policy. Every original96decision matches its preserved raw classes. At decisions55,79,103,127,151both input and full finite semantic fingerprints are equal; initial-pair logits are bit-exact.640actual model calls/384original decision replays. Each loop alternates MIDI83/84(B5/C6 underC4=60), with1/6quarter notated duration;24attack steps advance4quarters, returning to the same4/4bar phase. It is a repeating two-note/bar-state cycle, NOT24same-pitch notes.

This establishes a stable recurrence in the tested fixed-policy cases, not a proof that all observed loops have one cause or that increasing the window alone will improve music. The architecture recomputes a stateless GRU on its cropped window; no hidden state older than that window is carried. Longer context, learned persistent memory and source fitting are distinct hypotheses and need matched training/independent evaluation. No phrase labels, absolute ending positions, pitch bans, resampling or output repair are introduced.

Four new unit tests cover absolute-time translation, masked-current-duration hidden-state differences, pitch/phase distinction and explicit64window truncation. One initial fixture used repeated references via list multiplication; deep-copy aliasing made its first edit affect the retained window. The fixture was corrected to independent events; no source/model artifact changed. Full unittest suite:633tests pass.

Reports: `reports/cycle-state-v177.json`, `cycle-state-v177-extension-protocol.json`, `cycle-state-v177-verification.json`. Full160step raw extensions/logs in `research-archives/cycle-state-v177/`. No new training, quality approval, source admission, Studio change, installer or background job.
