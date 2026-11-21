# Explicit gap clock ablation, 2026-11-21

Research only. Not installed, promoted, musically accepted, or a hardware latency benchmark.

Question: with the current note's full rectangle duration already observed, does eliminating the redundant attack-to-attack timing objective help continuation? A new monophonic contract defines next onset = current onset + observed CURRENT duration + predicted nonnegative gap. The next-duration head still predicts the NEXT rectangle. It does not clamp, shift, or reject a sampled onset; the fifth head is unused. This contract excludes overlap by construction and is not appropriate as a universal polyphonic or legato rule.

## Matched design

v245 starts both seeds (17,29) from the same v203 parents as v240, with identical TRAIN vocab, 25% solo source mixture, work/target/context RNG streams, batch60, fresh AdamW0.001, clipping1, and1024 updates each. Only the onset-head CE term is removed. The original four-head masked loss remains. The fifth head remains solely for compatible checkpoints; verification confirms its weights are unchanged, while pitch weights changed. No new labels, teacher continuations, reserved data, reranking, pitch masks, repeated-output caps or chosen best seeds.

v246 freezes all four models (v240 expanded controls and v245 gap-only candidates),12 reused prefixes, three decoding modes and eight fixed draw seeds as in v241.816 trajectories,24 attempted notes each. All five uniforms are consumed for identical streams; the fifth selection has no timing effect. Actual onset diversity is measured from derived starts, not fifth-head classes. Legacy v241 delta traces remain the original-contract comparison. Within v246, expanded versus gap_only isolates training from the structural decoder change.

The inherited v245 source/development/sketch diagnostics still use the old fifth-head delta contract. They are explicitly legacy diagnostics, not actual gap-clock timing metrics or an acceptance gate for deployment. `studio-gap-source-v246.json` separately scores the actual current-duration-plus-gap onset against source targets. No new blind evaluation.

## Results

| Both seeds combined | Expanded + gap | Retrained + gap |
|---|---:|---:|
| Greedy complete24 |24/24|24/24|
| Greedy direction12 |10/24|19/24|
| Pitch sampled complete24 |192/192|191/192|
| Pitch sampled direction12 |0/192|2/192|
| Pitch sampled AB8 |0/192|1/192|
| Pitch sampled large-leap cases (>12semitones) |41/192|39/192|
| All sampled direction12 |1/192|0/192|
| All sampled large-leap cases |48/192|50/192|

All gap-clock overlap counts are zero **by definition**, including unchanged control weights. Same4/same8/constant_interval8 are zero on these finite prefixes; this does not establish musicality. One pitch-sampled candidate (seed29,descending4,draw41) stops after6notes on a raw pitch outside MIDI range; the failure remains in the denominator and trace. Training worsens the main greedy contour proxy and introduces a sampled AB loop, so this experiment is rejected. Do not replace Studio or publish a new installer.

Actual source timing: gap onset accuracy is99.7–99.9% on old TRAIN,98.47% on solo TRAIN, and87.4–89.1% on the119-position reused Grieg development query lengths3/4. The gap-trained and control models are similar. High timing accuracy on a dataset dominated by contiguous notes does not show expressive rhythm or solve pitch contour. This ablation does not justify more identical epochs.

## Reproducibility and limitations

The v245 verifier independently replays source work/position/context draws, optimizer counts, parent/checkpoint hashes, all source/development and legacy sketch scores, and unchanged dormant head. Each run covers all913 solo source targets. Recoverable tar includes both parents, final optimizer/RNG states and protocol. v246 verifier checks every stored uniform, trace hash, accepted event geometry, flags, and independently rebuilds full histories plus Python inverse-CDF selection for36 trajectories. Six decoder/loss unit tests plus existing selector/runtime tests cover the contract and regressions.

Protocol errata preserved rather than silently rewritten: the v246 template's inherited `limits` prose mentions two consistency candidates, while its authoritative `models` field lists all four gap-comparison models; its inherited20% overlap threshold is inapplicable to structurally zero overlaps. Neither is used to claim a pass. Actual timing/source results are in the separate report. The v245 legacy acceptance prose retains the earlier consistency trial's wording; its report explicitly marks the legacy metrics and forces `pilot_screen_passed=false`. No original acceptance threshold has been relaxed.

Next investigation should isolate why high-probability pitch paths persist in a single direction despite source fit, with phrase-level retained-melody targets and an explicit matched control; do not count another timing representation or random loop disappearance as that fix. Preserve source fidelity, genuine-repeat retention, timing, completion, two-seed reproducibility and later listening requirements. No background training is scheduled by these scripts.
