# v154 — paired within-Voice source expansion training

Research date: 2026-11-13 (Asia/Shanghai). The user authorizes autonomous research, training, checks and technical-failure retries within the agreed next-note task. This is not authorization to promote an unverified model, update installed Studio or claim an unattended scheduler is running.

## Scope and frozen protocol

The v153 candidate gate is narrowed explicitly to **next attack within a source-defined notated Voice**, rather than claiming A/B is a verified lead melody. All 7077 unique source-Voice target candidates are admitted only to this new research trial, with actual source rests/skips and observed 64-event suffixes. Unsupported chords/ties/graces stay excluded by the nullable contract; partial histories are censored observations, never phrase/END targets. The original candidate archives and existing TRAIN pools remain immutable. All eight BWV1002 movements and editions constitute one canonical TRAIN work/family, not eight independent validation works and not 7077 independent pieces. Existing old validation and the reused v112 heldout work families are never admitted. This does not establish cross-style coverage or a verified lead-melody model.

Two seeds (17/29), two arms, each 256 updates, batch 128. Common exposure is 32 old + 32 horn + 16 complete-line + 16 legitimate-repeat + 16 Purcell positions; the remaining 16 positions are complete-line/control versus BWV1002/expansion. Thus BWV1002 receives 12.5% exposure. Both arms have the same authentic half-short suffix requests and initialized preserved v136 wide relative-code model; only `memory_` parameters learn. AdamW .001, decay .01, clip1; pitch CE plus .3 each role/duration/wait CE. This is a fixed pilot, not selection of the best seed or milestone. The single-work addition and original horn dominance remain limitations.

Both arms share a TRAIN-only timing-vocabulary union, adding durations 1/16 and 3/8 and waits 5/8,9/8,5/2,9/2,21/4,12,17,83. Both core and residual timing heads copy old semantic rows and zero-initialize new rows. Old class logits are preserved but the added zero logits can change normalized probabilities and argmax. Therefore this paired control must not be equated with unexpanded v140/v144 outcomes. Real long silent source-Voice intervals remain real; do not clip labels to make a melody.

Every initial,128,256 model and full optimizer/RNG checkpoint is preserved. Final evaluation includes all30reused real-prefix96/32cases per seed, all15frozen single-note cold starts96, old validation and new TRAIN-source fit. Structural repetition, cycling, directional runs, touching physical MIDI endpoints and rhythm variety must be read together. No source retrieval, inference reweighting, resampling, forced turn/rest/range rule or output repair is introduced. Ordinary-MacBook full-request latency remains unverified; unchanged bounded architecture is not a latency certificate.

## Verification and results

See `reports/source-context-expansion-v154-{protocol,training,paired,verification}.json` and archived logs for actual numerical results. The separate verifier reconstructs admitted rows, replays the final128optimizer updates of every arm/seed, checks saved model/optimizer tensors exactly and replays selected real-prefix/cold96trajectories. All four final128-update optimizer replays match model and optimizer tensors bit-exactly (512 replayed updates total, not new trials);16 selected native/cold96 trajectories also match. Timing-head semantic-copy tests join the existing suite:566tests pass. Verification replays are not additional experimental training examples.

No research checkpoint is approved for production or musicality. A lower same24 count alone is insufficient if cycling, drift, boundary contact, or rhythm remain bad. Negative scientific results should be preserved and diagnosed; technical errors should be corrected and rerun without repeatedly asking the user to say “下一步”. No persistent background training exists after the session stops.

### Completed paired outcomes (both seeds, 256 updates)

|Raw 96-attack diagnostic|Control|Source expansion|
|---|---:|---:|
|Real-prefix same24 cases /60|14|7|
|Real-prefix repeated cycles /60|25|14|
|Real-prefix directional24 /60|38|43|
|Real-prefix touching MIDI 0/127 /60|35|35|
|Single-note cold same24 /30|15|12|
|Single-note cold cycles /30|15|12|
|Single-note cold directional24 /30|12|15|
|Single-note cold touching MIDI 0/127 /30|8|8|
|Real-prefix cases with multiple durations /60|43|37|
|Cold cases with multiple durations /30|7|12|
|Any predicted positive wait, real /60 or cold /30|0 / 0|0 / 0|

All180arm/seed/cohort trajectories complete96attacks; endpoint contacts above are actual physical MIDI endpoint notes, not excursions outside MIDI or an early-stop improvement. Expansion seed17 has 0/15cold same24 but 15/15directional24; seed29 has 12/15cold same24. Do not select seed17 and hide seed29. New-source TRAIN pitch accuracy improves only29.25%→29.87%averaged over both seeds, while old-validation pitch accuracy is nearly unchanged (25.40%→25.37%) and mean summed head NLL worsens. Source fit is not music quality.

Read-only source-support audit finds that added BWV1002 candidate inputs have at most4equal-pitch tail notes (6979tail1,88tail2,8tail3,2tail4); both tail4 targets change pitch. This does not make generated24repeat histories into supervised source contexts, and does not authorize pairing those histories with those two exits. It is consistent with prior v114 support diagnosis, not a new exclusive-cause proof. Prior TRAIN legitimate repeats remain deliberately retained.

Decision: **reject production promotion**. The work fixes source extraction and tests an honest whole-work addition, but this fixed exposure pilot trades fewer loops for more directional drift and still fails rhythm. Do not merely repeat the same command hoping for a selected favorable seed. Preserve both arms and run diagnosis before another hypothesis. Existing failed source-balance, contour-replay, phrase auxiliary, future-head and transposition experiments remain negative/mixed references, not untested easy cures.
