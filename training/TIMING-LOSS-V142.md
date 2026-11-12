# v141 audit / v142 matched timing-loss experiment

Protocol written before final model evaluation on 2026-11-12. Research only; Studio, production routing and installer unchanged.

User feedback on both v140 F5 auditions was “走向，节奏” (contour, rhythm). It is not a seed preference, note-level label or musicality approval. The previous 30 synthetic cold trajectories use only one/two-semitone internal transitions, the same duration 1/2 and wait 0 for all 96 notes.

The v141 read-only audit preserves source and actual 65536-exposure schedules. Of 22101 unique TRAIN positions, 11813 have a next interval larger than two semitones, 3303 change duration from the last attack, 480 have positive intervening silence, and 5802 have duration1/2 with wait0. Repeated training exposures differ substantially: 21482/21504 of 65536 have that timing pair, with only 1019/996 positive waits. Windows overlap; these are not independent works. The source contains variation, but this does not prove a loss coefficient is the cause of collapse. No empirical rate becomes a hard generated-note quota.

v142 tests duration and wait CE coefficients .3→1, keeping pitch1 and role.3. Cached controls are BOTH v140 trials, using the identical common v136 initial tensors, source IDs, per-occurrence authentic suffix inputs, targets, architecture and fresh AdamW settings. Two new512-update trials; milestones0/256/512 and seeds17/29 all preserved. No continuation from a chosen favorable endpoint. Total unnormalized loss weight increases1.9→3.3; shared gradients/clipping can change. This tests the objective package, not isolated causal attribution. No loss head uses future information as input. Source futures remain labels only on genuine source suffixes.

This is not a new general idea: v109 already increased duration weight in both older joint-distribution arms, without solving repetition; v113 future-pitch supervision also failed. This trial isolates timing coefficients on the newer short-context package. Source and context schedules and both initial functions must match, and independent exact optimizer replay is required.

Predeclared readout: all existing real-prefix and synthetic cold96 structural counts, full coverage/unknown stops, source fit and genuine repeat/exit retention. Also report, without selecting seeds or checkpoints, per-case duration/wait histograms, duration changes, positive waits, equal/one-two-semitone/larger pitch transitions. More variety is descriptive, not automatically better music. Check long-context regressions even if cold timing improves. No musicality or minimum-Mac500ms certification from these metrics. No runtime correction, forced turn/leap, sample retry, candidate reranking or source retrieval. No additional weights are promoted.

## Fixed endpoint result: reject this tested package

Both512-update trials completed (1024 new optimizer updates). All 0/256/512 model/optimizer/RNG states are retained. Both-seed totals below count trajectories, not independent compositions; structural flags overlap.

| 96-attack assay | v140 control | v142 timing weight |
|---|---:|---:|
| Cold cases | 30 | 30 |
| Cold same24 / short cycles | 0 / 0 | 15 / 15 |
| Cold directional / boundary | 0 / 0 | 15 / 8 |
| Cold varied-duration cases | 0 | 1 |
| Cold positive-wait cases | 0 | 0 |
| Real-prefix same24 / cycles | 5 / 11 | 8 / 12 |
| Real-prefix directional / boundary | 15 / 2 | 43 / 26 |
| Real-prefix varied-duration cases | 36 | 37 |
| Real-prefix positive-wait cases | 0 | 0 |

All cases complete96 without unknown stops. Seed17 cold trajectories move directionally (15/15) with8boundary flags; seed29 has15/15same24 cases. Reporting only seed17 no-repeat would conceal both the register failure and seed29 collapse. Cold trajectories still contain no pitch transitions larger than two semitones. Purcell long-tail exact exits regress from2/4 to0/4 in each seed; both legitimate repeats remain correct. No musicality approval or auditions are requested for this failed package.

The one varied-duration cold case is not a pass. This rejects the tested coefficient package, not every possible learned timing objective. Runtime note repair or forcing silence is not justified. More identical training or trying coefficients until a favorable seed appears is not the next step. Before another optimization, investigate phrase/rhythm representation and corpus coverage jointly, with explicit genuine-source phrase evidence and disjoint work evaluation. Previous v109/v113 negative results remain relevant.

Verification results are recorded separately in `reports/timing-loss-v142-verification.json`. No background scheduler.

Completed verification: 506 tests pass; independent source/input schedule reconstruction and all frozen tensors match. 18 real-prefix cold96, 6 native32 and24 synthetic cold96 saved-weight replays match. Both256→512 model/optimizer/RNG halves replay exactly (512 replayed updates). v141 histogram verification checks153173label occurrences against model input batches; paired summaries reproduce byte-for-byte in a separate process. Checkpoint preservation does not constitute musicality approval.
