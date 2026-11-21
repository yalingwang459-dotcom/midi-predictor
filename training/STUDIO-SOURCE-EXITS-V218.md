# Source-supported pattern-exit replay

2026-11-20. Actual1024new updates; failed acceptance. No Studio installation.

Conditional replication of earlier replay experiments using current relative MIDI representation. The v217 generated histories have no unique source gold after divergence. This experiment instead samples real source histories and their real next notes. Select805positions from old TRAIN6049where last4pitches repeat, alternate ABAB, or move strictly in one direction, and the true next pitch breaks that pattern. Selection uses future source labels, as supervised sampling normally does; future notes never enter the causal input. No fabricated next note, generated-history relabeling or runtime turn/repeat rule.

Two seeds17/29, same v203relative parents and expanded v206 timing vocabulary, same512update budget, batch60, work-balanced source draws, AdamW0.001, clipping1, five-head source loss, raw argmax. Reuse fixed v206old-only512controls. Consume all original RNG draws. For first3slots in each12query work cohort, replace position from same line's exit pool only if requested suffix>=4. Separate218000+seed sampler; source target index>=3ensures four visible source notes. Short requested contexts are untouched. Inherited coverage report keys `requested_dense`/`actual_dense` mean intervention coverage here; no dense-length change is applied. `actual_original` uses the selected position, not the untouched control position. Verification replays the exact selected-source sampler and compares counters/generator states.

No Sitt optimization; its3998positions are transfer diagnostics. Arban4833positions remain unopened to model queries. Existing data licenses and historical split limits apply. Reused Grieg and frozen sketches are not blind quality evaluation.

|Seed|TRAIN pitch control → replay|Dev length4 pitch control → replay|Dev length4 CE replay|Direction12 cases control → replay|
|---|---|---|---|---|
|17|34.30% →31.76%|11.76% →10.08%|3.09084|1 →0|
|29|34.62% →32.37%|16.81% →10.08%|3.01962|0 →0|

All24candidate sketches complete24raw notes, with zero same4/same8/AB8/equal-interval8/direction12 flags. Both seeds fail pitch, duration and onset validation retention and source pitch/change retention; mean short-context pitch CE worsens. Thus no technical pass and no music-quality approval. It is incorrect to claim same-note or musicality problems solved from this frozen sketch result. Relative to controls only one direction-failure case was actually removed; most control sketches already had no such flags.

The recovery archive includes both final model+optimizer+RNG checkpoints and both parents plus preregistered protocol. Independent verification restores hashes,512optimizer counters, same initial behavior, all source/transfer scores and24frozen rollouts, sampler replay and fixed gates. Tests check actual source exits and preserve continuing repeats/scales. No inference-time postprocessing.

Next implication: targeted sampling can trade source/validation fidelity for better regression flags. Do not increase its strength blindly or promote by selecting just one favorable metric. Broader separated melodic examples and validation of the complete conditional melody/rhythm relationship remain needed.
