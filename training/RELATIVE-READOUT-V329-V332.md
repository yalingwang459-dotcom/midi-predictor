# Relative-interval readout v329–v332: rejected candidates and TRAIN diagnosis

Completed 2026-11-26. No Studio code, backend selection or installer changed. Four candidates fail diagnostic retention gates; no musicality or Mac latency acceptance is claimed.

## Matched intervention (v329)

Both absolute and relative arms start from the same-seed v324 weights (seeds17/29). They use identical first500 v324 TRAIN batches:72 examples balanced across old/new domains and six requested context lengths. Existing mixed vocal/instrument roles remain; no Cavallini or new works enter this head-isolation trial. Each arm runs500 updates with fresh AdamW1e-4. Total:2,000 actual candidate updates, separately replayed2,000 times for verification.

Both optimize pitchCE +0.25(durationCE+waitCE+intervalAuxCE), with all original parameters eligible for gradients. Absolute uses the128-bin pitch head. Relative reuses the255-bin interval head and gathers the128 bins leading from the last observed pitch to MIDI0..127, normalizing over those128 legal pitches. Interval0 (same pitch) is always available. There is no repeat ban, interval-size cap, sampling retry, pitch replacement or rhythm repair. This is support mapping for MIDI boundaries. Absolute pitch embeddings remain in the encoder, so the model is not transposition invariant. The relative head receives both main and auxiliary losses; the now-unused absolute output head receives no gradients/decay updates. This is not a claim of matched active parameter counts.

Initial untuned source and native metrics are recorded for both arms, separating a decoder change from subsequent training. The relative interval head already had auxiliary pretraining in v324; it is not a randomly initialized alternative. Temporal heads use gold pitch/duration teacher inputs during training as before; native runs sample or greedily choose pitch, then duration, then wait. Native changes are not a pitch-only causal isolation because timing feeds back into history.

## Source and native results

Development pitch top-1 counts after training:

| Seed / arm | Vocal L1/L2/L16, n1240 each | Rieding L1/L2/L16, n527 each | Vocal repeat exits, n62 |
|---|---|---|---|
|17 absolute parent|144/242/307|74/74/76|4|
|17 absolute tuned|155/274/319|64/68/77|4|
|17 relative initial|213/309/355|88/65/42|1|
|17 relative tuned|184/348/372|51/62/50|0|
|29 absolute parent|149/291/309|79/63/68|4|
|29 absolute tuned|148/290/310|79/64/75|4|
|29 relative initial|159/295/331|81/57/56|0|
|29 relative tuned|139/314/353|80/68/65|0|

Counts of trajectories containing Same8 (eight repeated pitches) / AB8 (eight alternating pitches), summed over primary/short suites:

| Seed / arm | Sampled Same8/AB8,110 cases | Greedy Same8/AB8,55 unique inputs |
|---|---|---|
|17 absolute parent|0/0|51/2|
|17 absolute tuned|1/0|10/34|
|17 relative initial|1/0|9/32|
|17 relative tuned|1/0|10/2|
|29 absolute parent|1/0|11/11|
|29 absolute tuned|0/0|7/36|
|29 relative initial|0/0|17/23|
|29 relative tuned|0/0|7/9|

Each trajectory generates24 notes. Identical-input greedy cases are deduplicated; sampled cases retain two seed streams. Both initial and final relative arms fail source retention against the absolute parent. Both tuned arms also fail comparison with matched absolute controls. Gates require source pitch correctness/NLL/cohort and per-suite sampled/greedy Same8/AB8 not regress; repeated development is diagnostic, not a fresh final test. Lower aggregate Same8 does not override shorter-input regressions or worse source exits.

## Wider pattern audit (v330)

This is explicitly exploratory, after training and initial native evaluation, not a preregistered acceptance gate. All1,320 before/after sampled/greedy trajectories are included. It checks strict same-direction runs of8 intervals (9notes), repeated nonzero intervals of7steps (8notes), and primitive exact-pitch period3/4 motifs repeated3times. Flags can include legitimate scales/motifs; they are not automatic aesthetic verdicts.

Tuned greedy relative arms have strict-direction runs in31/55 and11/55 trajectories, versus1/55 in both tuned absolute controls. Primitive four-pitch patterns repeated three times occur in20/55 and33/55 relative trajectories, versus2/55 and6/55 controls. Thus reduced same-pitch/two-pitch loops do not mean overall repetitive or mechanical structure is solved. Independent brute-force window predicates verify direction/equal-interval flags. No output was edited.

## TRAIN vs development diagnosis (v331)

An exploratory frozen-model L16 audit counts exact pitch accuracy, actual repeated-pitch decisions and repeat probability separately, avoiding the inference that every wrong pitch must be a repeat.

| Tuned arm | TRAIN old repeat exits correct/173 | TRAIN predicts same/173 | DEV exits correct/62 | DEV predicts same/62 |
|---|---|---|---|---|
|absolute17|14|130|4|40|
|relative17|0|173|0|62|
|absolute29|12|134|4|41|
|relative29|0|170|0|59|

All these gold targets change pitch. Relative mean repeat probabilities remain about0.31 on TRAIN and0.30 on DEV: repeated pitch can win argmax without majority mass. Three relative29 DEV errors choose a different but still wrong pitch. This shows a TRAIN-fit failure in this full-corpus relative objective/budget as well as poor DEV results; it does not prove unavoidable representational incapacity or identify a universal cause.

## Capacity diagnostic (v332)

A separate fixed-budget TRAIN memorization test starts from relative17's final model. It reuses the existing audited96-example TRAIN probe:16 each per old/new domain and background/repeat-continue/repeat-exit kind, all L16. It trains pitchCE+0.25intervalAuxCE with AdamW1e-3 for1,000 updates. This is a diagnostic, not another candidate, new repertoire, held-out result or deployable checkpoint. Absolute/temporal heads remain unchanged because unused. The probe is not evidence of musicality or generalization.

It reaches96/96 by step100 and remains96/96 at step1000 (final pitch NLL0.000328); all six16-example cohorts fit16/16. All1,000 diagnostic updates are exactly replayed with equal final weights, optimizer and RNG; a separate full diagnostic archive is verified. These1,000 diagnostic updates and1,000 verification replays are separate from the2,000 candidate updates and2,000 candidate replays. Details are in `relative-capacity-v332-probe.json`. The distinction matters: a model may memorize a small balanced TRAIN set while failing to learn those exits under the full-corpus objective. The next experiment should first establish reliable full-TRAIN exit/continuation fit without sacrificing valid repeated notes, then evaluate held-out behavior; simply renaming loop patterns or extending the current epochs is unsupported.

## Verification and recovery

All2,000 v329 candidate updates are replayed exactly, matching losses, final weights, optimizer state and RNG. All66,492 source interval labels, TRAIN-only draws and legal128×128 input/output support mappings are checked. All initial absolute native outputs (7,920 pairs) match v325 exactly. All31,680 before/after native pairs are structurally checked;1,152 selected pairs are independently regenerated, the others are not. All source metrics and comparison gates are recomputed.

Four complete final model/optimizer/RNG archives and eight deterministic native gzip files are committed under `training/research-archives/relative-readout-v329/`. The v332 diagnostic has a separate clearly labelled archive. Intermediate snapshots and v324 parents remain external; v324 full parents are recoverable from their previously committed archives. Dataset/vocabulary remain v323 committed artifacts. This is not a whole-workspace backup. Reused development, limited mixed source roles and prior licensing limitations remain; no commercial clearance or minimum-Mac/end-to-end500ms guarantee is added.
