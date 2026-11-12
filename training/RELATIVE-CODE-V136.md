# v136: ordered relative-pitch coordinate geometry

Four matched512update trials completed(2048new optimizer updates). **Wide-distance coordinates reduce directional drift relative to the octave-folded encoding, but3/60long same-pitch failures remain and genuine TRAINexits are lost. No model is promoted; Studio remains unchanged.**

## Prior evidence and information audit

v104already supplied actual observed MIDIpitch/127alongside adjacent intervals and causal clock; it was not absent from the model. Check every pitched token in all23774source rows:1360533pitched-token exposures roundtrip exactly from float32register, with31382silent-token exposures handled separately. These are overlapping token exposures, not1.36millionunique notes, pieces or new examples. Register loss is not established as a cause. Both additional encodings derive only information already recoverable from the observed input.

v122found true-source rhythmic scaffolding did not remove older-model pitch failures; it is not a deployable future-rhythm solution. v67duration-weighted relative-chroma profiles harmed source-pair retrieval matching. This trial is ordered per-event geometry in direct next-note prediction, not that earlier pooled/retrieval design and not proof chroma is universally new or useful. v118transposition augmentation also failed; none is repeated here.

## Exact comparison

Preserve the full v131initial prefix model and add one bias-free2→96linear input projection, exactly192new weights initialized zero. Both variants have210880total/180960trainable parameters, frozen original29920parameters, same initial tensors and identical initial functions. All23774source-row logits plus3raw96prefixes per variant/seed match the original initial model. The original adjacent, register, clock, role and duration inputs remain.

At every observed note/grace, recover actual pitch and subtract the last **observed** attack. Encode the resulting integer distance as two sin/cos coordinates:

- `wide`: period256, no alias between distances in the legal−127..127range.
- `octave`: period12, folds octave-equivalent distances in these auxiliary coordinates.

Rest/skip/multirest/padding coordinate vectors are zero; first attacks with adjacent sentinel255remain pitched because actual role/register distinguish them. No unknown key is inferred or imposed. Coordinates use the complete observed prefix only, not its target or future events; recompute for each edited prefix, rather than promising a streaming cache. Additional coordinates are transposition-invariant; the complete model still retains absolute register.

Both fixed coordinate maps have2channels and equal unit norms at attacks, identical learned tensor layouts, source schedules/loss/optimizer/budget. Their geometry/aliasing and auxiliary information capacity **do differ**. Equal parameter count is not proof of identical effective representation classes or isolation of a universal octave-equivalence principle. The old full-distance inputs remain in both models, so the total raw observed information was never deleted.

Use both original v106parents via v131common initialization, seeds17/29, fresh AdamW lr.001 decay.01 clip1on memory_ parameters including the192newweights; original pitch CE+.3other heads. Exactly v133's32old+32horn+32complete+16old141repeat-tail+16Purcell, full shuffled passes/carried tails and65536exposures per trial. No v135contour replay, target change, new source, ranking loss, music rule, forced turn, repeat limit, source lookup, output reranker or resampling. The historical v133reference is descriptive only; the primary comparison is **four new equal-parameter wide/octave runs**.

## All nonzero milestones

| Seed/code/update | Exact Purcell exits /4 | Genuine repeats /2 | Same24 /30 | Cycles /30 | Directional24 /30 | Bounds /30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
|17/wide/256|2|2|3|7|23|15|
|17/wide/512|3|2|0|2|14|3|
|17/octave/256|2|2|3|8|22|15|
|17/octave/512|4|2|1|6|23|14|
|29/wide/256|0|2|3|5|24|19|
|29/wide/512|3|2|3|5|2|2|
|29/octave/256|0|2|1|6|23|18|
|29/octave/512|3|2|3|5|23|13|

At fixed512, wide→octave totals over60raw96cases: same243→4, cycles7→11, directional2416→46, physical-bound cases5→27; all60complete96and no unknown timing stops. Wide→octave pairing resolves2same24failures, retains1and introduces3; direction resolves2, retains14and introduces32; bounds resolve2, retain3and introduce24. Source-fit and trajectory behavior still diverge: octave fits more Purcell source pitches but is much worse on sustained directional motion. None is a musicality score or independent fresh-work evaluation.

Both wide finals retain the two genuine repeated targets, but each misses one genuine exit(17record23672,29record23709), so5/6joint source accuracy each. Octave17gets6/6and29gets5/6. These remain six TRAINwitnesses from one work; not12independent successful musical examples.

## Source fit

Final pitch accuracy:

| Seed/code | Other old TRAIN | Horn TRAIN | Complete TRAIN | Purcell TRAIN | Old validation | Reused reserved source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
|17/wide|52.61%|42.10%|35.10%|92.26%|24.21%|28.59%|
|17/octave|52.39%|41.44%|34.61%|95.24%|23.85%|28.13%|
|29/wide|51.16%|40.93%|33.95%|89.88%|26.06%|30.31%|
|29/octave|50.16%|40.02%|33.29%|91.67%|24.03%|29.16%|

A separately marked posthoc v133reference with the identical source schedule has same243/60,cycles9,directional2443,bounds29. Wide has3/7/16/5respectively; source/code pathway plus192trainable weights differ, so this reference is **not** the main parameter-matched contrast or proof that coordinates alone cause all improvement. Same24count stays3but resolves prior roster25and introduces7, retaining12/26(allseed29). Do not describe the unchanged count as exactly the same three failures or quietly retain only seed17's0/30.

## Verification, hardware and preservation

494tests pass, including7new checks for all128MIDIroundtrips, coordinate transposition invariance, octave aliases versus full-distance distinction, rest/padding/first-attack handling, exact old-function preservation even with nonzero memory heads, active-output padding isolation, new-projection gradients and invalid contexts. An initial padding fixture used out-of-range embedding IDs; it was corrected to valid padding IDs with changed numeric values, preserving the embedding input contract rather than relaxing it.

Verification checks all12model/full optimizer/RNGarchives, metadata encodings, original-tensor copying/zero added projection, frozen parameter states, source admission hashes and every schedule against v133. It recomputes source subsets, all final source metrics, reused validation metrics and raw summary counters; cold original96/32decoder replays and exact256→512optimizer/RNGhalf-replays cover every arm. Those halves total1024replayed updates, not all2048new updates. All checks pass:36cold96and12native32replays plus all four exact half-replays(1024updates). Each final model/optimizer/RNGstate matches exactly.

Parameter storage843520bytes(0.80MiB), below the predeclared2MiBcap; safetensors remain about0.83MiB. Timing is warm Linux single-thread64event tensor forward including relative-code computation, excluding original feature construction, IPC, startup, audio and the user's Mac. Measured medians1.76–1.90msandp952.12–2.62mson this Linux CPU; full weight files872584bytes. No minimum-Mac/full-request500msor whole-process RAM certification.

All12mode-specific snapshots plus both common initial states and full optimizer/RNGarchives are retained. Encoding is explicit metadata because tensors alone do not specify the fixed coordinate map. No source/production routing/Studio/installer/background schedule change. BoismortierOp40and all prior quarantines/reservations remain untouched.

## Next gate

Do not sweep octave periods, select a favorable seed/early point or call reduced drift a same-note solution. Full observed pitch was present already; another coordinate must not be justified as repairing missing data. Preserve the complete-distance result as a research reference only, then inspect work-level source coverage and learnability across retained/broken contexts before another coordinate/replay sweep. Review v99's source-fit-versus-loop divergence and v121/v128's mixed source-expansion outcomes; more updates or data are hypotheses, not automatic fixes. Current notation cohorts remain narrow and repeated regression is not new musicality evidence. No forced exit, runtime correction, wrong-context source successor or candidate switching is substituted for learning. No later training is implied after this report.
