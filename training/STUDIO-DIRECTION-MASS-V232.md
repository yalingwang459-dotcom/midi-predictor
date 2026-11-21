# True-source direction probability-mass supervision

2026-11-21.1024actual new optimizer updates; failed combined efficacy. No installed change.

## Fixed comparison

Retain the ordinary relative MIDI model, same v203parents, TRAIN-expanded timing vocabulary, source IDs/history RNG,60query batches, AdamW0.001, clip1and512updates per seed17/29as v206ordinary controls. Old6049TRAINpositions optimized only; no source replay or extra capacity. Sitt source scores remain reused transfer diagnostics. Loeillet already evaluated, no new queries here; Arban unopened.

Ordinary exact next-event pitch/role/duration/wait/onset loss is unchanged. Add0.2times negative log TOTAL predicted pitch probability in the true source target's signed-interval group (negative, zero, positive). Compute stable group logits using logsumexp over classes0..126, class127andclasses128..254. The zero-group target is retained for legitimate repeated source notes. This calibrates one-step groups; it does NOT teach motives, phrase structure, musical correctness or mandatory turning. No source future goes into observed input.

Related prior work: v209failed margin loss compares true pitch with the strongest different-direction rival. This loss instead sums probability of all pitches in the correct group. It is a bounded related-family comparison, not a guaranteed new remedy or proof previous probability grouping was absent. Fixed0.2coefficient, no tuning/seed/checkpoint choice.

Inference remains raw exact pitch argmax plus existing event decoder. No choose-group-first decoding, pitch substitution, repeat cap, range/turn rule or repair. No labels attached to divergent generated histories.

## Fixed final results

|Seed|TRAIN pitch accuracy|Dev length4 pitch accuracy|Dev length4 pitch CE|Frozen direction12 cases /12|
|---|---:|---:|---:|---:|
|17|34.617%|10.08%|3.09291|1|
|29|34.287%|16.81%|2.98423|0|

Direction12counts remain ordinary control1/0. No same4/same8/AB8/equal-interval8flags in the24candidate frozen sketches, but controls already had zero in those categories. All complete24raw notes. Mean short-context pitch CE gain versus matched control is only+0.000563for17and-0.002442for29. Seed17passes structural/retention checks but has no minimum benefit;29fails strict CE retention. BOTH-seed minimum0.02CEbenefit or resolved same/ABcase and unchanged parent checks remain unsatisfied. Do not lower gates or promote a single favorable seed.

All aggregate pitch/duration/onset accuracy and source pitch/repeat/change retention checks versus ordinary controls pass within existing tolerances; this is not a claim that every individual history score improves or that exact-note accuracy is musical quality. No fresh blind, broad-style, listening-quality or minimum-Mac latency certification. Current oldTRAINpool is still only five works; a small objective change cannot be assumed to compensate for missing repertoire/structure.

## Tests, verification and recovery

Tests compare group loss to independently summed softmax probabilities, test pitch reflection symmetry, legitimate repeat equivalence to exact CE, unknown-label masking and empty-mask gradients. Verification restores archived full final model/optimizer/RNGstates and parents, hashes protocols/weights, checks512optimizer counters, common source-generator equality, initial raw behavior and every saved old/Sitt source score, development head/length and24raw rollouts. Acceptance recomputed with unchanged gates. No new verifier optimization.

Both complete final states and common parents/protocol are in committed recovery archive. Result remains failed; no Studio package. Source-group supervision did not demonstrate coherent melodic development under this fixed budget. Do not equate a decreasing added training loss with learned compositional practice.
