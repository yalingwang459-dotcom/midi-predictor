# Solo-source role intervention v327/v328

2026-11-26. Four matched research continuations completed; none qualifies. Studio and installers are unchanged.

## Scope and admission

The complete five-file Cavallini solo-clarinet caprice collection previously audited in v249/v250 is now admitted TRAIN-only for a different hypothesis: whether adding source melodies intended for a single instrument improves pitch development. These are existing acquired pieces, not five newly collected works. The historical quarantine reports remain intact. Their failed four-identical-note coverage requirement remains failed; this experiment does not claim to fill that gap. All five numbers remain one collection group, with no within-collection development split.

The representation contract is compiled performance MIDI attacks with original rational duration/gap inputs, including articulation and tied sustain. It is not a written-note/tie-symbol dataset. All 3,568 actual successors become six context views (21,408 rows); no extra terminal successor, pitch correction, overlap repair or fabricated long-repeat label is added. The five original typesetter Public Domain declarations, attribution, compiler logs and visual-compatibility MIDI identity evidence remain archived in v249/v250. Existing mixed-data licensing restrictions are not cleared by adding these sources.

Source suitability is limited: technical caprices are not listener-approved aesthetic gold, cross-style coverage or new held-out solo evidence. Earlier exact whole-span collision checks are limited, not exhaustive motif/pretraining identity clearance. Fixed old development and rollout suites are repeatedly used research diagnostics, not a fresh final test.

## Matched training

Each seed (17,29) starts from its corresponding v324 full model. Two arms run 200 updates each, for **800 actual candidate updates**, with fresh AdamW optimizers at 1e-4. Both optimize pitch CE + 0.25 interval auxiliary CE. Encoder, pitch and interval heads train; temporal heads and their conditioning embeddings remain frozen. Rhythm is observed input here, not a newly trained target. Frozen temporal parameters do not guarantee unchanged rhythm outputs because the shared encoder changes.

Each 72-example batch has the same 48 mixed-source examples (24 per old/new domain, four per context length). Control adds 24 mixed examples; the intervention substitutes 24 solo examples, four per context length. Parent weights, dropout stream, objective, batch size and budget match within each seed. Solo duration/wait labels are not rounded into the old categorical target vocabulary: only their exact continuous observed values are used. Temporal placeholder labels are never consumed by this objective.

Protocol and draw files were frozen before training. Every one of the 800 updates was replayed exactly, with equal losses, final weights, optimizer state and RNG. Verification replays are not 800 more candidate updates. Full final model/optimizer/RNG archives are committed for all four arms; intermediate 50-step snapshots remain external. No complete-workspace backup claim.

## Results

Development pitch top-1 correct counts:

| Seed / arm | Vocal L1/L2/L16, n=1240 each | Rieding L1/L2/L16, n=527 each | Vocal repeat exits, n=62 |
|---|---|---|---|
| 17 parent | 144/242/307 | 74/74/76 | 4 |
| 17 control | 165/283/330 | 61/72/78 | 4 |
| 17 solo | 157/274/316 | 75/71/77 | 4 |
| 29 parent | 149/291/309 | 79/63/68 | 4 |
| 29 control | 143/300/316 | 73/61/76 | 3 |
| 29 solo | 149/295/308 | 77/66/71 | 6 |

Each native sampled evaluation uses all 110 fixed input/seed cases, with 24 new notes; greedy uses 55 distinct inputs, also 24 notes. All pitch/duration/wait outputs are raw samples or argmax, with no repetition caps or fixes. Counts below are trajectories containing Same8 (eight consecutive identical pitches) or AB8 (eight alternating pitches), summed over primary and short cases:

| Seed / arm | Sampled Same8 / AB8 (110) | Greedy Same8 / AB8 (55) |
|---|---|---|
| 17 parent | 0 / 0 | 51 / 2 |
| 17 control | 1 / 0 | 31 / 4 |
| 17 solo | 1 / 0 | 27 / 23 |
| 29 parent | 1 / 0 | 11 / 11 |
| 29 control | 0 / 0 | 12 / 25 |
| 29 solo | 0 / 0 | 26 / 26 |

On the 3,568 solo TRAIN successors at L16, pitch correct increases 518→571 (seed17) and 499→676 (seed29); controls yield 483 and 503. This verifies some learning of admitted material, not held-out musicality.

Parent numbers are reused v325 measurements, not new generations. The diagnostic gate requires both seeds to retain source pitch correctness/NLL/cohort results, not worsen sampled Same8/AB8, strictly reduce total greedy Same8 and not worsen greedy AB8 against the same-seed parent. Every arm fails. Lower Same8 in one seed partly trades for two-pitch cycles; this is not musical improvement. The trial does not show that all solo repertoire is ineffective, nor isolate a universal cause. It shows this small collection, objective and budget do not give reliable gains. No human musicality or minimum-Mac latency acceptance is claimed.

## Verification and next priority

See `solo-role-v327-v328-verification.json` for source/feature, TRAIN-only draw, frozen-parameter, archive and native regeneration checks. All 15,840 new native pairs are structurally checked; selected 576 are independently regenerated, others are not. Source development metrics are recomputed. The first verifier attempt compared metrics using one CPU thread against original four-thread floating reductions and failed exact equality; its log is preserved. The verifier then matches the producer's four-thread setting; no model, labels, generated results or thresholds were changed.

Next priority is broader independently grouped solo material and a stronger representation/generalization test. Repeating this narrow source substitution or merely increasing epochs has no demonstrated benefit. The new source group is now consumed as TRAIN and must never later be presented as a fresh holdout.
