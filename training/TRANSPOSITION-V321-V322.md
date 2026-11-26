# v321/v322: transposition augmentation of rehearsal examples

2026-11-26. **Not qualified; Studio unchanged.** Test whether replacing some repeated-key rehearsal exposures with whole-context transpositions reduces the overfitting seen in v320.

## Fixed intervention

Use exactly v320rehearsal source row/length schedules, common24supervised examples,48oldTRAIN one-note soft anchors, original-parent initialization, two seeds17/29,1000updates each, pitch-head-only learning, AdamWLR1e-4, KL1 and clipping1. The reader/embeddings/rhythm heads remain frozen. Controls are the two frozen v320rehearsal runs:2000control updates are reused, not newly trained.

Only the extra24TRAIN repeated-prefix examples change: transpose every observed NoteOn/NoteOff pitch and next target pitch together by a draw from[-5,-3,-1,0,1,3,5]. Rhythm, velocity, intervals, source classes and work splits are preserved. All values stay in0..127; no clamping.436eligible source positions yield3052derived views, not3052new pieces. Old development and whole Rieding are not augmented or admitted to training.

Common and anchor tensors remain bit-identical to control on every update. Identity-transposition vectors are reencoded and agree with all436original cue vectors within2e-5; they are not claimed bit-identical. Extra24total query count is fixed, so original-key exposure is reduced to roughly one seventh. Any effect is the total augmentation intervention, not proof that the network learned abstract key invariance rather than simply forgetting less of a heavily rehearsed key.

Source-feature generation/codec checks use zero optimizer updates. v322makes2000new candidate updates. Native inference is unchanged: continuous history, initial clock0, known velocity copied from last attack, all128pitches, parent on/off timing. No transposition at inference, duplicate ceiling, reroll, forced pitch change or timing repair.

## Fixed final results

Each vocal length has1240targets; Rieding527. Exact source-note counts are not musicality judgments.

| Model | Vocal1 / 2 / 16 | Rieding1 / 2 / 16 | Primary80 Same4 / Same8 / alternating8 | Short30 Same4 / Same8 / alternating8 |
|---|---|---|---|---|
| Matched parent | 291 / 269 / 403 | 28 / 70 / 187 | 8 / 3 / 2 | 3 / 0 / 0 |
| v320control17 | 276 / 298 / 332 | 33 / 104 / 145 | 40 / 15 / 1 | 9 / 3 / 1 |
| v320control29 | 271 / 292 / 336 | 31 / 75 / 139 | 34 / 9 / 1 | 7 / 2 / 0 |
| Augmented17 | 278 / 329 / 389 | 35 / 85 / 132 | 38 / 7 / 0 | 6 / 1 / 0 |
| Augmented29 | 281 / 319 / 377 | 38 / 76 / 116 | 41 / 5 / 0 | 10 / 1 / 0 |

Vocal length16exit correct falls from controls14/62both to5/62and3/62, below parent8/62; wrong-same exits are52/62and55/62(parent41). Genuine continuation improves from controls32/63and34/63to54/63both(parent46); background286/288improves to330/320but remains below parent349. The augmentation changes the tradeoff but does not solve exits, shorter repeated patterns or source retention. Both candidates still terminate one native case on an unmodified zero-duration output. All110cases remain in denominators; partial flags do not count as successful generation.

Both seeds fail fixed acceptance against the matched parent, despite some improved counts against badly overfit controls. No intermediate checkpoint selection or coefficient search. No source corpus expansion, fresh final holdout, human musicality acceptance, Mac latency certification or commercial-rights clearance. The underlying material remains vocal lines/duet parts, not a newly collected solo repertoire.

## Verification and recovery

All3052augmented labels and past/target interval relationships are checked independently, including unchanged time/velocity.48distributed native feature queries reproduce cached vectors within2e-5. All2000optimizer updates replay exactly, including unchanged common/anchors, final weights and optimizer buffers. Source metrics recompute exactly.5232accepted pairs are checked;2raw rejected timing pairs are preserved.192selected pairs regenerate exactly; remaining native pairs are not independently regenerated.

Both final heads and optimizer/RNG/next-trace-index states are archived with SHA manifests and round-trip extraction checks. Original parent, source/cue feature caches, new augmentation feature cache and intermediate snapshots remain external. This is not a full workspace backup. v321is data preparation only; v322is the2000update trial. The next v323artifact is a different representation preparation and has no trained model.
