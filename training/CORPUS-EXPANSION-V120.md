# v120: verified complete melody source expansion

This is source admission research, not a trained model or musicality result. Studio and existing weights are unchanged.

| Complete source-defined lead | Candidate next-note positions | Domain |
| --- | ---: | --- |
| Quantz, Allegro (Gieddes I17) flute | 525 | Flute with basso continuo |
| Grieg, Op. 5 No. 3 soprano | 119 | Accompanied Romantic vocal melody |
| Foster, Slumber My Darling melody | 107 | Accompanied song melody |

Total: 751 positions from three works. Grieg and Foster are new composers relative to the selected TRAIN lineage; Quantz belongs to an existing anthology family. These are correlated sequence windows, not 751 independent melodies. Together with the separate v119 Bach archive, prospective admission totals 4533 positions across four works. Accompanied song leads are explicitly distinguished from unaccompanied classical instrument melodies.

## Repeat interpretation and source identity

`training/barline_repeat_execution.py` accepts only a narrow two-section form: one internal repeat bar, one final repeat bar, no uncovered music or complex returns. It inserts two explicit twice-played sections without rewriting note/rest/tie/grace content. Execution is S1,S1,S2,S2. Independent original-event section witnesses verify exact rational onset, duration, pitch and grace ordering for both original voices. This resolves the earlier Quantz Allegro barline-only quarantine, not general Da Capo/Fine returns or Devienne Op70.

Raw sources, official conversions and executed variants are separate, pinned to Mutopia revision `2144afd6f52d56c5b6995b8b589ef1268b3139f0`. Source headers and edition licenses are retained: Quantz CC BY-SA 3.0, admitted Grieg/Foster editions public domain. Accompaniments remain in archived full scores; only the explicitly named complete melody is a training candidate. No highest-note extraction or selected good fragment is used.

## Whole-work quarantines

Devienne Op71 Sonata5 Allegro: LilyPond 2.25.12 crashes on the original unchanged score. A separate 2.24.3 compiler and target conversion compile it successfully, with original logs and first-pass evidence preserved. Both voice repeat witnesses pass, but afterGrace places ornament attacks inside a previous main note's held duration, outside the current causal codec. Example: main attack at 61.5, duration 1; ornament at 62.25 precedes that main note's end at 62.5. The whole work contributes zero rows. No ornament deletion, retiming or truncation is permitted.

Foster Hard Times Come Again No More: the complete isolated lead agrees in pitch and note timing but not full-score bar phase, where shared Timing state matters (rest at onset 47 has phase 3 in the full score and 2 in isolation). The whole work contributes zero rows. The strict signature gate was retained. These are representation problems, not assertions that the source music is defective.

## Verification and future experiment constraints

`verify-corpus-expansion-v120.py` independently repeats six official conversions, checks 15 baseline/observer MIDI identity pairs, recompiles all three admitted complete primary voices and reconstructs all 751 archived rows exactly. All checks pass; the training test suite passes 469 tests. Compiler inputs, logs, event exports and MIDI evidence are archived under each batch's `compiler-evidence.tar.gz`; the first failed compiler pass is preserved separately.

Frozen v106 timing vocabulary lacks three candidate waits and zero durations. Any later admission must derive new classes only from TRAIN and apply the same expanded vocabulary to matched control/expansion arms. No END targets are introduced. All existing heldout works and the entire Boismortier Op40 collection remain evaluation-reserved. Group related editions and collection siblings consistently.

Machine-readable admission and verification are in `training/reports/corpus-expansion-v120-{admission,verification}.json`. No neural model was loaded and no optimizer update occurred. More source rows and passing provenance checks do not establish a solution to same-note or two-note loops. A subsequent frozen matched experiment must retain both seeds, all checkpoints and raw generation diagnostics, without output repair or preferred-seed selection.
