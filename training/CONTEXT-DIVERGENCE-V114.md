# Read-only source/self context audit v114

## Findings and limits

No new optimization or prediction change. Every v113 final core (control/future, seeds17/29) was inspected on all30permanently reserved prefixes. All120original96attack outputs replay exactly while observed; the observer never changes model inputs or logits. At each prefix, the initial source-fed/self-fed conditional descriptions match exactly.

Across the four models there are16same24failure records on these repeated prefixes, not16independent melodies. Thirteen long runs start at generated attack0, two atattack1, one atattack12. This does not make an initial repeated note inherently wrong; it locates the beginning of the eventual24note run. Many failures do not require a long period of free generation before the repeated run begins.

Source-fed predictions use genuine source history for32successive attack positions. Self-fed histories use generated notes/timing for96attacks. After divergence, ordinal positions are not matched musical time, and the original continuation is not a unique valid answer for the generated context. Pitch or full-event disagreement with the original is not automatically an aesthetic mistake. Full-event disagreement includes role, pitch, written duration and waiting silence.

| Seed/arm | same24 | Initial pitch differs from source | Source32 mean mode probability | Self first32 mean mode probability | Self last32 mean mode probability | Source32 unseen8interval tails | Self last32 unseen8interval tails |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17/control | 4/30 | 18/30 | 0.386 | 0.491 | 0.560 | 98.2% | 12.9% |
| 17/future | 4/30 | 18/30 | 0.385 | 0.485 | 0.571 | 98.2% | 10.7% |
| 29/control | 4/30 | 21/30 | 0.385 | 0.512 | 0.544 | 98.2% | 20.2% |
| 29/future | 4/30 | 20/30 | 0.386 | 0.512 | 0.543 | 98.2% | 25.3% |

The source-fed mean mode probability is around.385, versus.543–.571late self-fed. These are concentrated conditional predictions, not calibrated correctness or musicality. Source8interval tails are unseen in the narrow TRAIN tail table98.2%of the time; generated late tails only10.7–25.3%. All generated late4interval tails occur in TRAIN. Thus a simple “all loops are caused by unseen short pitch patterns” explanation is unsupported. Tail counts ignore rhythm, register, meter, harmony and dynamics; a familiar interval tail does not imply a familiar full model state or good composition. Novelty is not badness.

Importantly, whole-roster average repeat probability does not uniformly increase under self-feeding. Failures are concentrated in a few trajectories; a global repetition penalty would not follow from these observations. Same24onset+1/+16probes have repeat as the highest-probability pitch, sometimes with only about.23probability. No temperature, sampling, forced exit or reranking was applied.

## Genuine repeat transitions and a terminal-supervision gap

TRAIN-only unique source positions, not optimizer exposures:

| Last observed zero intervals | Rows | Genuine next repeat | Genuine next different pitch |
|---|---:|---:|---:|
| 2 | 243 | 135 | 108 |
| 4 | 51 | 20 | 31 |
| 8 | 3 | 3 | 0 |

All three8zero-interval contexts come from KoppraschOp6study40 at observed event294/295/296, targeting295/296/297. The complete verified study ends with12same-pitch attacks at MIDI41, then two quarters of written rests (1/2+1+1/2) and explicitfinalbar `|.`. This is legitimate source writing; it must not be silently removed or relabeled as bad music.

The existing `next_attack_rows` enumerates adjacent actual attack pairs. There is no next attack after297, hence no training row with previous297; terminal rests and finalbar remain in the source archive but are not a next-attack target. Current output heads are relative pitch, note/grace role, duration and wait; they have no learned END class. UNKNOWN timing stops are not learned musical termination. This is a concrete supervision/representation gap at verified whole-source endings, not proof that it alone causes all16failures or that an END head will fix loops and musicality.

The source notation hash matches both original v105audit and the v113training protocol. Terminal repeat length was independently recounted from original raw note events; finalbar and remaining silence are preserved. See `repeat-evidence-v114-audit.json` and `terminal-source-v114-verification.json`.

## Reproducibility

449unit tests pass, including absolute-pitch probability alignment across different anchors, silence/missing-interval handling and nonmutation of inputs/logits. Independent verifier reconstructs all17400TRAIN-tail counts from raw observed pitches (not neural feature extraction), checks all model/protocol hashes, aggregates summaries, and cold-replays12prefixes/1536conditional distributions exactly. The primary audit replays all120raw rollouts exactly. Full traces are in `reports/context-divergence-v114-audit.json`; protocols and verification reports are adjacent. No models were trained or replaced.

## Concrete next gate

Audit complete-source endings, distinguishing actual finalbars/whole movements from cropped staff excerpts, to build source-grounded END supervision with a matched no-END control. End-of-excerpt is not automatically a musical ending. A candidate must learn continuation versus ending from actual observed context; no fixed repeat count, chosen pitch, runtime override or fabricated ending on altered histories. Retain legitimate repeated-note passages, and test whether useful completion coverage is maintained rather than declaring success because generation stops immediately. Preserve source/domain grouping and both seeds; the reused v112set remains regression, not untouched approval. An END signal is one hypothesis to test, not a promise of solving all same-note cycles. Installed Studio remains unchanged; no installer.
