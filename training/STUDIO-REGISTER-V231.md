# Observed register in the current relative MIDI model

2026-11-21.2048actual new optimizer updates; failed combined acceptance. No Studio update.

## Representation check and matched change

Current RelativeMidiModel replaces pitch embedding indices by observed incoming pitch intervals, using255for the first unknown incoming interval. All other inputs are role, timing, meter/phase and visible current note metadata. It contains no absolute pitch; whole-history uniform transpositions preserve its input, ignoring physical decoder bounds. This is a representation limitation, not proof that it causes mechanical direction or that register alone suffices for musicality. Earlier v104register-family trials used different notation/absolute inputs; this is a conditional comparison under the current relative MIDI contract, not a general new technique.

RegisterMidiModel optionally writes observed `(pitch-63.5)/63.5` into existing unused input35. Relative pitch embedding stays unchanged, no extra input width, parameters or capacity. Both zero and active arms initialize all input35weights to0, so parent logits and initial raw rollouts are preserved. Actual current and completed past pitches are already user-observed information; future labels never enter this channel. No key inference, range clamp, forced turn, reranking or output pitch repair.

Two seeds17/29×two arms×512updates =2048. Same v203relative parents, shared TRAIN timing vocabulary, identical uniform original work/source/length draws, five-head source CE, AdamW0.001and clipping1. Old6049position pool optimized only. Sitt transfer-only, Loeillet remains already-used evaluation and is not queried again here; Arban unopened. Fixed final512, unchanged both-seed gates versus matched zero final and initial parent, plus zero direction12/equal-interval8frozen sketches. No favorable seed/checkpoint selection.

## Results

|Seed/arm|TRAIN next-pitch accuracy|Dev length4 pitch accuracy|Dev length4 pitch CE|Frozen direction12 cases /12|
|---|---:|---:|---:|---:|
|17zero|34.303%|11.76%|3.09403|1|
|17register|34.320%|11.76%|3.09108|2|
|29zero|34.617%|16.81%|2.98251|0|
|29register|34.551%|18.49%|2.97897|0|

All matched aggregate pitch/duration/onset and source pitch/repeat/change retention gates pass. Mean short-context pitch CE improves only0.00435/0.00288, below fixed0.02minimum technical-benefit threshold; no prior same/ABfailure resolved. Seed17adds a directional failure1→2; seed29keeps0. Both fail combined acceptance versus parent/matched controls. All24active sketches complete24notes with zero same4/same8/AB8/equal-interval8flags, as controls already did; this is not evidence that the user's repetition or musicality problem is solved.

The input channel learns nonzero weight norms1.23449/1.00503; it is not accidentally disconnected. Nonetheless improving input availability is not demonstrated music improvement. Source-fit remains poor, old5work training coverage is small, Grieg/sketches reused, no new listening or minimum-Mac latency certification. Do not promote seed29selectively or turn register into an inference-time rule.

## Verification and recovery

Tests verify initial logits, only new register-channel response to octave transposition, full/cache/batch equivalence and nonzero training gradient. Restore all four model/optimizer/RNG final states from committed recovery archive, hash parents/protocol/checkpoints, verify512step counters, replay uniform sampling, and reproduce all old/Sitt source scores, every development head/length and48frozen trajectories. The zero-arm final source/development/sketch dictionaries EXACTLYreproduce v206ordinary controls. This also supports isolation of the changed feature. No extra verification training.

Corrected two older explanatory documents whose dev length4control values had been confused with aggregate3/4values. Saved raw reports and training/gate results were unchanged; new table uses length4values directly. No thresholds relaxed and no historical experimental reruns reclassified.

Archive includes parents, complete final optimizer/model states and pretraining protocol. Keep the failed variant as evidence; adding observed register alone under this budget did not solve coherent melodic development. No repeated Loeillet tuning or fresh-blind claim.
