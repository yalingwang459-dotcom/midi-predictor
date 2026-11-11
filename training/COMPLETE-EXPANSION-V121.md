# v121: matched complete-line source expansion

Four fixed 512-update runs completed (2048 optimizer updates). Both seeds and every final are retained. No model is promoted; installed Studio is unchanged.

## Frozen experiment

Both arms start from the same v106 expanded final512 weights per seed (17/29), with fresh AdamW lr .001, decay .01 and clip1. Each batch has 48 identical old TRAIN positions and 48 identical horn TRAIN positions; the remaining 32 positions come from existing TRAIN/control or 4533 v119/v120 complete-line candidates/expanded. Each stream traverses shuffled complete passes with carried tails. Each arm has 65536 source exposures. This tests the declared row-frequency mixture, not work-balanced sampling or all larger-corpus approaches.

Candidate sources are BWV1013 four movements (one work, 3782 rows), Quantz Allegro (525), Grieg Op5 No3 (119), Foster Slumber My Darling (107). The Bach work dominates this candidate cohort. Accompanied song leads are not certified solo instrumental material. Existing quarantined works remain excluded. Edition rights and source provenance remain in v119/v120 manifests; research checkpoints are not commercial admission.

Duration/wait vocabulary is a common TRAIN-only union, with 1 new duration classes and 2 new wait classes. Both arms receive semantic copying and zero-initialized new head rows. Existing head logits are copied but the shared larger normalization can alter relative probabilities. No evaluation-derived classes, future inputs, END head, forced motion, repetition cap, reranker, retries or retrieval. Raw argmax and original physical MIDI bounds only.

## Every final

| Seed/arm | Old source pitch top1 | Reserved source pitch top1 | Reserved96 same24 | Reserved96 cycles | Bounds | Full96 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17/control | 26.00% | 29.68% | 5/30 | 7/30 | 6/30 | 30/30 |
| 17/expanded | 26.48% | 30.72% | 4/30 | 5/30 | 15/30 | 30/30 |
| 29/control | 25.34% | 28.49% | 4/30 | 8/30 | 18/30 | 30/30 |
| 29/expanded | 26.18% | 30.41% | 3/30 | 7/30 | 21/30 | 30/30 |

The old two-work validation and v112 six-work/30-prefix set are repeatedly reused regression. They are not untouched generalization or human musicality approval. Entire Boismortier Op40 remains unused. Same24 means a run of at least24 identical pitches; cycles mean a period2–8 pattern covering at least24 attacks and may overlap same24. These counts do not prohibit legitimate motifs or score aesthetics. Native32 and96 results are preserved, including stops and bounds; no short-output advantage is substituted for successful continuation.

## Verification and limitations

Independent cold verification checks all120 reserved96 continuations,12 native32 continuations and12 old96 continuations, all2048 optimizer counters, archived optimizer/model equality, source archive hashes, common initial state, every batch schedule, TRAIN-only vocabulary, causal observed-register features and source metrics. All469 training tests pass. All four weights and full optimizer/RNG checkpoints are preserved. CPU research evaluation does not certify full-request latency on a minimum MacBook.

Source accuracy and changes in loop counts do not demonstrate better melody. No claim of solving repeated seconds or improving musicality is justified without broader raw trajectory review and listening. This is one fixed-budget cohort experiment, not evidence that more repertoire can never help.

After training, an explicitly posthoc descriptive interval count (`describe-complete-expansion-v121.py`) found absolute one/two-semitone transitions at 76.8%/79.8% for control seeds17/29, versus77.4%/85.4% expanded. This is not a predeclared outcome or an aesthetic score: seconds can be legitimate and pitch spelling/harmony are not inferred. It gives no basis for claiming the user's excessive-second complaint has been solved. No tuning or checkpoint selection used this description.

The first verifier pass attempted numeric subtraction of nested per-work metric dictionaries and raised TypeError. The verifier now compares those dictionaries exactly and numeric scalars within the original tolerance. The failure log is preserved; training, predictions, source metrics and pass criteria were unchanged.
