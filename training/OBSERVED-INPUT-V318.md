# v318: TRAIN input ambiguity and current readout fit

2026-11-26. Diagnostic only, zero optimizer updates and no new native sampling. No development examples enter either audit.

Exact completed observed prefixes are grouped across all9315TRAIN target positions at lengths1/2/3/4/8/16. First onset0, time/velocitycanonicalfloat32 match model inputs; instrument/pitch are exact integers. The known next-NoteOn velocity cue is deterministic from this observed history, not an additional future field. A separate tuple-based grouping independently agrees with byte-key grouping at all six lengths. Gold labels are used only to count ambiguity; no lookup predictor or copied continuation is deployed.

| Requested length | Exact-label deterministic memorization ceiling/9315 | Exit queries with multiple gold labels for identical observed input/228 |
|---|---|---|
| 1 | 3496 | 226 |
| 2 | 6474 | 198 |
| 16 | 9271 | 8 |

This bound uses uniform source positions, not the exact balanced-domain sampling distribution. Multiple next pitches for a short prefix are legitimate musical alternatives, not evidence of bad labels. A unique raw prefix does not guarantee that frozen latent features/readout capacity or the optimizer can fit it, nor that memorization would generalize. Exact next-source-note accuracy is not musicality. Nevertheless, ambiguity alone cannot account for the poor length16exit fit:220of228exit queries do not have conflicting exact-input labels in this TRAIN set.

A separate cached-feature audit checks matched known-velocity parent and both v317heads, allTRAIN positions at lengths1/2/16. No development metrics or optimizer updates are used. Full-history repeat classes at lengths1/2are descriptive and need not be observable.

| Model | OldTRAIN exit/173 | NewTRAIN exit/55 | OldTRAIN continue/113 | NewTRAIN continue/95 |
|---|---|---|---|---|
| Matched parent | 16 | 4 | 85 | 77 |
| v317head17 | 24 | 3 | 82 | 66 |
| v317head29 | 20 | 4 | 86 | 71 |

The new heads improve some background and oldTRAIN exits but still fit the relevant newTRAIN exits poorly and lose some genuine continuation. It is not established that the whole learning problem is impossible, that the dataset is wrong, or that more steps necessarily solve it. The next justified study is TRAIN-only readout/trainability and optimization-budget diagnosis before broadening another trial; preserve musical-repeat positives and do not select model/settings on repeatedly inspected development outcomes. No current model is qualified for Studio.
