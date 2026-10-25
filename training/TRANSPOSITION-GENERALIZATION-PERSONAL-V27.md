# Diagnose generalization, then learn real key transpositions — 2026-10-25

Personal noncommercial mixed-source research; same v16rights/source limitations.
No new music, raw source/weight redistribution, installer or app change.

## Diagnosis before choosing this experiment

Evaluate completed v25models and corresponding v20reference on actual TRAINand
VALIDATIONpartitions, not only the known F5regression. Equal-repertoire means:

| Model | Train pitch accuracy | Validation pitch accuracy |
| --- | --- | --- |
| Old v20 | 38.502% | 35.224% |
| New GRU | 33.591% | 27.669% |
| New attention | 37.235% | 28.995% |

Attention fits the training repertoire nearly as well as reference but generalizes
less well. This does not prove one cause: parameter size, new encoder initialization,
absolute head, positional encoding, training exposure and objective all differ from
v20. Do not conclude that more epochs alone will solve it or that attention is wrong.

Freeze64VALIDATIONcontexts/repertoire with source-group round robin/source-position
hashes before prediction. Keep a common MIDI-valid eligibility mask for shifts-5,-2,
0,+2,+5; shift observed melody and actual next pitch equally, leave rhythm/meter
unchanged. On the192paired contexts, mean nonzero-shift prediction equivariance:
old75.260%, newGRU42.752%, newattention44.792%. Equivariance means new prediction
matches the original prediction shifted equally, NOTpercentage of correct source notes.

The small subset is not representative of full validation: unshifted subset accuracy
old27.257%, newattention30.903%, despite old winning on full validation. Do not compare
subset values to full-test34%or call this a new independent benchmark. Some different
predictions can be musically valid; exact equivariance is a diagnostic, not a complete
musicality requirement. Source style tags are coarse classical/pop/traditional.
Full diagnostic: `reports/fresh-model-learning-audit-v27.json`.

## Matched data-learning intervention

Continue each seed42/43/44's v25selected ATTENTIONmodel. Same encoder, new architecture
size302,050, no additional inference inputs/heads or score policy. Both arms receive
8epochs×104updates=832updates,96main rows balanced32/style,AdamW0.0001linearly to
0.00002,decay0.01,clip1,pitch CE+0.25otherheads, identical data/dropout seeds.

Control sees original data. Augmentation arm independently attempts50%rows with
uniform NONZEROwhole-context shift from-5..-1,+1..+5. All observed pitches and the
actual next pitch shift together. Relative interval labels remain unchanged; absolute
target shifts because the last observed pitch shifts. Context rhythm, rest, velocity,
phase, interval fields and padding are preserved. Reject out-of-MIDI-range transforms,
do not clip or replace pitches. No synthetic loop-ending labels or case-specific F5
sample is added. Control draws/discards identical augmentation choices for matched
random streams. Counts record transformations actually applied to the augmentation arm.

Per run79,872main draws26,624/style. These are repeated/transposed existing music,
not new independent compositions. No teacher, repeat penalties/count threshold, hard
cap, sampling or output adjustment at inference. Final note always raw model argmax.

Select minimum ORIGINALvalidation macro-style pitch NLL, including unchanged epoch0.
Do not choose by shifted validation probe or test/F5outcome. Save last states separately.
Retain prior-model comparison rather than silently declaring a new checkpoint better
than v20. Test6,553and fixed8×24fully self-fed prompts remain repeatedly inspected;
F5analysis includes actual generated timings so rests are not counted as touching runs.
No listening, commercial readiness or minimum-Mac latency certification.

Code tests verify whole-melody/target consistency, padding/rhythm preservation,
no clipping, deterministic augmentation and invalid/empty input handling. These checks
are not musical-quality evidence. Data/weights remain ignored personal research runs.

Equivariance alone is especially insufficient: always copying the last observed pitch
would be perfectly key-equivariant but could still loop. Model choice therefore uses
original validation NLL, and acceptance still checks original next-note matching plus
complete raw event/timing trajectories. No key-consistency metric overrides a poor
F5/free-run outcome or proves a learned understanding of harmony.

## Completed results and decision

All six continuations completed. Selected epochs control7/8/8, augmentation8/8/8.
No test/key-probe/F5outcome selects checkpoints. All models still use plain highest
score decoding, no correction, sampler or same-pitch limit.

| Selected arm | Original test pitch accuracy | Classical | Pop | Traditional | Paired key equivariance |
| --- | --- | --- | --- | --- | --- |
| No-augmentation continuation | 29.797% | 23.479% | 26.834% | 39.078% | 43.359% |
| Whole-melody transposition | 29.605% | 23.383% | 27.738% | 37.694% | 48.828% |

Starting v25attention mean was29.575%. Do not attribute all continued-training gains
to augmentation; its matched control is0.192percentage points higher on original
pitch matching. Only3seeds and the already inspected test do not establish a reliable
negative/positive effect. Nonselected last control accuracy29.807%; augmentation
selected/last coincide. Neither model is close enough to v20reference34.208%to
justify replacement based on these measurements.

On the fixed original F5prompt, maximum TIME-ADJACENTsame-pitch runs are control
13/4/3and augmentation13/5/2. These are maxima of ANYsame pitch, not necessarily F5.
The tradeoff is mixed rather than a consistent learned recovery. Two-note motifs and
other repetition remain possible. An improved equivariance percentage does not solve
melodic prediction, the F5problem generally, or musical quality.

This isolates data transposition on one shared attention architecture; it does not
isolate the original v25architecture vs absolute-head representation change, capacity
or pretraining exposure. The next defensible architectural diagnosis should separate
those factors (for example, same encoder with absolute pitch vs relative interval
labels) rather than claiming another input/output rule fixes them. No such follow-up
model is claimed trained in this report.

228Python tests pass; code checks are not listening evidence. Models/data remain
ignored personal research artifacts, with full metrics in
`reports/transposition-personal-v27-evaluation.json`. No installer or user-Mac update.
