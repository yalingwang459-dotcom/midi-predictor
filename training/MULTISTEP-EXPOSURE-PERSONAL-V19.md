# Three-step pitch-history exposure — 2026-10-24

Personal noncommercial research only, using unchanged v16mixed-source training and
frozen validation/test data. Same DCML NC-SA, POP song rights and music21individual
encoding restrictions apply. No source music/weight redistribution or app deployment.

## Question

v18negative-repeat correction lowered false repeats on teacher-forced contexts but
also harmed genuine repeat recall and left the24note pop:428loop unchanged. Do not
retain that extra penalty. Return to the v17selected retention checkpoints for all
seeds and compare a different objective, without changing architecture or test roster.

Earlier v13tested one self-fed pitch on older data; this is a three-step history
experiment with expanded v16data and classical retention, not the first-ever test
of generated-history exposure. It cannot isolate every change relative to v13;
only the paired control within this experiment isolates the new auxiliary loss.

## Predeclared protocol

Seeds42/43/44; two arms, auxiliary generated-history pitch CEweight0vs0.5.
Both start from each matching v17selected retention checkpoint,450,607parameters.
Main96(style-balanced32each),312updates=3epochs×104,lr0.0001,AdamWdecay0.01,clip1.
Both retain classical pitch KL4,T2,48rehearsal samples24/domain, with the frozen
starting v17student as train-only teacher. Parent cache contains only classical
TRAINcontexts; no validation/test examples or future notes/onsets are cached.

At each update additionally draw24training contexts (8/repertoire), requiring>=4
observed notes. Hide the last3pitches in turn: predict from a nonempty earlier prefix,
append that predicted pitch, and use it when predicting the next. At every generation
step, zero every slot at or after the prediction position before calling the model.
Recompute pitch intervals from the actual generated predecessor. Generate in eval
mode with no gradients, restore the previous mode, and make an ordinary training
forward on the augmented context. Both arms execute all extra forwards for matching
sampling/dropout streams; only the exposure arm adds the auxiliary next-pitch CE.

Original next absolute pitch is retained as the recovery label; convert it to an
interval relative to the generated last pitch. The main next-event CEis unchanged,
and no explicit repeat-unlikelihood, scale, chord or phrase-ending rule is added.
Future target values never affect generated contexts. Neither original input nor
target tensors are mutated. Source observed duration, gap, velocity, meter and phase
remain unchanged, so this is PITCHONLYhistory exposure, not fully self-fed event
training. Different generated histories can have musically valid alternative next
notes: recovering the original target is a surrogate, not a unique correctness rule.

Each arm gets9,984main presentations/style,14,976classical rehearsal presentations,
7,488augmented histories and22,464generated pitch replacements (with replacement).
Report changed-note and changed-last counts per seed; a generated pitch can match
its source, so not all replacements change the context. Online student values may
diverge between arms, despite identical sampling seeds and forward/dropout order.
No extra music, inference parameters or inference-time generation steps are added.
The app requirement remains one suggested next note per request, not a three-note
output. Training computation is larger; inference architecture stays the same.

## Evaluation and retention

Keep original classical piano ANDquartet validation NLLanchors (+1e-6tolerance),
macro-style validation pitchNLL selection, and epoch0fallback. Save selected and last
states separately; report all seeds, never test-best choices. Frozen test6,553has
already been repeatedly inspected; it is descriptive rather than fresh confirmation.

Evaluate next pitch, conditional repeat/change mistakes and calibration, plus the
unchanged8source prompts×24fully self-fed events. In that evaluation duration/gap
are generated, unlike the training corruption. This train/evaluation mismatch is an
explicit limitation. No listening, classical-composition or minimum-Mac latency
certification. Passing code or validation tests alone does not justify deployment.

Reproduce: `scripts/train-multistep-exposure.py` with parent v12,expanded v16data,
v17retention.pt per seed; merge with `scripts/merge-multistep-exposure.py`.
Ignored weights: `training/runs/multistep-exposure-personal-v19/seed-{42,43,44}`.

## Completed results and decision

All six runs completed. Selected epochs control3/3/3, exposure0/0/3. Seed42exposure
fails retention, and seed43does not improve overall validation NLLenough to select
an update. Seed44selects epoch3. Gates remain unchanged; no posthoc relaxation.

| Selected arm | Macro-style pitch accuracy | Classical | Pop | Traditional | Self-fed same-pitch rate |
| --- | --- | --- | --- | --- | --- |
| Starting v17 | 33.571% | 32.977% | 28.389% | 39.347% | 24.457% |
| Matched control | 33.950% | 32.621% | 29.200% | 40.029% | 20.290% |
| Exposure0.5 | 33.595% | 32.662% | 28.735% | 39.388% | 24.457% |

Last-state UNSELECTED exposure mean is33.795%, same-pitch28.804%; it does not reverse
the conclusion. Controls' selected and last states coincide. Exposure provides no
advantage relative to equal-update control and leaves the fixed pop:42824consecutive
pitch77loop in all three seeds. The conditional repeat Brier worsens (0.211270vs
control0.209159). Conditional false-repeat rate65.418%vs66.667%is accompanied by
lower genuine-repeat recall83.110%vs84.004%; it does not establish musical improvement.

Every run actually generated22,464pitch replacements over7,488histories. In the
exposure arm changed-note counts for42/43/44are16,568/16,683/16,529, and changed-last
counts6,238/6,229/6,184. Thus the intervention did expose the student to materially
different pitch histories; its failure is not simply a no-op augmentation. Control
also generates histories for matched forwards but receives no auxiliary loss.

Observed limitations remain: generated pitch histories retain source rhythm, and
an original future pitch is not necessarily the appropriate answer after a divergent
history. These are possible explanations, not proven causal explanations of the
failure. This experiment does not establish that all generated-history training fails.
The result rejects this particular objective/budget, not the general user goal.
A better future supervision source would label the changed context itself rather
than automatically treating the original continuation as its sole correct answer;
no such labels have been generated in this experiment.

No model is promoted/exported. Full records and hashes:
`reports/multistep-exposure-personal-v19-evaluation.json`. All177training tests pass,
including causal prefix masking at every step, generated predecessor intervals,
absolute target preservation, future-label independence, unchanged rhythm/inputs,
short-context rejection and restoration of train/eval mode. Code tests are not
music-quality evidence. The installed app and projects remain unchanged; no download.
