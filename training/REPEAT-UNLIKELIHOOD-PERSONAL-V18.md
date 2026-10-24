# Observed-repeat negative-target training — 2026-10-24

Personal noncommercial research using the exact v16mixed-source data and v17retention
selected checkpoints. Same NC-SA/song/individual-encoding limitations apply; not
commercially cleared. No new data, phrase annotations or deployment.

## Source diagnosis before training

In the22,249training samples, contexts ending with at least two identical pitches:

| Repertoire | Contexts | Actual next repeats | Actual next changes |
| --- | --- | --- | --- |
| Classical | 406 | 106 | 300 |
| Pop | 2,360 | 884 | 1,476 |
| Traditional | 639 | 134 | 505 |

Thus repetition cannot be banned. The v17fixed pop:428rollout remains stuck24times
on pitch77in all three seeds, despite real training examples containing both repeat
and change transitions. This is a decoder/training failure diagnostic, not proof that
all musical repetition is wrong. Source context and roles remain imperfect.

## Predeclared intervention and control

Add0.5×negative log(1−P(last pitch)) ONLYwhen the observed context ends in>=2same
pitches ANDthe actual next training pitch differs. All genuine next-repeat targets
receive zero extra penalty. Average over the entire main batch, not merely eligible
rows, so rare negative cases are not arbitrarily magnified. Stable logsumexp(all)
minus logsumexp(nonrepeat alternatives) avoids saturation from clipping the
probability. Ground-truth event cross-entropy remains unchanged.

This is a supervised extra training preference, not a new architecture or a learned
classical rule. Negative labels select the training loss, never the inference input.
At inference no pitch is banned, no same-pitch penalty is appended, and all128MIDI
pitches remain eligible subject to the original valid-range mask. This can still
bias the model against genuine repetitions through shared parameters, which must
be measured explicitly.

Fixed seeds42/43/44; paired UL0vs0.5, both starting from each seed's v17selected
retention checkpoint (450,607parameters). Both retain v17classical pitch KL4,T2,
48rehearsal samples (24piano/24quartet) from original classical TRAINONLYdata,
now with the frozen v17starting student as teacher. Cache128absolute-pitch logits
and checksums; no teacher future note/onset or evaluation examples are cached.
Both arms share main/rehearsal sampling seeds and dropout forwards. Main96balanced,
104steps×3epochs,lr0.0001,clip1,AdamWdecay0.01. Each arm has312updates,
9,984main presentations/style and14,976rehearsal presentations. No architecture,
inference-time compute, source data, update count or future inputs are added.

Keep the same exact validation/test files, classical piano ANDquartet NLLretention
anchors (+1e-6) and macro-style NLLselection, with epoch0fallback. Report all six
runs; never select test-best seeds. The test has been repeatedly inspected in earlier
research, so these results are descriptive, not independent statistical confirmation.

## Required checks

In addition to single-next-pitch accuracy and the fixed8prompt×24fully self-fed
rollouts, report on held-out contexts ending in>=2same pitches: false repeat rate
among actual-change targets, genuine repeat recall, repeat-vs-change Brier score
and pitch accuracy. These are posthoc diagnostics only, not extra selection gates.
A lower false-repeat rate at the cost of lower genuine-repeat recall is a tradeoff,
not an automatic win. Do not treat all lowered repetition or scale motion as better
music. No listening or minimum-Mac end-to-end latency certification.

Code: `training/repeat_unlikelihood.py`, `scripts/train-repeat-unlikelihood.py`,
`scripts/merge-repeat-unlikelihood.py`. Isolated checkpoints under ignored
`training/runs/repeat-unlikelihood-personal-v18/seed-{42,43,44}`. No app update.

## Separate loop-prompt audit

During training, inspect the already reported pop:428test prompt without changing
any loss, roster, budget or selection rule. Its observed ending is not already a
same-pitch run (run length1). At the first generated step, the old v17models assign
pitch77only29.7%,32.9%,30.8%probability, but it is individually the highest-ranked
pitch. Greedy choice therefore selects it even though alternatives collectively
have more probability. The actual next source note changes pitch; this label is
used ONLYfor reporting, never supplied to the model or added to training. The
subsequent self-fed repeats then enter the observed-run condition targeted by this
experiment; the objective does not address the first step when the run length is1.

This illustrates that a greedy loop need not start with extreme probability.
The compact teacher can perpetuate its mistakes; retaining it is no guarantee of
useful completion. The audit stores metadata and model probabilities, no original
source-note sequence, in `reports/repeat-loop-prompt-audit-v18.json`.

## Completed results and decision

All six runs completed. Both arms selected epochs2/3/3under the unchanged validation
NLL/retention rule. All selected states are genuinely updated. There was no test-based
hyperparameter/gate change. The starting v17macro pitch mean was33.571%.

| Selected arm | Macro-style pitch accuracy | Classical | Pop | Traditional | Self-fed same-pitch rate |
| --- | --- | --- | --- | --- | --- |
| Matched control | 33.883% | 32.758% | 28.987% | 39.905% | 24.819% |
| UL0.5 | 33.922% | 32.607% | 29.399% | 39.760% | 24.819% |

The UL/control gap is only0.039percentage points. Do not attribute the entire change
from v17to this objective: both arms received additional training. Last-state
UNSELECTED macro pitch accuracies are33.873%(control) and33.905%(UL).

Conditional held-out diagnostics use912contexts per seed that already end with
>=2same pitches:298actual next repeats and614actual next changes. Aggregate the
same denominators over three seeds:

| Selected arm | False repeat among true changes | Genuine repeat recall | Pitch accuracy on these contexts | Repeat Brier (lower better) |
| --- | --- | --- | --- | --- |
| Starting v17 | 66.287% | 83.669% | 34.832% | 0.210019 |
| Matched control | 67.590% | 85.011% | 35.051% | 0.209297 |
| UL0.5 | 63.246% | 81.320% | 34.613% | 0.210186 |

The intervention reduces false repeat by4.343percentage points vs control but loses
3.691points of genuine-repeat recall, reduces conditional next-pitch accuracy and
does not improve Brier calibration. It shifts the repeat/change tradeoff rather than
solving the failure. Neither it nor the control changes the fixed pop:428loop:
all three seeds still produce24consecutive pitch77notes. Fully self-fed same-pitch
rates are identical between arms. No reliable improvement in musical continuation
is established, and no checkpoint is exported/promoted despite passing validation.

The observed next-note supervised correction is insufficient for the self-fed loop
in this bounded experiment. It does not establish that repetition bans or stronger
negative weights would be appropriate. No conclusions about classical correctness,
listening quality or minimum-Mac latency are supported. Source context truncation,
compact-parent bias, exposure to generated histories and lack of verified phrase
structure remain unresolved. Full records:
`reports/repeat-unlikelihood-personal-v18-evaluation.json`.

All173training tests passed. Four new tests cover observed-context eligibility,
zero penalty/gradient on genuine repetitions, negative-target gradient direction
and numerical stability with nonzero correction at extreme repeat confidence.
Test success is not musical-quality evidence. App and user projects remain unchanged;
no user download required.
