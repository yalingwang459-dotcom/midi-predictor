# Frozen-parent classical retention — 2026-10-24

Personal noncommercial research only, using the exact mixed-source v16data and
v14selected student checkpoints. Same source restrictions apply; no commercial
clearance, raw-music/checkpoint redistribution or desktop deployment.

## Question

v16's new pop/traditional works improved final-state matching in those repertoires
but failed classical validation retention. Test whether an explicit rehearsal penalty
reduces forgetting without adding inference-time model size or inputs. This does not
add phrase labels or claim to teach classical composition rules.

## Predeclared comparison

Three seeds42/43/44; two arms each. Both use expanded v16training data and the same
450,607parameter student initialized from the corresponding v14KL0.5selected weights.
Keep original validation/test bytes and the original gate: classical piano ANDquartet
validation pitchNLL cannot exceed parent anchors beyond1e-6; macro-style validation
pitchNLL must improve. Include unchanged epoch0. No test-selected model or relaxed gate.

Freeze a separate copy of each starting student, evaluate it on the5,760original
classical TRAINsamples, and cache its128valid absolute-pitch logits. Store a checksum
per seed. This teacher is the old small student, not SkyTNT and not a claim of expert
musical correctness. It receives observed context only, no target note or future onset.
It is absent from deployed inference, and no validation/test logits enter the cache.

Every update samples main96(style-balanced32each) plus rehearsal48(24piano/24quartet)
with replacement. Control computes the same rehearsal forward without an added loss;
retention adds4×T²KL(parent||student), T=2, on pitch distributions only. Both share
main/rehearsal RNG seeds and dropout-forward order. Ground-truth next-event CE on
main96is unchanged, with four event heads. No extra ground-truth rehearsal CE, teacher
phrase labels, duration/gap distillation, or arbitrary pitch bans are introduced.

The KL is a soft preference, not a hard guarantee against forgetting. It can also
preserve parent mistakes; it may impede learning. Control/retention both receive
3epochs×104updates=312updates,9,984main presentations/style and14,976rehearsal
presentations total. These are reused examples, not new music. AdamW0.0001,clip1,
weight decay0.01,oneCPUthread/seed, all six runs reported. The control is matched
within this experiment; its dropout stream differs from v16because of extra forwards.

Save selected and last states separately. Frozen test6,553has already been inspected
in earlier experiments, so it is not an untouched confirmation set. Report all seed
results and fixed8prompt×24step fully self-fed continuation, not only one-step pitch
accuracy. These statistics do not establish listening quality. No Mac end-to-end
latency measurement is performed; architecture and inference inputs remain unchanged.

Reproduce using `scripts/train-retention-distillation.py` with parent v12data,
expanded v16data and matching v14seed checkpoint, then
`scripts/merge-retention-distillation.py`. Runs under ignored
`training/runs/retention-distill-personal-v17/seed-{42,43,44}`.

## Completed results and decision

All six runs completed, with the unchanged validation gate. Selected epochs:
control0/3/1; retention3/3/1. Every retention seed selected a genuinely updated state;
retention does not mean all later epochs passed (seed44epochs2/3still failed quartet
NLL retention). There was no test-based gate relaxation or model choice.

Three-seed equal-repertoire mean test pitch accuracy:

| Selected model | Macro-style | Classical | Pop | Traditional | Generated same-pitch rate |
| --- | --- | --- | --- | --- | --- |
| Starting v14parent | 33.236% | 32.895% | 28.004% | 38.810% | 20.833% |
| Matched control | 33.403% | 32.470% | 28.721% | 39.016% | 20.833% |
| Retention KL4 | 33.571% | 32.977% | 28.389% | 39.347% | 24.457% |

Selected retention macro accuracies per seed42/43/44are32.947%,34.061%,33.705%.
Their corresponding initial values were32.512%,34.077%,33.119%; the improvement is
not uniform across seeds. The selected retention/control mean difference is only
0.169percentage points. Last-state diagnostics, NOTalternative chosen checkpoints:
control33.659%,retention33.571%; same-pitch rates16.667%and20.290%respectively.

The penalty provides a feasible retention path under this budget: all three seeds
have updated selected states while the control has two. It does not establish a
statistically significant advantage or phrase-level musicality. Pitch matching rises
slightly relative to the initial parent, but the selected model's fully self-fed
same-pitch rate worsens. All three retention models still emit24consecutive pitch77
notes on the fixed pop:428prompt. Other prompts still show scalar or short-interval
cycles. These are observed failures; repetition is not categorically disallowed in
music, but these diagnostics do not meet the intended useful Tab-completion quality.

No checkpoint is exported/promoted to the application despite passing the validation
NLL gate. Preserve the trained states for research and the full per-seed outcomes in
`reports/retention-distill-personal-v17-evaluation.json`. The next unresolved issue
is ranking useful continuations under self-fed contexts, not merely retaining old
one-step distributions. No claims of learned composition rules, commercial readiness,
minimum-Mac performance, or improved listening quality.

All169training tests passed, including four new checks for rehearsal-domain balance,
missing-domain rejection, detached teacher/student gradient flow, exact cached parent
scores and zero KL for identical distributions. These are code checks, not musical
listening judgments. No user download or installed-model change for this experiment.
