# Training-only repertoire expansion — 2026-10-24

Personal noncommercial mixed-source research. Existing DCML Mozart NC-SA, OpenScore
CC0 quartets, POP909 software MIT notice (not blanket song rights), and music21
individual-encoding permissions still apply. No commercial clearance or redistribution
of source music, teacher weights, or trained checkpoints. No desktop update.

## Question and fixed protocol

The v15 residual capacity experiment did not improve the selected compact student.
Here the intervention is real training-work diversity, not a larger model or more
optimizer updates. Preserve the v12 original training prefix and exact validation/test
bytes. Add60previously unused POP909 title groups and60traditional tune title groups,
all TRAINONLY. Each source yields at most128evenly spaced clean next-note targets.

Select by normalized title SHA256 order before model inference. Reserve every existing
work group across ALL splits and full transposition-invariant melody fingerprints;
keep all canonical POP versions of each title in the same reserved group. Scan only
the declared first three O'Neill books (0001–0200) for traditional additions. Require
at least16clean targets per added work. All new sample IDs and source hashes are in
the manifest. These checks do not detect every alias or partial quotation.

Existing explicit MELODY track/single-part extraction, overlap-component removal,
source boundary, meter and causal context checks are unchanged. No new phrase-ending
labels, harmonic inputs or genre tags are supplied to the model. This broadens source
examples but does not itself teach a verified theory of phrase structure.

Training grows from9,904to22,249targets: classical stays5,760; pop2,553→10,116;
traditional1,591→6,373. Pop/train works20→80and traditional20→80.
Validation3,295and test6,553remain byte identical. Source-level test groups have been
inspected in earlier research; this is not a fresh confirmatory test.

Context-length audit (original→expanded): pop median10→10notes, contexts of at least
16notes924→3,508; traditional median28→31notes, >=16contexts1,109→4,750.
Thus new pop diversity does not fix short source contexts; segmentation/overlaps and
source roles remain limitations. No claim that all tracks are expert-verified melodies.

## Matched training

For seeds42/43/44, start each arm from the corresponding v14KL0.5selected student.
Keep the450,607parameter architecture. Compare original vs expanded train sets, each
with3epochs of104updates, batch96(32/style), AdamW0.0001,clip1, no teacher KL.
Both arms receive exactly312updates and9,984sample presentations per style, sampled
with replacement. Larger pools mean lower repeat exposure, not a longer budget.
Initialization/dropout seed and sampling RNG seed match, though example identities differ.

Use unchanged classical piano/quartet validation NLL retention gates and macro-style
validation NLL selection, including epoch0fallback. Save all final states separately
for posthoc diagnostics, never choose by test. Evaluate one next event on the frozen
test plus24fully self-fed notes on the same8source prompts. Single-note accuracy and
repeat statistics do not establish pleasant music or valid phrase endings.

`training/repertoire_expansion.py` checks held-out byte hashes and parsed rows,
original train prefix, novel work/fingerprint roster, and added sample membership.
The actual prepared data passed these checks. The first launched jobs used equivalent
hash/parent checks before the shared full guard was factored out; the full roster guard
was run separately on the exact unchanged data during training.

Reproduce data with `scripts/expand-note-repertoire.py` and matched seed runs with
`scripts/train-repertoire-expansion.py`. Data/checkpoints stay in ignored personal
research folders. The teacher is absent from this experiment's training/inference
path; these source additions carry the same personal-use restrictions as before.

## Completed results

All six predeclared runs completed. No epoch in either arm passed all validation
retention/selection gates: selected epochs are0/0/0for both arms. Thus both selected
models reproduce the v14parent, mean macro-style test pitch accuracy33.236%, and
24step generated same-pitch rate20.833%. No newly trained model is promoted.

Posthoc final-epoch diagnostics (not selected or deployed):

| Equal-budget arm | Macro-style pitch accuracy | Classical | Pop | Traditional | Generated same-pitch rate |
| --- | --- | --- | --- | --- | --- |
| Original repertoire | 33.523% | 33.470% | 28.309% | 38.789% | 25.000% |
| Expanded repertoire | 33.775% | 32.497% | 29.213% | 39.616% | 20.833% |

Expanded data improves final-state pop/traditional pitch matching relative to the
matched control but reduces classical matching. Every expanded epoch failed the
classical-quartet validation NLL anchor; some also failed piano retention. No gates
were relaxed after seeing these results. The0.252percentage-point final-state macro
advantage is descriptive, with3seeds and previously inspected test data, not a proven
quality improvement. More authentic works alone did not solve the retention tradeoff
or establish phrase-level musicality. No verified new phrase labels were introduced.

The manifest retains original parent selection/split-scope text as historical fields;
`expansion.new_works` plus updated `works` and counts describe the actual added roster.
Added POP and folk works are exclusively training. Full metrics/checkpoint hashes:
`reports/expanded-repertoire-personal-v16-evaluation.json`.

All165training tests passed, including four new expansion-invariant tests. These code
checks are not listening evaluations. Data and checkpoints stay local to the research
workspace, no Mac latency has been measured, and the installed desktop model is
unchanged. No download is required for this experiment.
