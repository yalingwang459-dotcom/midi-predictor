# Long self-fed context and teacher audit — 2026-10-25

Personal noncommercial research only. Same v16mixed-source restrictions apply;
no new weights trained, no installer generated/sent, no app replacement. The v20
results and code left unsynchronized by the environment outage were restored and
pushed separately before this audit.

## Predeclared collection

Use seed42's v20selected teacher-distilled student, not failed v19weights. Select
12distinct TRAINcomposition groups per repertoire (36total) by SHA256 group order;
within each, choose a fixed source-position hash, preferring>=20observed notes, else
>=8. Only source contexts representable by the teacher are eligible. Freeze source
indices before inference. No validation/test prompts are selected for these labels.

For each prompt, generate24complete events: pitch, rest, duration, velocity, and
updated observed bar phase. No pitch bans, loop guard, teacher forcing of source
rhythm, source future note, chord or phrase endpoint. At every step use a causal
26quarter/64note window ending at the last observed note's end, and normalize onset
origin while retaining known meter/phase. This window differs from the earlier fixed
feedback evaluator, so this is a new TRAINaudit, not a replacement frozen-test score.

Collect states after8/16/24generated events:108attempted snapshots. Require teacher
16tick quantization preserve monophony; reject8ineligible snapshots rather than clip
or repair timing. Label the remaining100with the verified existing SkyTNTteacher,
exact-length batches, its own greedy onset then128pitch probabilities. Teacher is
not supplied the original next note or future onset and has NOloop guard. Cache
features/probabilities and checksum under ignored personal data; no source sequence
or weights are redistributed. Metadata/outcomes in
`reports/long-rollout-teacher-audit-v21.json`.

## Critical finding before any new training

Of100eligible states,24have a same-pitch run of at least4. The student chooses the
same pitch in24/24; teacher chooses it in23/24 (pop17/18, traditional6/6). There are
no long-run classical states in this particular sample. These are single next-note
choices, not proof the teacher itself would repeat forever or that each repeated
next note is musically wrong. Nevertheless, these labels supply only one immediate
departure on the failure states, so blindly treating them as expert loop-recovery
answers is not justified. No student training was performed on this cache.

Do not infer that the global teacher is worse: v20source validation preflight and
partial aggregate student gains remain recorded. They simply did not establish
teacher reliability on these newly visited long-run states. Small roster and fixed
seed42limit generalization; do not mine the known held-out pop:428case into training.

## Prepared real training-target coverage

Count only current v16TRAINexamples, using observed context run length and actual
next-pitch targets. These counts are limited by source filtering, causal crops and
max128samples/work; they are not counts of all available source music.

| Observed same-pitch run at least | Classical next-change | Pop next-change | Traditional next-change | Total next-change |
| --- | --- | --- | --- | --- |
| 2 | 300 | 1,476 | 505 | 2,281 |
| 4 | 19 | 197 | 22 | 238 |
| 8 | 2 | 4 | 0 | 6 |
| 16 | 1 | 0 | 0 | 1 |

Full repeat/change/group counts in `reports/real-repeat-ending-coverage-v21.json`.
These nested thresholds overlap; never sum the rows as independent examples.
There ARElegitimate continued-repeat targets (at run>=8,5continue vs6change), so
banning repetition is not a learned composition rule. Scarcity of prepared long-run
ending targets is an observed limitation, not proof of the sole cause of collapse.

## Decision

Do not spend another matched training run amplifying mostly repeated teacher labels.
The next useful direction is reliable source-grounded repeated-phrase ending examples
and a tested repeat/change decision that can generalize over observed run length,
while preserving intentional repeats. No such new model is claimed trained here.
A hard decoding cap can bound the failure operationally, but remains a separate,
visible opt-out rule and cannot establish learned musicality. User requested no more
installation packages until training/validation is ready; this audit creates none.

All194Python tests passed, including four new tests covering future-token independence,
fully generated timing/phase, causal cropping, valid teacher encoding, unchanged inputs,
and restoration of model mode. No Mac latency, listening or commercial certification.
