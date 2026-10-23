# Human-harmony single-note samples — 2026-10-23

Research dataset preparation only. No new weights or desktop update.

## Result

From49 aligned source scores,10 works have usable4/4 single-vocal-line samples under
current runtime limits. Split counts: train1,023 notes/8 works, validation84 notes/1work,
test147 notes/1work. These are too small and stylistically narrow to justify a new
model quality claim. All1,254 samples have human-analysis output supervision.
See `reports/human-harmony-vocal-v1-manifest.json` for hashes and per-work accounting.

`python -m training.human_harmony_data REPOSITORY INVENTORY EMPTY_OUTPUT_DIR`
reproduces the local dataset. Source score hashes must match the reviewed inventory.
The generated JSONL files stay under ignored `training/data/`; they are not shipped.
Adapted analysis labels retain the CC BY-SA4.0 attribution described in
`reports/HUMAN-HARMONY-ATTRIBUTION.md`; original scores are separately CC0.

## Inputs versus targets

Inputs are only the preceding1–16 melody notes. The next performed note is the primary
output target. Human key and Roman-numeral harmony at its onset are separate auxiliary
**output** labels, never token-prefix conditions or input features. A future target's
pitch or analysis label cannot change the preceding-note features. Even human labels
for earlier notes can depend on whole-score interpretation, so none are assumed known
live. A future trained model would have to infer relevant state from its observed input.

Voice/Singstimme/Gesang staff names are required; an accompaniment top note is not guessed
as melody. Ties are merged before sampling. Whole overlapping chord components are
dropped; no arbitrary top-note reduction. Non4/4 sections, cross-bar sustained notes,
zero-duration grace notes and durations>4beats are conservatively excluded. Navigation
and tempo bars reset context. Rests>2beats reset context. Quantized onsets and ends use
the same origin. Velocity is fixed80: these samples do not teach expressive dynamics.
Human labels do not cross unlabelled measures or fill backward from a future chord.

## Remaining gap

The source's49 aligned-score count is not49 usable four-four melody works. Expanding
meter support or sourcing more paired four-four works is required before a meaningful
training comparison. Some excluded original analyses lack explicit score-license
attribution in their headers; differing spelling alone does not resolve that missing
provenance. They remain excluded pending independent score-source verification.
Do not compensate for the small corpus by repeating it and claiming more music learned.
No model training was started from these1,023 training samples.

Regression tests cover analysis-label isolation, target-pitch isolation, unknown harmony,
chord rejection, vocal staff identification and meter filtering. Musical quality and
minimum-Mac latency have not been demonstrated by dataset generation.
