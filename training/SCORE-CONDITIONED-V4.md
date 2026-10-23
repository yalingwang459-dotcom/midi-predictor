# Score conditions and human harmony pilot — 2026-10-23

Research only. No desktop installer or deployed weights changed.

## Completed condition experiment

`score_conditions.py` aligns actual key signatures, meters, observed-note beat positions,
fermata marks and sounding other-staff pitch classes to past context notes. A signature
is not an inferred major/minor key. Slurs are not phrase-position labels. Missing labels
remain unknown. Dataset selection and work split match the corrected v3 baseline.

The 11-work corpus has 24,749 notes, 74 signature marks, 43 first-staff fermata
onsets, no explicit mode labels, and no functional harmony symbols. Nine works train,
one validates and one tests; the inspected test work is not a fresh independent benchmark.

A 531,673-parameter conditioned GRU was trained for 12 epochs; validation selected epoch6.
On the same 1,256 targets, pitch accuracy is 28.66%, versus 28.42% unconditioned.
With observed other staves it is 27.95%. Leap accuracy is zero in both candidates.
Free-running chromatic-seed semitone rate remains 96.15% (baseline100%).
This is not a meaningful musical-quality improvement. The candidate is not deployed.
Full evidence: `reports/score-conditioned-v4-evaluation.json` and
`reports/score-conditioned-v4-rollouts.json`.

## Human-analysis alignment pilot

Source: MarkGotham/When-in-Rome, pinned revision
`1c61fe41b8c2910296d7d2bcbf6476c7c1f2fe35`, paths
`Tests/Resources/Example/analysis.txt` and `score.mxl`.
Work: Clara Schumann, Op.12 No.4, *Liebst du um Schönheit*.
Analyst attribution: Mark Gotham, manually, through judicious automation,
and in collaboration with colleagues and students (source header).

The pinned repository README licensing section assigns original analyses CC BY-SA4.0;
converted external analyses retain their separate source licenses. This pilot's header
attributes its score to the OpenScore CC0 encoding. These are separate licenses and must
be preserved in any later dataset distribution. No blanket permission is assumed for
other entries. DCML's NC-SA collections were not used for training or shipping.

`python scripts/audit-human-harmony.py SCORE ANALYSIS OUTPUT` parses copied measures and
Roman numerals with music21 and checks score measure numbers, local positions and
absolute timing. All 111 events align across40 labelled measures; score measure41 is
unlabelled. Source hashes and expanded events are recorded in
`reports/human-harmony-pilot.json`. This checks timing, not correctness of the analyst's
musical interpretation. Alternate analyses are not treated as extra simultaneous truth.
Form headings and untyped `||` markers are not asserted to be cadence types.

## Next gate before another model release

One aligned work is a parser pilot, not a training corpus or evidence of musicality.
Collect multiple verified, attributed score-analysis pairs; partition by work before
training; audit pickups, repeats, meter changes and missing tails. Whole-score human
keys/harmonies may provide auxiliary training targets, but cannot be passed as known
live inputs for a user who has supplied only past notes. Infer such states causally or
leave them unknown. Future phrase endings likewise cannot be supplied as oracle inputs.

Evaluate self-fed continuations, recurrence, chromatic runs, rhythm and phrase behavior,
plus held-out listening comparisons; single-step accuracy alone is insufficient.
Minimum-Mac warmed P95<500ms remains unverified. Do not ship this failed candidate.

## Expansion completed

`prepare-human-harmony.py` now inventories the pinned OpenScore-Lieder subset.
179 manual-analysis filenames were inspected; a strict author/source-header filter
left63 pairs to audit. Of these49 pass timing/meter checks (3,993 harmonic events),
and14 are quarantined for pickup/offset/meter/duplicate-measure issues.116 entries
remain outside this reviewed subset. Automatic-analysis files are never selected.
The49 aligned compositions split deterministically into38 training,6 validation,
and5 test works; score hashes were checked for duplicates (none among aligned pairs).
No note-level training dataset or new model has yet been generated. Existing
released model weights are unchanged. Do not equate49 aligned scores with demonstrated
musical quality or treat this as a composer-held-out benchmark.

Full inventory: `reports/human-harmony-inventory.json`. Adapted harmonic analysis
records retain attribution and CC BY-SA4.0 terms documented in
`reports/HUMAN-HARMONY-ATTRIBUTION.md`. Alignment tests cover meter mismatch even
when first onset matches, missing measures and unlabelled tails.
