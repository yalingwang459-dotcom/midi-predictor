# Typed cadence corpus: read-only audit — 2026-10-23

Read-only candidate verification completed. No annotations were added to the app's
training corpus and no weights were trained or replaced.

## Source and permission scope

DCMLab/mozart_piano_sonatas, pinned revision
`5337257a5318711e6302cfe85c3f1a6ade3c6271`.
The repository LICENSE and README specify CC BY-NC-SA4.0, which includes a
noncommercial restriction. This audit does not assume permission for commercial
model training/distribution. Clarify the user's actual use before any training on
this candidate; no new license or permission is claimed here. Current product-oriented
weights stay separate. Raw TSVs and source scores are not redistributed in this repo.

Citation: Hentschel, J., Neuwirth, M., & Rohrmeier, M. (2021), *The Annotated Mozart
Sonatas: Score, harmony, and cadence*, TISMIR4(1),67–80, doi:10.5334/tismir.63.

## Actual annotation coverage

18composition groups /54movements. Typed cadence annotation rows:

| Source type | Rows |
| --- | ---: |
|PAC|528|
|HC|398|
|IAC|69|
|DC|38|
|EC|82|
|Total|1,115|

Raw phrase markers: `{`821, `}`831, `}{`241; total1,893marked rows. Counts are source
annotation rows, not independently verified unique performed events or complete phrases.
Do not reinterpret all blanks as non-boundary negatives. The braces are separate fields
from the ambiguous RomanText double bars in the previous corpus.

## Position consistency

The script links harmony `mc` to encoded measure `mc`, converts fractional whole-note
`mc_onset` into quarter-note units (multiply by4), and compares the result against the
explicit absolute `quarterbeats` column. Rational values like121/2must stay rational,
not be classified as malformed numbers. Among cadence/phrase-marked rows,15have an
unknown absolute timeline; keep these unresolved. There are no remaining parse errors,
missing encoded measures, out-of-measure positions or absolute offset mismatches in
this table-level check. This is not score-note alignment or musicological validation.
Repeat alternatives, unfolding and annotation layers remain to be reviewed.

`reports/typed-cadence-candidate-v7.json` contains aggregate counts, per-movement issue
counts and source hashes. It exports no raw annotation labels or note sequences.

```sh
python scripts/audit-typed-cadence-corpus.py /tmp/mozart-phrase-corpus training/reports/typed-cadence-candidate-v7.json
```

## Training gate

This is a concrete candidate with typed human cadence supervision, unlike9isolated
phrase starts. Still,18sonatas are not54independent compositions: split by sonata,
never random notes or movements. The piano scores are polyphonic; do not quietly
extract the top note and call it a verified melody. A model with only a user-written
single melody must infer harmonic context; future full-score harmony/cadence labels
are outputs for supervision, not live inputs.

Training has not started. The user answered that intended use is undecided.
Preserve future commercial options: do not use this NC-SA candidate to train app
weights. Continue looking for suitably permissive sources; the read-only audit may
remain as source research. Keep the15unknown-timeline rows excluded pending review.
No new installer or download for the user is needed.
