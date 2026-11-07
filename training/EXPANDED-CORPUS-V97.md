# Expanded-corpus factorial v97 — drift replaced by short loops

Eight real from-scratch runs cross fixed/expanded training data with per-target/
per-work loss, using both frozen seeds17/29. The original4274training targets stay
fixed; the expanded arms add1710explicit violin-line targets from the three
Playford titles, yielding5984training targets. The SAME1673validation targets and
21source-prefix rollout cases remain unchanged in every arm. Bass parts supply
zero targets. All three new titles share one training-only collection split group;
no movement, variant, transposition or collection version enters validation.

All models share meter-on relative/full-history input, architecture/initial state
per seed, optimizer/loss coefficients, batch128, physical-MIDI-only mask and greedy
96-attack decoding. Seven named works in expanded training are not seven unrelated
source collections: three share the same Playford edition. Original editions and
CC BY-SA/Public Domain attribution remain explicit; this is authorized isolated
personal research, not commercial/production corpus admission. The melodies over
ground bass are not certified unaccompanied repertoire or aesthetic gold targets.

## Fair-budget details

- Every arm has204optimizer updates, not equal epochs on differently sized corpora.
- Fixed arms traverse six complete passes,25644record exposures. Expanded arms
  traverse four complete passes plus2048records of a fifth,25984exposures.
- The small exposure difference comes from last-batch sizes; update budget is the
  controlled resource. All per-work exposures/pass coverage are recorded.
- Within each corpus and seed, target/work-weighted arms use identical batch
  schedules, checked by SHA256. All records are unique within each pass.
- Per-work weights use TRAINING canonical-work counts only, N/(K*n_work), mean1.
  No pitch/direction/repetition class is up/down-weighted. Partial-pass realized
  work masses need not be exactly equal despite the full-corpus objective.
- A shared vocabulary is built from the UNION of both TRAINING corpora only. New
  source duration4 adds one class for every arm. All models therefore have29090
  parameters. v96's smaller vocabulary/initialization is historical, not a bitwise
  comparison; fixed controls are retrained under this common setup.

## Frozen results

| Seed | Corpus / loss | Validation pitch match | Same24 /21 | Pitch cycles >=3 /21 | Reached MIDI0 or127 /21 |
| --- | --- | ---: | ---: | ---: | ---: |
|17| Fixed / target |18.89%|0|21|21|
|17| Fixed / work |16.68%|0|21|21|
|17| Expanded / target |15.72%|0|21|0|
|17| Expanded / work |13.69%|0|21|0|
|29| Fixed / target |15.36%|3|21|17|
|29| Fixed / work |13.69%|0|21|21|
|29| Expanded / target |14.58%|0|21|0|
|29| Expanded / work |14.17%|0|21|0|

All168trajectories complete96attacks without UNKNOWN stops. Expanded arms remove
physical-edge drift in these84cases, but ALLstill loop, predominantly between two
pitches a whole tone apart. For example, an expanded/work rollout repeats85,83,
85,83...rather than declining indefinitely. Longest same-direction small-step runs
fall from42/43notes in fixed controls to2/6in expanded arms, not evidence of
musical phrase development. Source validation accuracy generally declines; one
work-weighted seed rises slightly. No model is promoted, auditioned as improved
music, installed or packaged. The cases overlap and are not168independent works.

The new data DOES change the weak ranking behavior: downward top choices on real
validation prefixes fall from96–100%in these fixed arms to57–79%in expanded arms.
This is not an imposed directional rule, but the replacement of one attractor by
a two-note attractor fails the user's musicality objective. Three related sources
are not enough to judge all data expansion or cross-style learning.

Another important diagnostic: next-pitch fit on the TRAINING records is only
14.2–20.3%across the eight final models. The next step should test small known-
example learnability/optimization before assuming further corpus growth or more
input heads will fix it. Low train fit alone does not prove an implementation bug
or a sole cause; training examples can be ambiguous and generalization should not
be equated with memorizing a piece. A deliberate overfit sanity check, if run,
would be a diagnostic only, never a copied-melody product or music-quality claim.

## Verification and artifacts

All399Python tests passed. Three new tests verify deterministic fixed update
counts for unequal corpora, full-pass coverage followed by a partial pass, and
rejection of repeated source indices. All data/source hashes, common training-only
vocabulary, work/collection isolation, unchanged validation roster, exact batch
schedules, exposures, equal capacity and204steps verify. Twenty-four saved-weight
replays reproduce frozen generated events. Eight final weights and complete
optimizer/RNG/seed-update recipe checkpoints are preserved and hash-verified.
The deterministic sampler can be reconstructed from corpus/seed and204completed
updates. Training took184.5seconds on this CPU,1632totalupdates; this is not a
minimum-Mac inference-latency certificate. No installed Studio changes/installer.

```
python scripts/train-expanded-corpus-v97.py
python scripts/audit-expanded-corpus-v97.py
python scripts/verify-expanded-corpus-v97.py
```

Use research Python and a fresh run workspace. The concise protocol was written
before fitting. Report includes every final seed/arm, per-work source metrics,
raw trajectories and diagnostics; no checkpoint/seed/clip selection or correction.
The inherited source-phase audit describes original lines; new-line timing is
replayed and prefix/target-checked from the additional hashed source archives.
