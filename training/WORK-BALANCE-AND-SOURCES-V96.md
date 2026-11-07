# Work weighting and separately archived melody sources v96

Two separate tasks were completed without confounding their effects. The weighting
trial uses EXACTLY v94's fixed4274training/1673validation targets and21rollout
contexts. Three new source melodies are archived separately and NOT used in that
trial. No directional class weighting, repeat penalty, forced turn or new decoder.

## Fixed-corpus weighting trial

All four models start fresh with matched meter-on relative/full-history inputs,
29041parameters, initial state per seed, batch order, six epochs and204updates.
The sole experimental difference is a fixed per-target loss multiplier derived
only from TRAINING canonical-work counts. Every original row is visited exactly
once per epoch. This is objective reweighting, not stochastic resampling.

| Training work | Target count | Per-target multiplier |
| --- | ---: | ---: |
| Quantz Minuetto, all variants ONE work |1636|0.653117|
| Giuliani Op.38, all variants ONE work |824|1.296723|
| Quantz Capricio |619|1.726171|
| JS Bach BWV1005 |1195|0.894142|

Weights equal N/(K*n_work); mean weight1 and total loss mass per work1068.5.
They do not inspect pitch, interval, future direction, validation labels or listener
preference. Loss/head coefficients, gradient clipping and optimizer stay fixed.

| Seed | Objective | Validation pitch match | Macro over two validation works | Same24 /21 | Pitch cycles >=3 /21 |
| --- | --- | ---: | ---: | ---: | ---: |
|17| Per target |17.81%|19.50%|1|21|
|17| Per work |18.71%|21.19%|0|21|
|29| Per target |19.84%|21.67%|11|21|
|29| Per work |19.01%|21.15%|0|21|

The balanced models have no same24cases across these42fixed trajectories, but
ALLstill cycle, drift to the physical MIDI edges and fail the raw rollout gate.
On genuine source prefixes, downward top choices INCREASE from83.02%to92.23%
(seed17) and99.82%to99.94%(seed29). Removing same24does not establish improved
music: failure changes form. Stepwise drift remains43/50notes long. Accuracy
changes sign across seeds; no stable musicality benefit is established. No model
is promoted or installed. The42cases overlap and are not42independent works.

Both per-target controls reproduce v94meter-on BITWISE for every parameter,
validation metric and frozen event, demonstrating that the pipeline change did
not move the baseline. All four final weights, optimizer/RNG states and negative
results are preserved. Training took99.3seconds on this CPU,816totalupdates,
not a Mac inference-latency result. The mixed CC BY-SA sources remain authorized
personal-research data, not production/commercial corpus admission.

## Three separately archived named sources

At pinned Mutopia revision2144afd6f52d56c5b6995b8b589ef1268b3139f0, these editions
explicitly label Violin and Ground Bass in separate scores:

| Playford Division Violin,1685 | Violin attacks | Review next-attack targets |
| --- | ---: | ---: |
|02: Duke of Norfolk / Paul's Steeple |614|613|
|04: Old Simon the King |560|559|
|23: Johnny Cock thy Beaver |539|538|

The editions declare Public Domain, typesetter Allen Garvin. Original files,
headers, source hashes and officially converted hashes are preserved. All six MIDI
outputs retain every message/track/delta-time/tick-resolution after observer
insertion. The explicitly named violin streams match monophonic MIDI pitch order
exactly; bass streams remain in audit archives and contribute ZERO melody targets.
No highest-pitch extraction, source clipping, deleted notes or invented events.

The1710new records represent three named tunes but ONE shared collection group.
Future splits must keep the entire collection together; row split_group explicitly
uses that collection, while canonical_work retains each source tune identity.
These are melodies over ground bass, NOT certified originally unaccompanied works
or independently approved aesthetic examples. The expansion is not presented as
three proven new solo benchmarks or as musicality already learned by the models.
The new records remain quarantine and are not added to the trial's5947records.

A screened Quantz Allegro explicitly says Flute and Basso Continuo; it was not
silently added as unaccompanied repertoire. Source eligibility and its limitations
are kept explicit rather than increasing counts under a misleading label.

## Validation and reproduction

All396Python tests passed. Three new weighting tests verify equal total work
mass, unit mean weight, order invariance, uniform reduction for equal work sizes
and rejection of an empty corpus. Twelve final-weight replays match frozen events;
all four model/resume hashes verify. New-source archive round trip,1710lead-only
records, exact source hashes and shared collection partitioning also verify.

```
python scripts/train-work-balanced-v96.py
python scripts/audit-work-balanced-v96.py
python scripts/expand-division-sources-v96.py --out /fresh/output
python scripts/verify-work-balanced-v96.py
```

Use the research Python environment and a fresh run workspace. Newly archived
editions/record checks do not imply musicality; no new audition or installer is
issued and installed Studio is unchanged. A subsequent expanded-versus-fixed
corpus comparison must preserve grouping and decoder/architecture controls; the
weighting hypothesis alone has not solved the context-dependent ranking failure.
