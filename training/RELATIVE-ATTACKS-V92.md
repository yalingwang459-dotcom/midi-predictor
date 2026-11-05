# Matched relative representation pilot v92 — better source fit, failed rollouts

Eight real from-scratch training runs compare two pitch representations and two
context views, across both frozen seeds17/29. The six source work groups, 4274
training targets, 1673 validation targets, 21 rollout contexts, duration/wait
vocabularies, six epochs, batch128, AdamW lr=.001 and final-only checkpoint policy
are asserted identical to v91 before training. Each run has204 updates (1632total).

A common architecture gives every run exactly28321parameters: the same GRU48,
256-entry input table and255-class pitch output plus unchanged role/timing heads.
Absolute controls are retrained with this common capacity; old v91's20066parameter
models are historical comparators only. All variants within each seed load the
same initial state and batch orders. The absolute model uses physical MIDI pitch
inputs/targets. The relative model centers every observed pitch on the LAST
OBSERVED attack (never a future target), and predicts the next signed interval.
Decoding converts that interval back to a MIDI pitch. Both mask only classes
outside MIDI0–127. There is no repeat cap, jump penalty, forced turnaround,
range learned from validation, source retrieval, retry or alternate sampler.

| Seed | Representation/context | Validation pitch match | Same pitch >=24 /21 | Exact pitch cycle >=3 /21 | Reached MIDI0 or127 /21 |
| --- | --- | ---: | ---: | ---: | ---: |
|17| Absolute/full |10.40%|21|21|0|
|17| Absolute/last |11.95%|0|21|0|
|17| Relative/full |18.35%|2|21|13|
|17| Relative/last |13.69%|0|21|21|
|29| Absolute/full |13.21%|21|21|0|
|29| Absolute/last |15.00%|0|21|0|
|29| Relative/full |18.95%|0|21|21|
|29| Relative/last |13.69%|0|21|21|

All trajectories contain96attacks with zero UNKNOWN timing stops. Relative/full
uses history better than its matched last-attack counterpart on these source-next
labels in both seeds. The small two-work validation set is not a sealed test;
this is not a general statistical musicality result. Role accuracy remains
majority-class dominated, not demonstrated grace-note competence.

The crucial failure: relative output often walks down by small steps for dozens
of notes, reaches a physical MIDI edge and cycles. The longest same-direction
stepwise spans are49and52notes for the two relative/full runs. Relative/last
simply walks in whole tones. Absolute variants stick to a pitch or two-pitch loop.
Thus reducing same24 from42/42 to2/42 across relative/full seeds is NOT a solution:
it changes the failure mode. All eight models fail the raw rollout gate and none
is promoted, auditioned as improved music, installed, or used for an installer.
Stepwise motion/short repeated patterns are descriptive diagnostics, not universal
bad-music rules. Here the long degeneracy and boundary drift remain explicit.

The source events are the same CC BY-SA personal-research review data as v91,
not a commercially admitted corpus. Future intervening timing is supervised only;
observed features use pitch/role/written duration, no source grace offsets or future
group totals. Waiting-time feedback remains a generic rest, not faithful skip/
performance reconstruction. Actual score targets are one valid composed answer,
not the unique musical continuation. Greedy decoding is fixed in every comparison;
no sampling benefit is credited to learned weights.

Validation:379 Python tests passed, including transposition-invariant observed
features, observed-only anchoring, distinct rest code, physical-bound-only masks,
exact-cycle and stepwise diagnostics. All eight weight and optimizer/RNG archives
have verified hashes;24 frozen-case replays reproduce exact generated sequences.
All models/failures are saved; no epoch/seed selection. Current CPU training took
90.6seconds, not a baseline Mac inference-latency certificate.

Reproduce in a fresh research run workspace:

```
python scripts/train-relative-attacks-v92.py
python scripts/audit-relative-rollouts-v92.py
```

Next hypothesis: next-attack likelihood alone permits a locally plausible default
motion to dominate self-feedback. This experiment does not prove the training
objective is the sole cause; tiny corpus, omitted metrical context and architecture
also matter. A controlled future experiment may supervise multiple future
source-derived interval/contour horizons from observed past only, using future
notes strictly as labels. It must keep next-note inference causal, generate just
one next attack, freeze this comparison setup, and avoid substituting forced
turnaround or curated source fragments. Do not just train the same command longer.
