# Observed-meter ablation v94 — no consistent rollout improvement

Four real from-scratch runs isolate explicit observed meter/bar-phase input. Both
variants use the same relative pitch/full-history next-attack objective, six source
work groups, 4274train/1673validation targets, seeds17/29, six epochs,204updates per
run, final-only checkpoints and21frozen96-attack greedy rollouts as v92. No future
auxiliary head or decoder/range/repetition rule is introduced. Each variant has
exactly29041parameters and identical initialization and minibatch order per seed.
A common30-input GRU48 adds five slots: sine/cosine main-bar phase, numerator/16,
denominator/16, and log1p(bar quarters). The control zeros those five slots only.
It is a newly matched architecture, not a claim of bitwise equality with v92's
smaller25-input GRU. All source targets and partitions stay identical.

Observed-time replay uses exact rational main durations. Principal notes, explicit
rests/skips/multirests advance main time; grace notes advance zero. Initial meter
and pickup phase come from the currently observed score placement. CPE movementII
has three observed placement resets and BWV1006Gigue has one; ignoring their
explicit pickup/partial layout would assign incorrect beat positions. Replay
calibrates at the CURRENT observed event's score position, not a later event. It
never reads future grace-group totals, negative grace offsets, future target beat
or future pitch to set an earlier feature. This requires explicit score placement
metadata to be available, as in the piano roll; it is not claimed to infer meter
from pitch alone or solely from accumulated durations without known partials.

Every event prefix/target is checked against v90's exact archived token indices;
all5947examples are unchanged. During free generation, only the last observed
meter/phase seeds the clock. Thereafter generated durations and predicted waits
advance it; no future source reset/phase schedule is replayed. Generated grace
notes still advance zero. Thus the teacher-forced validation features describe
actual observed placement, while rollouts get no future source timing oracle.
Waiting feedback remains a generic rest, not a complete notation renderer.

| Seed | Meter input | Validation pitch match | Same pitch >=24 /21 | Pitch cycles >=3 /21 | Reached MIDI0 or127 /21 |
| --- | --- | ---: | ---: | ---: | ---: |
|17| Zeroed control |14.70%|1|21|20|
|17| Observed meter |17.81%|1|21|20|
|29| Zeroed control |20.38%|15|21|21|
|29| Observed meter |19.84%|11|21|21|

Single-step accuracy rises for one seed and falls for the other. Both variants
still drift down in long stepwise runs and cycle; all84trajectories complete
96attacks with no UNKNOWN timing stops. Meter-on's longest same-direction small-
step runs are43/50notes. All four models fail raw rollout checks. No model is
promoted, offered for improved-music audition, installed, or packaged. Phase input
is not enough in this small six-work setup; this does not show that meter is
irrelevant to music, nor identify a sole cause of the remaining failure.

All389Python tests passed. Six new tests cover pickup/reset replay, zero main-time
advance for grace, exact skip/multirest duration, future-phase prefix isolation,
padding isolation and a REAL LilyPond grace-group experiment: changing a later
grace duration changes the earlier negative grace offset but not its observed
main-beat feature. Twelve saved-weight replays reproduce exact trajectories;
four additional future-target mutations do not change generated events. All
source/data/weight/optimizer-RNG archive hashes and common capacity verify.
All checkpoints and negative results are preserved. Training took86.2seconds on
this CPU, not a minimum-Mac inference-latency certificate.816totaloptimizer updates.

Reproduce in a fresh research run workspace:

```
python scripts/train-meter-attacks-v94.py
python scripts/audit-meter-rollouts-v94.py
python scripts/verify-meter-attacks-v94.py
```

This remains authorized isolated personal research on CC BY-SA review editions,
not production/commercial corpus admission. Validation works have been inspected
during curation; they are not a sealed test, and21contexts are not21independent
works. Classification accuracy and passing tests do not certify musicality.
No installed Studio changes or installer.

Research decision: do not continue claiming progress by stacking features on the
same tiny corpus. Future effort must address independent-source coverage and
train-versus-self-feedback behavior with explicit controls; repeatedly adding
heads or rerunning the same six-epoch command is not a demonstrated fix. Retain
this observed-clock implementation for future properly controlled experiments,
but do not turn its current failures into forced pitch/turnaround postprocessing.
