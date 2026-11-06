# Source-future auxiliary pilot v93 — no stable improvement

Four real from-scratch training runs isolate an auxiliary objective. Both variants
use the same full-history relative representation as v92, same4274training and
1673validation records, six whole-work groups, seeds17/29, six epochs, batch128,
optimizer/update budget, loss for the next attack, physical MIDI-only mask and
21frozen greedy96-attack rollouts. Each model has65806totalparameters; both include
the same auxiliary heads, unused in next-only controls. At ordinary inference
only the original next-attack heads run; there is no future target, future logits,
beam reranking, database fragment, forced turn, repeat cap or sampling change.

The extra three heads predict signed pitch displacement from the CURRENT OBSERVED
anchor to source attacks2,4and8. They share the causal observed-prefix encoder.
Each valid horizon adds0.2cross-entropy. Source links must preserve the exact
preceding/target attack, stay inside the same canonical work and source line,
and be unique. Incomplete tails are masked; they are not padded with invented
future notes. All future events are labels only, never model features. The source
protocol was written before fitting and reuses v92's fixed validation roster.

| Seed | Objective | Validation next-pitch match | Same pitch >=24 /21 | Exact pitch cycles >=3 /21 | Reached MIDI0 or127 /21 |
| --- | --- | ---: | ---: | ---: | ---: |
|17| Next only |18.35%|2|21|13|
|17| + horizons2/4/8 |18.83%|0|21|21|
|29| Next only |18.95%|0|21|21|
|29| + horizons2/4/8 |18.53%|19|21|10|

All trajectories complete96attacks, with no UNKNOWN timing early stops. Auxiliary
training's effect on single-step pitch accuracy changes sign across seeds, and
one seed regresses severely on same-note collapse. Stepwise downward drift and
loops remain. There is no consistent improvement and all four models fail raw
rollout checks. No model is promoted, auditioned as improved music, installed or
used for an installer.

A further check explains why auxiliary accuracy is misleading here. In BOTH
auxiliary-trained models, the highest-scoring displacement is zero for EVERY
validation prefix at ALL three horizons. Their respective source accuracies are
14.25%,11.24%,9.62%, exactly the baseline that always predicts the most frequent
TRAINING displacement (zero). These are returns to the current pitch after2/4/8
attacks, NOT necessarily consecutive repeated notes; legitimate musical returns
must not be marked bad or globally penalized. The finding concerns a context-
insensitive top choice. It does not prove all conditional probabilities identical,
or that source return patterns are musically wrong. Untrained control auxiliary
heads are not a meaningful musical baseline; the train-mode baseline is recorded.

Control integrity is unusually strong: every original next-only parameter is
BITWISE equal to the matching v92 relative/full checkpoint; validation metrics
and every frozen generated event also match exactly. Thus the new architecture
or replay pipeline did not silently change the baseline. Both variants have equal
total capacity, although the auxiliary heads are inactive in controls and normal
inference. Future-head parameters can be changed without changing next-attack
inference in a unit test.

All383Python tests passed. Four new tests cover exact horizon labels, tail masks,
no cross-work linking, rejected broken source links, future-label-only changes and
inference independence from auxiliary heads. Twelve additional saved-weight
replays reproduce frozen trajectories. All weight and optimizer/RNG resume archive
hashes verify; four checkpoints remain saved. Training took89.1seconds on this
CPU, with816total optimizer updates. This is personal research on the same small
CC BY-SA review corpus, not commercial data admission, a sealed test or Mac latency
certification. No source count, passing test or classification score proves music
quality. Waiting-time feedback remains the earlier generic-rest approximation.

Reproduce in a fresh research run workspace:

```
python scripts/train-multihorizon-attacks-v93.py
python scripts/audit-multihorizon-rollouts-v93.py
python scripts/verify-multihorizon-v93.py
```

Research decision: do not keep stacking these future-pitch heads or repeat the
same command expecting a musical result. This tests only a simple linear-head
multi-position objective, not every possible form of musical planning. Next isolate
restoring causally available meter/beat position, previously omitted from this
written-event pilot, and compare against the same context-free priors and raw
rollout diagnostics. Beat features must be computed from observed main-time events
and explicit time signatures; future-dependent grace offsets remain excluded.
The six-work corpus remains a serious limitation requiring broader independent
works before claiming compositional generalization.
