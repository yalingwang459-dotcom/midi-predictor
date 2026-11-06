# Frozen source/self-prefix distribution audit v95 — bias precedes feedback

No new model is trained. All four v94 checkpoints are frozen and hash-verified.
The audit queries all1673unique validation source prefixes, replays ALL84saved
96-attack trajectories with exact event equality, and follows real source links
for paired per-step distribution comparisons until each source line ends. It
never scores a divergent generated prefix against a supposedly unique correct
original future. Source-following answers are one composed path, not the only
valid continuation of an altered context. No generated path or seed is selected.

The actual validation next attacks are51.82%downward,4.54%same pitch and43.63%upward.
The most frequent TRAINING interval is-2; predicting it constantly matches13.69%
of validation source pitches. Model summaries on genuine observed histories:

| Seed / meter | Top choice downward | Mean top probability | Mean probability mass on ALL downward choices | Older-pitch shuffle changes top choice |
| --- | ---: | ---: | ---: | ---: |
|17 / off |95.70%|14.91%|51.97%|6.10%|
|17 / on |83.02%|15.93%|52.01%|28.51%|
|29 / off |100.00%|15.51%|50.99%|15.48%|
|29 / on |99.82%|14.47%|51.07%|17.04%|

This distinguishes aggregate probability from argmax behavior: total down/up mass
is fairly balanced, but the highest individual interval is usually a downward
small step. Repeated greedy choices can exaggerate that weak local ranking into
long monotone motion. This bias is already present on true prefixes; the failure
is NOT confined to self-generated histories. Top probability is a model softmax
value, not calibrated musical quality or a probability that a listener likes it.
The model still changes predictions with context, so claiming it completely
ignores history would also be false.

Raw source/self head distributions diverge as histories differ, but the measured
rollouts do not exhibit a universal progression toward high confidence. Overall
masked-policy mean entropy actually rises from roughly3.03–3.08nats on unique
source prefixes to3.23–3.32nats on generated prefixes. These aggregate groups are
not paired independent samples; per-step paired summaries are also preserved.
Physical MIDI masks matter near the edges: the median first edge-hit among paths
that hit one is attack35–48 (zero-based), and the first exact three-repeat pitch
pattern median is34–45. Such local cycles are descriptive diagnostics, not a rule
that every repeated musical motif is wrong. Model edge drift and long collapse
remain the failure under investigation.

A fixed-seed ablation shuffles only older attack pitches; latest observed attack,
roles, durations and observed timing are unchanged. It tests order sensitivity,
not musical validity. Mean unmasked-head JS change is0.0042–0.0109nats; top choices
change for6.10%–28.51%of prefixes. Some context is used, but this does not certify
phrase understanding. Counterfactual shuffled contexts are NOT training labels,
negative music examples or evidence that the model should copy the source future.

Paired JS is calculated on unmasked neural logits to distinguish distribution
changes from physical-mask effects. Actual policy summaries retain the original
MIDI-bound mask. No new cutoff, pitch correction, temperature, sampling, range,
repeat cap or reranking is applied. Pitch and timing both change in free prefixes;
this audit does not isolate their separate causal contribution. The small fixed
six-work pilot cannot establish a general cause for all music models.

Artifacts: the concise audit/protocol JSON records model/data/source hashes and
all summary metrics.84complete per-step traces (8064generated-prefix evaluations)
are in a deterministic gzip archive with uncompressed SHA256, including first
same24/cycle/physical-edge positions. Full unique source-prefix statistics cover
6692model-prefix queries; paired paths overlap and are not independent works.
Each of84first-step source/self pairs has identical unmasked logits. Every replayed
attack matches v94 exactly and no optimizer is instantiated.

All393Python tests passed. Four new tests cover a negative most-likely interval
with a positive distribution mean, JS identity/symmetry/bounds, same-pitch mass
and first-cycle/edge detection. All archives round-trip and all weight hashes
remain unchanged. No new weights, optimizer updates, musicality claim, installed
Studio changes or installer.

Reproduce with research Python:

```
python scripts/audit-feedback-distributions-v95.py
```

Research decision: teacher-forcing mismatch alone is not an adequate explanation,
and adding a repeat penalty or forcing alternating directions would hide the
ranking failure. Next prioritize more independent real melodic material and a
work-balanced learning control, keeping source turns/returns exactly as written
and retaining this frozen source/self diagnostic. The data can be reweighted by
work, not by an imposed belief that downwards, repeated notes or returns are bad.
Broader data and a weighting experiment are hypotheses, not promised fixes.
