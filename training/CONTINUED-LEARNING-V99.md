# Exact full-corpus continuation v99 — better fit, repeated-note failure remains

Following the v98finite-mapping sanity test, BOTH genuine v97expanded_target
checkpoints (seeds17/29) were continued from204to1024updates. The32-example
memorization weights are NOT used. This restores actual model, AdamW moments,
optimizer counters and Torch RNG, and reconstructs the exact source sampler.
The first204batch SHA256matches the original v97schedule before any new update.
No model is restarted, no example/seed is chosen by validation score, and no
new corpus, head, feature, loss weight, clipping setting or decoder is introduced.

The protocol freezes512/1024milestones before continuation. Both models keep the
same5984training targets,1673non-training validation targets,21overlapping rollout
cases, common29090parameter architecture and vocabulary. Every added update uses
the original next-attack objective and lr.001. Each model gets820new updates,
104416additional record exposures, or130400total exposures since the original
initialization (about21.79visits/record on average). Old204updates had25984exposures
(about4.34visits/record). All data/source hashes and work/collection partitions
remain unchanged. Sixteen hundred forty NEW optimizer updates were executed.

| Seed | Cumulative updates | Train pitch match | Validation pitch match | Same24 /21 | Pitch cycle >=3 /21 |
| --- | ---: | ---: | ---: | ---: | ---: |
|17|204|20.32%|15.72%|0|21|
|17|512|37.42%|23.79%|3|9|
|17|1024|47.34%|24.69%|5|18|
|29|204|19.22%|14.58%|0|21|
|29|512|37.18%|23.13%|6|20|
|29|1024|47.88%|26.30%|8|17|

Training and source-next validation fit improve in BOTH seeds. The old short
budget did not characterize the model's learning limit. This is real continued
learning, not a decoder change or another fresh short run. It does not show that
learning is finished, the model has learned composition, or that further training
alone will resolve musicality.

Crucially, final1024updates produce13/42same24cases and35/42short-cycle cases.
No trajectory reaches a physical MIDI bound; all126stored milestone trajectories
complete96attacks without UNKNOWN stops. Source accuracy and self-feedback quality
are not monotonic together: seed17has9cycle cases at512and18at1024despite improved
source fit. Do not silently choose512or seed17as a successful model; all fixed
milestones and both seeds are reported. Short repeated motifs are not universally
bad music, but the user's long same-note collapse clearly remains. No checkpoint
passes promotion, no improved-music audition or installer is issued, and installed
Studio is unchanged. The one-attack model remains a notation pilot, not a new
production backend; generic waiting rests are the earlier approximation.

403Python tests passed. The added sampler test verifies that a shorter update
budget is exactly the prefix of a longer budget, including a stopped partial pass.
Independent verification reconstructs all820added exposure counts and initial
204batch hashes. AdamW internal step counters are actually204in original states
and512/1024in every saved continuation checkpoint. All snapshot weights match
optimizer checkpoint tensors, train/validation metrics reproduce exactly and
18frozen-case saved-weight replays match raw generated events. All source and
weight/resume archive hashes verify. Four new weight/optimizer/RNG snapshots are
preserved, alongside both original204baselines. CPU continuation took167.1seconds,
not a minimum-Mac inference-latency certificate.

```
python scripts/continue-source-learning-v99.py
python scripts/audit-continued-learning-v99.py
python scripts/verify-continuation-v99.py
```

Use research Python and a fresh run workspace; original trusted internal resume
archives are SHA256checked before deserializing. This remains authorized personal
research on mixed CC BY-SA/Public Domain sources, not production/commercial corpus
admission or a sealed-test claim. Validation works have been repeatedly inspected
in research, though they remain excluded from optimizer updates. The42cases per
milestone are not42independent works. A source answer is not the only possible
musical continuation, and classification accuracy/tests do not certify music.

Research decision: retain the evidence that budget matters AND the evidence that
more next-event fitting can aggravate repeated-note attractors. Do not merely
restart short pilots, extend indefinitely, add a repeat cap, or promote the
highest source accuracy. Subsequent sequence/architecture experiments need this
adequately trained baseline, matched optimization budget and the same raw rollout
checks, plus broader independent listening assessment before deployment.
