# v323: complete-note data representation, preparation only

2026-11-26. **Zero optimizer updates, zero new model weights and no Studio change.** This prepares a note-level learning task instead of requiring a note prediction to be assembled from independently sampled NoteOn/NoteOff events. It does not establish better music or fix the existing model's zero-duration generation.

## Dataset contract

Reuse only the already admitted v286/v297source rows and their frozen splits:9315TRAIN and1767development target positions. Six requested observed lengths1/2/3/4/8/16yield66492views. No new pieces, first-two-source-target positions or source approvals are added. Training sources include vocal lines and duet parts; conversion does not turn them into certified unaccompanied solo repertoire. Source-role quality needs review before claiming that future music meets the user's solo-melody goal. Original pretraining overlap/rights and repeatedly inspected development limitations remain.

Each input is a list of completed notes with whitelisted fields: pitch, observed velocity, positive duration, nonnegative wait after the preceding note's end, and interval from the preceding observed pitch. First wait is0and first intervalNone; no unknown earlier phase is fabricated. Original seconds are retained exactly. Quarter-note fractions use the declared80BPMnormalization, denominator<=15360and tolerance1e-8quarter. The maximum actual normalization error is7e-16quarter. No musical retiming or quantization-to-a-different-rhythm is applied.

Target pitch, interval from last observed pitch, wait, duration and original velocity are stored separately. Target interval is supervision, not a predictor input. Work/group/split/full-history-repeat class stay in metadata and must not be fed to a future model. No global key, meter/bar phase or future onset is invented. Target velocity is stored as source truth; expressive velocity has not been trained or certified.

A TRAIN-target-only rhythm vocabulary has18positive duration classes and11nonnegative wait classes. There is no zero-duration target class. Development duration targets are all represented;6development views (one source target position) have an unseen wait label. That label is preserved and reported, not silently rounded, mapped or admitted into the TRAIN vocabulary. Future training/evaluation must explicitly handle the missing wait support. Input numeric features need not use these target-token dictionaries.

A future decoder choosing a learned duration token would have a positive duration label space by construction. No such model or decoder has been trained/deployed here. In particular, this data transformation is not presented as a repaired MIDI output or proof that pitch loops disappear.

## Independent verification

All66492observed-prefix and target event sequences round-trip to the original source events exactly after the documented first-input-clock normalization. All344352observed note records and66492target records are independently checked against source pitch, velocity, waits, durations and intervals, with exact feature whitelists. Every target/past quarter duration is positive and waits nonnegative. Allsource positions preserve six views and split/group identifiers; TRAIN/development group identifiers are disjoint, which is not an exhaustive music-identity or pretraining-overlap clearance.

67distributed future-pitch/time/velocity/duration perturbations leave inputs unchanged. Independent verification recomputes the TRAIN-only vocabularies and all schema/source associations. The deterministic gzip dataset, vocabulary, source hashes and protocol are archived in Git. They are training data, not an installation package or evidence of new model quality.

Next work should validate source roles/diversity and the new representation's training behavior before any long training run or Studio update. Prior Notochord readout adaptation results remain frozen; a future note-level model requires its own declared inputs, baselines, held-work testing and raw continuous-loop evaluation.
