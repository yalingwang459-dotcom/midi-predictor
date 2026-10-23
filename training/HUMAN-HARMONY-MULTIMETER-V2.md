# Multi-meter melody continuation experiment — 2026-10-23

Training completed; research candidates only. No desktop model or installer changed.

## Expanded data

Of49 aligned scores,48 have usable explicitly named vocal parts:37 training works,
6 validation and5 test. One score has no recognized vocal part name and remains excluded.
There are3,726/855/513 next-note targets respectively (train/validation/test).
Training has3,720 known analysis targets;6 missing targets remain unknown/masked.
All source licenses/attribution remain as in `reports/HUMAN-HARMONY-ATTRIBUTION.md`.

`human_harmony_data --all-meters` now accepts source signatures with numerator1..16
and denominator2/4/8/16. Meter changes reset context, and each sample records its real
signature in the token prefix and source metadata. A quarter note always remains24ticks:
6/8 is not relabelled as4/4 and dotted/compound beats are not time-stretched.
The GRU still consumes only note features, not the meter prefix or explicit beat phase.
This is broader melody training, not demonstrated meter understanding or desktop
multi-meter editing support. Cross-bar sustained notes remain conservatively excluded.

Actual train sample signatures:3/4(655),3/8(100),12/8(160),4/4(1023),6/8(534),
4/8(91),9/8(49),6/4(58),2/4(673),2/2(216),3/2(9),4/16(158).
Test contains6/8(184),4/4(147),3/4(182). Split assignments are unchanged at work level.

## Training and evaluation

Use the same fixed3seeds, matched auxiliary coefficient0/0.2, initial clean-grid-v3
checkpoint,12epochs, AdamW learning rate0.0003, batch64 and validation pitch-NLL
checkpoint selection as the prior continuation experiment. Each run makes708updates.
No test-selected seed, coefficient or checkpoint; all6runs are reported.

```sh
python -m training.human_harmony_data /tmp/when-in-rome-corpus training/reports/human-harmony-inventory.json training/data/human-harmony-multimeter-v2 --all-meters
python scripts/train-harmony-note.py --data training/data/human-harmony-multimeter-v2 --out training/runs/human-harmony-multimeter-continue-v2 --init training/runs/interval-note-clean-grid-v3/best.pt --epochs 12 --lr .0003
```

| Method, same513 targets | Note-weighted pitch accuracy | Mean across5works |
| --- | --- | --- |
| Original pretrained reference |22.22%|23.41%|
| Continue, no harmony auxiliary, mean3seeds |27.68%|30.47%|
| Continue, with harmony auxiliary, mean3seeds |27.68%|30.38%|

Repeating the last pitch scores15.40% on this set. The previous round's147-target
accuracy is not directly comparable because the test set expanded. Per-work results,
losses, all run logs and24-step feedback diagnostics are in
`reports/human-harmony-multimeter-v2-evaluation.json`. Per-work metrics and the original
pretrained reference were added after training for reporting, never selection.
The manifest and per-work sample counts are in the matching manifest report.

Broader continuation improves note accuracy on these few works, but there is no clear
auxiliary-label advantage. Feedback diagnostics still descend persistently or alternate
two pitches. Do not claim musicality, phrase control or classical rule compliance.
Same-composer overlap and prior exploratory inspection limit generalization claims.
This is not an untouched benchmark, a listening test, or minimum-Mac latency verification.

## Decision

Save all6checkpoints under ignored `training/runs/human-harmony-multimeter-continue-v2`.
Do not deploy. Stop repeating the same training budget as a supposed music-quality fix.
Longer temporal structure and beat/phrase-aware objectives remain unimplemented and
must be evaluated separately. The app and its shipped weights stay unchanged.
